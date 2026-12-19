# Frozen donor cache: native pyvene parity preflight

Original RAVEL's train/eval helpers send each donor back through the model
on every paired intervention. Native [pyvene 0.1.8](https://github.com/stanfordnlp/pyvene/tree/8138d93a7e5b1b5742d71f9f750447f2e1b65b95) supports already-gathered activation tensors as
`source_representations` for both `forward` and `generate`. For a
single independent block-output intervention:

1. Run the frozen donor backbone in eval/no-grad with the exact source
   input IDs, attention mask and positions. At the hooked block output,
   gather the same source units (in the same batch order). Bypass the
   vocabulary head by calling the Llama backbone directly.
2. Feed the gathered, detached activation of shape `[batch, units, hidden]`
   into the same trainable low-rank intervention. For one unit per row,
   `base_locations` is one outer intervention list containing one
   singleton position list per row:
   `x(base, unit_locations={"sources->base": (None, base_locations)},
   source_representations=dict(donor_cache))`, where the mapping uses
   `x.sorted_keys[0]` as key.
3. Give pyvene a fresh shallow dictionary every call. Native cleanup
   clears the mapping it was given; reusing the same mapping failed on
   the next call with “Source activations length 0.” The test reuses
   immutable tensor values through fresh maps.

## Verified scope

The test initializes a tiny Llama locally (4 layers, hidden size 64)
and uses the original RAVEL low-rank trainable intervention, fixed
left-padded inputs and native pyvene. On CPU FP32, with Torch 2.9.1+cpu
and Transformers 4.57.6:

- Max absolute forward logit difference: **0**.
- Max absolute trainable intervention gradient difference: **0**.
- Forced greedy token IDs (3 new tokens) identical.
- Wrong-donor negative control logit delta: **0.15835**.
- 20 one-core forward timings: uncached **9.04 ms**, reused cache
  **4.94 ms**, separate cache prepass **3.94 ms**. These are sequential
  toy inference timings, not a training or TinyLlama speedup estimate.
  One-shot donors may not benefit; repeated donors across epochs, arms,
  or fixed probes can.

Replay with existing isolated pyvene dependencies; no pretrained
weights, accelerators, external data, or downloads are needed after
installation:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  python -B check_donor_cache.py /path/to/ravel-original \
  --repeats 20 --output donor-cache-receipt.json
```

The source checkout supplying the intervention is original
[RAVEL e421fc9](https://github.com/explanare/ravel/tree/e421fc9e132b3613b1d0020f856d539217fb30ca).

## Integration safety and concrete cost

Treat the cache as exact only for frozen deterministic inference with
the same full donor batch shape/order, token IDs, masks, position IDs,
source units, hook location, configuration, model revision, precision,
and device/kernel path. In particular, gather raw donor activations
**before** the trainable rotation; caching rotated activations would
go stale during updates. Do not reuse across adaptive donors, trainable
backbones, dropout, semantically different serial interventions,
different tokenization/left padding, or changing batch packing without
a parity test. Store output tensors detached, with exact dtype, and
never quantize the cache to a lower dtype just to save memory.

The completed small TinyLlama arm's progress receipts measured
9.31–11.09 seconds for its four DAS updates. Mapping batches of 2–4
tokenizer rows was on the order of milliseconds in the same logs.
Therefore neural forward/backward is the material bottleneck;
the existing timers do not isolate a TinyLlama donor percentage.
The eager donor path includes a whole source forward, so a cache can
only remove that component, not the base forward or trainable backward.
For hidden size 2048 and one BF16 donor token, a dense cache is about
4 KiB per row before metadata; fill or evict on demand by exact batch
key. Before changing the live protocol, verify cached/uncached equality
on a blinded actual TinyLlama BF16 batch (logits, all trainable grads,
greedy IDs and official scorer outputs), then time its true train/eval
loop on matched batches. No real model or test suite was run here.
