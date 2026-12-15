# When selective replay saves time

This experiment compares three ways to rank completed patch effects from the
same frozen BERT-Tiny checkpoint. The transformer arithmetic and captured
activations stay FP32. Only the completed effects in the selective cache
are stored as FP16. Calibration uses the older disjoint prompts at each
dose, and the timing reuses the evaluation grids from the dose audit.

| Dose | Recompute every effect | FP16 effect cache + selective replay | FP32 effect cache | Replayed slots |
|---|---:|---:|---:|---:|
| 1 | 124.08 ms | 6.67 ms | 0.019 ms | 10/192 |
| 1/16 | 124.31 ms | 11.64 ms | 0.020 ms | 18/192 |
| 1/64 | 123.32 ms | 13.36 ms | 0.021 ms | 20/192 |

All three paths matched the FP32-arithmetic reference on all 1,056 orders
per dose in every repeat. The earlier audit also rounded captured
activations; skipping that step changes the error distribution and
explains why this setup can avoid many more replays at weak doses.
These fixed-grid results are not a bound on disagreement under shift.

Timings are median warm in-memory latency over 11 repeats on an AMD EPYC
9V74 CPU with one OpenBLAS thread. The three methods rotate run order.
Times exclude checkpoint loading, calibration, capture, initial cache
population, and disk I/O. The full recomputation and selective paths start
from the same retained activation states; they do not rerun the prefix.
The FP32 effect-cache path does not need to retain those states.

On this workload, selective replay is 9–19× faster than recomputing every
effect, but an FP32 effect cache is roughly 350–620× faster than selective
replay and occupies just 768 bytes. FP16 saves 384 bytes of effects yet
requires about 2.25 MiB of retained FP32 states to reproduce these
latencies. Use the FP32 effect cache when the experiment can reuse these
readouts; reserve replay for workflows that already keep activations and
have a measured reason to compress effects.

```sh
OPENBLAS_NUM_THREADS=1 python replay_runtime_audit.py \
  --checkpoint /path/to/bert-tiny-assets --out /tmp/replay-runtime-audit.json
```

[Raw timing samples and recomputation counts](../results/replay_runtime_audit.json)
