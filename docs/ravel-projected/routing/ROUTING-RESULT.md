# Mechanism Twins: dose-matched residual routing on RAVEL

Mechanism Twins has seen better teacher-forced losses without any Country output switch. This diagnostic asks whether **site and layer**, rather than another loss change, are the immediate bottleneck. It uses [original RAVEL](https://aclanthology.org/2024.acl-long.470/), the pinned public TinyLlama demo checkpoint's original FP32 weights, and the upstream three-token greedy accuracy. It does not use the paper's larger model or the [MIB causal-variable benchmark](https://proceedings.mlr.press/v267/mueller25a.html).

The allocation was frozen before inference: 42 official **train** pairs spanning six attributes, with distinct cities across calibration and reserve and disjoint base prompt formats per attribute. Neither the 28 training-file reserve rows nor canonical entity/context evaluation files were scored. Excluding exact prompt text from the previous prefix is not proof of model-pretraining independence. Sweeping multiple sites on the calibration set is exploratory.

Each edit is added during the original 48-token prefill exactly once. The treatment is a source-minus-clean-recipient residual difference at a fixed site. Planned norms are matched in FP32 to the layer-14 entity-token difference on each pair. The distributed condition divides the joint dose equally in squared norm among layers 10, 14, and 18; it is not matched for number of hooks or composed nonlinear effect. All conditions use the same prompt pairs. The no-op hook checks that merely instrumenting the layer does not alter generation; the layer-14 intervention must also match greedy output from direct full residual replacement. On Country cases the endpoint is the source city's correct Country continuation. On the five other attributes the endpoint is retaining the base city's correct continuation.

| Arm | Country matched donor target / 12 | Non-target correct / 30 |
| --- | ---: | ---: |
| `no_edit` | 0/12 | 29/30 |
| `zero14` | 0/12 | 29/30 |
| `entity6` | 10/12 | 3/30 |
| `entity10` | 11/12 | 4/30 |
| `entity14` | 11/12 | 3/30 |
| `entity18` | 0/12 | 29/30 |
| `spread10_14_18` | 9/12 | 1/30 |
| `readout18` | 1/12 | 12/30 |

Country first-token matches (diagnostic, not a sequence success): `no_edit` 0/12, `zero14` 0/12, `entity6` 10/12, `entity10` 11/12, `entity14` 11/12, `entity18` 0/12, `spread10_14_18` 9/12, `readout18` 1/12.

The three-layer candidate vs. the full layer-14 swap added 0 Country successes and lost 2. It recovered 0 non-target answers and broke 2. Against no edit it broke 28 previously correct answers. Totals include any gains and losses; collateral loss is not inferred from the net total alone.

Both parity controls passed for every batch: no-op vs. zero edit, and layer-14 additive edit vs. exact donor replacement. An independent receipt audit recomputed exact sequence hits and verified equal planned per-row dose, manifest identity, and no overlap with the unscored reserve.

The full layer-14 swap changed 38/42 greedy suffixes, including 11 intended Country switches, while losing 26 previously correct non-target answers. The dose-matched layer-18 entity-token arm left all 42 suffixes unchanged; the layer-18 readout changed 19 but produced only one Country success. This is consistent with a layer/site-dependent effect, not proof of a specific information-flow path. The three-layer combination did not improve either endpoint over layer 14.

The next training experiment should hold the layer-14 positive control fixed and compare a nuisance-constrained rank-8 edit against tuned MDAS and a dose-matched linear baseline at the same site. Measure retained causal success and per-attribute collateral losses before opening any holdout. See [publication gate](GATE.md).

This is a mechanistic diagnostic, not evidence of frontier performance. A publication candidate would need independently frozen entity and format holdouts; the same checkpoint, target, and scorer for comparisons against DAS and MDAS; and improvement in the target with a predeclared non-target loss bound. Replicate on a second model or task before making a general claim.

[Per-pair token IDs, dose, and outcomes](route-receipt-fp32.json).

## Reproduce

Use the public [TinyLlama demo](https://colab.research.google.com/drive/1dc9KiVGKqwI6Etpf67OUXLey_McFPtQz) train and position JSONs, saved as `train.json` and `positions.json`, and the [pinned RAVEL checkout](https://github.com/explanare/ravel/tree/e421fc9e132b3613b1d0020f856d539217fb30ca). Use the pinned FP32 weights and model input-receipt instructions in [RAVEL-PREFLIGHT](https://github.com/EF-Code/mechanism-twins/blob/ef-code/ravel-preflight/docs/ravel/RAVEL-PREFLIGHT.md), with CPU PyTorch 2.9.1, Transformers 4.57.6, Datasets 4.4.2, Accelerate 1.16.0, and H5Py 3.16.0.

```sh
python -u route_probe.py --ravel "$RAVEL" --data "$PUBLIC" --model "$FP32" \
  --manifest route-lock.json --out /tmp/route-receipt.json --precision fp32 --threads 4 --batch 7
python audit_route.py /tmp/route-receipt.json route-lock.json
```
