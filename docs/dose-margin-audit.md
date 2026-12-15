# Order screening when the patch is weaker

The prior order audit used a complete donor replacement. This stress test
keeps the frozen BERT-Tiny checkpoint, prompt grids and patch site, and
moves the recipient activation only 1/16 or 1/64 of the way to the donor.
Interpolation happens in FP32 before activation storage is applied. The
FP32 reference uses the exact same dose. This is a dose-shift test on the
same 192 prompt slots per dose, not an independent prompt replication.

At each dose, compare the frozen full-dose calibration against a calibration
measured at the same dose on the old disjoint calibration prompts. Neither
calibration uses the evaluated prompts. Each screens 1,056 within-adjective
orders. Counts are descriptive, not confidence intervals.

| Dose | Full-dose gap gate: accepted / wrong, replay slots | Dose-local gap gate: accepted / wrong, replay slots |
|---|---:|---:|
| 1/16, store completed effect | 567 / 0, 177 | 798 / 0, 147 |
| 1/64, store completed effect | 151 / 0, 189 | 264 / 0, 188 |
| 1/16, round logits separately | 63 / 22, 192 | 241 / 106, 187 |
| 1/64, round logits separately | 38 / 13, 191 | 38 / 13, 191 |

For paired-effect storage under dose-local calibration, the more
conservative twice-max-endpoint gate accepted 671 orders with 167 replay
slots at 1/16, and 235 with 188 replay slots at 1/64. It accepted no wrong
orders in these grids. This matters because an apparent gain in accepted
pairs need not save many unique replays: at 1/64, switching to the gap
threshold admitted 29 additional orders but saved **zero** additional
FP32 slots versus the dose-local endpoint gate.

The raw-logit counterexample shows why an observed narrow calibration
spread cannot be treated as a guarantee. At 1/16 the dose-local endpoint
gate abstained on all raw-logit orders, while the dose-local gap gate
accepted 106 disagreements. Keep the completed paired-effect layout,
calibrate per dose if the intervention is deliberately weakened, and
fall back to FP32 when almost all patch slots would need replay anyway.
This is a CPU storage-roundtrip test with a simulated replay policy,
not a measured runtime result.

```sh
OPENBLAS_NUM_THREADS=2 python dose_margin_audit.py --checkpoint /path/to/bert-tiny-assets --out /tmp/dose-margin-audit.json
```

The [receipt](../results/dose_margin_audit.json.gz) contains full grids and
both calibration policies. No weights changed.
