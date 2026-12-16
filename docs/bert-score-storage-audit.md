# Score storage on live frozen BERT-Tiny readouts

The [synthetic audit](mechanism-score-audit.md) showed that quantizing
effects before scoring can reverse a least-squares decision. This follow-up
reruns patch inference on the pinned BERT-Tiny checkpoint. No weights change.

For each noun and group of adjective pairs, we take completed patch effects
from three fixed candidate prompt templates and predict the effects of a
fourth, distinct template. The closest candidate minimizes the sum of squared
residuals. Three observation templates, 24 nouns and 12 pairs are evaluated
at three doses. For each noun, four-pair panels partition the 12 pairs into
three disjoint groups; the 12-pair panel uses all of them. Templates, doses
and panel sizes reuse nouns and pairs, so the 864 decisions are not
independent. This is template-signature matching, not ground-truth
mechanism identification or a statistical rejection test.

All arms use aligned source and recipient prompts and the same readout.
The FP32 reference scores FP32 effects. One alternative casts those
completed effects to FP16 and widens before scoring. Another instead
rounds activations before the readout and scores without FP16 effect storage.
The last rounds only the completed FP32 losses and replays tied minima.

| Dose | Panel size | Cases | Rounded effects: changed winner | Rounded activations: changed winner | Final-score replays | Wrong accepted |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 216 | 0 | 0 | 0 | 0 |
| 1 | 12 | 72 | 0 | 0 | 0 | 0 |
| 1/16 | 4 | 216 | 0 | 1 | 0 | 0 |
| 1/16 | 12 | 72 | 0 | 0 | 0 | 0 |
| 1/64 | 4 | 216 | 0 | 8 | 14 | 0 |
| 1/64 | 12 | 72 | 0 | 0 | 0 | 0 |

The nine observed changes follow activation rounding, not storage of
completed effects. The wider panels saw no changes in this fixture; they
reuse the same readouts and are not independent confirmation. Zero changes
from effect storage does not negate the constructed reversal or give a
universal guarantee. The safe boundary for an exact winner remains the
completed loss, with replay on tied minima. No speedup is measured here.

```sh
OPENBLAS_NUM_THREADS=1 python bert_score_storage_audit.py \
  --checkpoint /path/to/bert-tiny-assets --out /tmp/bert-score-audit.json
```

[Machine-readable receipt](../results/bert_score_storage_audit.json).
