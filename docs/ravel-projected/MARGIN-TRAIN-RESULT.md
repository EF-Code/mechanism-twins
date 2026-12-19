# Eight-update margin objective: no meaningful train-stream gain

Both matched rank-8 BF16 TinyLlama arms exited 0. They used the same ordered
public training pairs, exact same probe results at initialization, and
eight optimizer steps. Diagnostic probes were four separate examples
from the official training file, with both-role exact prompts disjoint
from the fit cases. No official validation/test was loaded.

| Trained arm | Country cause CE | Country first-target margin | Country first-token top-1 | Isolation CE | Isolation intended first-token margin | Isolation first-token top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Shared initialization | 5.006946 | −10.25000 | 0/2 | 0.167277 | 2.78125 | 2/2 |
| Native MDAS at 8 | 5.036935 | −10.28125 | 0/2 | 0.168171 | 2.84375 | 2/2 |
| Margin objective at 8 | 5.011285 | −10.25000 | 0/2 | 0.169117 | 2.71875 | 2/2 |

The candidate had slightly better Country CE than MDAS, but its intended
first-target margin was unchanged from initialization and still over ten
logits below the strongest competing token on average. Its isolation
margin was 0.125 logits below native MDAS. Nothing switched to the intended
Country token. This does not support promoting the candidate or
opening a held split. Probe evaluation here is teacher forcing rather than
the official generation scorer; four points do not support inference
about the broader task.

Eight steps took 55.422 s native and 62.525 s margin (candidate's extra
native isolation forwards included); total arm wall was 71.114 s and
78.549 s on one CPU thread. Verified step-8 local checkpoint hashes:
native `fced7a2e336d77f52cb1c55c6c636b7635699309e18e0328c0bf1676723ba57d`;
margin `88568b136dbb746a5187638d232c6d49cf003bff9372d151d69445c954714cc8`.
No weights publicly published.

[Exact per-case probes and ordered step receipts](receipts/margin-train8-result.json) ·
[Protocol and replay](MARGIN-TRAIN.md).
