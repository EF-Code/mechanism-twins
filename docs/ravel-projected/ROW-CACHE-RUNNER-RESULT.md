# Actual RAVEL row-cache optimizer parity

This four-update engineering smoke completed on one CPU thread with one
fixed BF16 TinyLlama checkpoint. Both projected-MDAS arms processed exactly
the same ordered original training pairs and used the same optimizer and
seed. The engineered repeat/reorder schedule was the same in native and
cached arms and is **not** a proposed change to scientific training order.
Validation/test files were not read.

| Step | Row hits | Donor captures | Native time | Cached time |
|---|---:|---:|---:|---:|
| Cold | 0/4 | 1 full batch | 11.478 s | 8.843 s |
| Exact repeat | 4/4 | 0 | 10.436 s | 6.615 s |
| Reordered, with duplicate | 4/4 | 0 | 9.392 s | 7.051 s |
| Partial miss | 2/4 | 1 full batch | 10.777 s | 8.782 s |
| All steps | | 2 full batches | 42.084 s | 31.292 s |
| Whole arm, including ordinary train probes | | | 53.136 s | 40.580 s |

Full logit, trainable gradient, and post-AdamW parameter hashes matched
bit for bit on every step, as did ordered input-pair hashes, objective,
projection coefficient, and fixed teacher-forced probe values. On partial
miss the implementation returned only freshly captured representations
from the original entire 4×48 source, not a stitch of old and fresh rows.
Capture/lookup times were 2.128 s, 0.00164 s, 0.00220 s, and 2.173 s,
respectively, included above. Thus 2 of 4 donor passes were skipped for
this deliberately reuse-rich schedule. Whole-arm time was 23.63% lower
in this single native-then-cached pass. Miss steps also varied despite
doing the same donor work, so do not infer a miss speedup or extrapolate
to native training schedules, different hardware, or other models.

The initial attempt failed closed because the adapter supplied native
singleton-list sites to an API expecting integer positions. All those
sites were valid with the pinned tokenizer; the adapter now validates
and unwraps singleton positions and only rewraps them for the native
capture callback. No metadata guard or tested row order was weakened.

[Ordinary receipt](receipts/row-profile-ordinary.json) ·
[Cached receipt](receipts/row-profile-cached.json) · [Replay](ROW-CACHE-RUNNER.md).
