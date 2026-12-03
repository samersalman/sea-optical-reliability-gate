# Record of the analysis lock

All dates are 2026. Times are US Central Daylight Time (UTC-5) unless stated.

| Date and time | Event | Source |
|---|---|---|
| 20 Oct | Analysis plan written; original kept | `v1/config/analysis_plan.yaml` header; `v1/config/history/analysis_plan_original.yaml` |
| 20 Oct 05:00 | Pilot decision record (threshold 0.90, 20 epochs, no non-inferiority margin) | `v1/config/G2_decision.md`; local file time |
| 20 Oct 12:18, 13:04 | Final U-Net and SegFormer checkpoints saved | local file times; hashes in `v1/config/history/weights_sha256.txt` |
| 20 Oct 13:49:17 to 13:49:35 | Fold and final gate objects created | creation times stored inside the objects (`model_spec/objects.csv`) |
| 20 Oct 13:49:35 | Lock sealed | `locked_at` in `v1/config/analysis_lock.yaml` |
| 20 Oct, after the lock | Locked external evaluation | `v1/R/04b_external_eval.R` stops unless the lock hashes match |
| 20 Oct from 14:42 | First post hoc diagnostics | local file creation times |
| 20 Oct 19:53 (21 Oct 00:53 UTC) | First public commit | GitHub history |
| 22 Oct | Release v1.0.0 | GitHub, Zenodo |
| 10 Nov | Release v.2.0.0 | GitHub, Zenodo |
| 25 to 26 Nov | Revision 2 post hoc analyses; release v.2.1.0 | `revision2/` |
| 3 Dec | Revision 3 acquisition descriptors | `revision3/` |

## What this record does and does not show

* The lock time, the file times and the times stored inside the objects were created on the authors' computer.
* The first public deposit came after the external evaluation. The study was not registered. No independent third-party timestamp shows that the lock preceded the evaluation.
* The SHA-256 values of the four gate objects in this repository match the lock file, so the objects have been fixed since their first public deposit.
* External-center segmenter predictions had been generated before the lock. No script read external outcomes until the lock existed.

Check the hashes:

```
Rscript -e 'source("v1/R/00_setup.R"); source("v1/R/stats_lib.R"); print(verify_lock_hashes(read_lock(file.path(V1, "config", "analysis_lock.yaml"))))'
```
