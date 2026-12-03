# Revision 3 additions

The locked gate, its cutoffs and the failure threshold are unchanged. The analyses here were added after the external results were known and are exploratory.

| Path | Content |
|---|---|
| r3_optical.py | per-frame color-channel, zone luminance, spatial-detail and noise descriptors from the SEA frames; checks that the recomputed 11 metrics match `v1/derived/optics.parquet` |
| r3_stats.R | summaries by acquisition domain and association with U-Net failure by center (Supplementary Table S11) |
| r3_modelspec.R, model_spec/, MODEL_SPEC.md | model specification exported from the locked objects |
| LOCK_RECORD.md | dated record of the analysis lock and its limits (Supplementary Table S10) |
| supplement/ | Supplementary Tables S1 to S11 as CSV, with INDEX.md |
| out/ | outputs of the two analysis scripts |

The descriptors are computed from processed, stored video. They are not spectral, radiometric or camera measurements.

```
python revision3/r3_optical.py --v1 v1 --data <folder that holds "Spine endoscopic atlas">
Rscript revision3/r3_stats.R
Rscript revision3/r3_modelspec.R
```
