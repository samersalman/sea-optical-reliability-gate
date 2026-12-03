# Model specification (locked models; nothing here was refitted for revision 3)

## Segmenters

| Item | U-Net | SegFormer |
|---|---|---|
| Library | segmentation_models_pytorch 0.5.0 | transformers 5.2.0 |
| Backbone | ResNet34, ImageNet weights | nvidia/mit-b0 |
| Task | class-agnostic binary instrument mask | same |
| Input | square crop of the field of view resized to 384 x 384 | same |
| Augmentation | geometric only (flip, rotation up to 30 degrees, scale 0.85 to 1.15, shift 0.08) | same |
| Loss, optimizer | BCE plus soft Dice; AdamW, learning rate 3e-4, weight decay 1e-4, per-step cosine schedule | same |
| Batch size, epochs | 16, 20 | 16, 20 |
| Mask threshold | 0.5 | 0.5 |
| Fits | 5 patient-grouped cross-fitting folds plus 1 final model on all development patients | same |

Code: `v1/python/04_train.py`, `v1/python/models.py`. Checkpoints: assets of release v.2.0.0, SHA-256 in `v1/config/history/weights_sha256.txt`.

## Optical gate and comparators

* Optical gate: elastic-net logistic regression (glmnet, alpha 0.5) on natural splines (3 degrees of freedom) of the 11 optical metrics; outcome IoU below 0.90; lambda from patient-grouped inner cross-validation, one-standard-error rule (final lambda 0.0994).
* Predicted area: unpenalized logistic regression on a natural spline of the predicted instrument area.
* Gate plus ensemble: logistic regression on the gate log-odds and ensemble disagreement.
* Final flag cutoffs: `revision2/out/s2_cutoffs_used.csv`. Seeds: `v1/config/analysis_plan.yaml`.

## Full numeric specification

| File | Content |
|---|---|
| model_spec/coefficients.csv | coefficients of the three final objects and of every fold object |
| model_spec/spline_spec.csv | training centering, scaling, spline knots and boundaries (z units) per object |
| model_spec/objects.csv | object kind, penalty, mixing parameter and the creation time stored inside each object |

Written by `r3_modelspec.R` from the hash-verified objects in `v1/work/models/`.
Standardize a metric with its centre and scale, expand it with `splines::ns` using the listed knots and boundary knots, and apply the coefficients on the log-odds scale (`predict_gate` in `v1/R/stats_lib.R`).
