**Supplementary Table. In-sample and held-out R² of the pRF models.** For each participant, fold of the three-fold cross-validation over runs and area, the median (and 90th percentile) over the voxels whose cross-run reliability in the training runs was positive, of the R² in the training runs (in sample) and in the held-out runs, averaged over the folds; table entries are the median over participants (n = 28). "All areas" pools the visual areas of the gain fits with SPL1 and FEF. In-sample and held-out R² differ by about .01 for every model.

| Area | pRF model | n | In sample, median | In sample, 90th pct | Held out, median | Held out, 90th pct |
|---|---|---|---|---|---|---|
| V1 | Gaussian, canonical HRF | 28 | 0.284 | 0.485 | 0.276 | 0.481 |
| V1 | DoG, canonical HRF | 28 | 0.301 | 0.498 | 0.29 | 0.49 |
| V1 | Gaussian, HRF per voxel | 28 | 0.309 | 0.519 | 0.3 | 0.514 |
| V1 | DoG, HRF per voxel | 28 | 0.32 | 0.529 | 0.309 | 0.525 |
| V1 | DN, canonical HRF | 28 | 0.31 | 0.511 | 0.298 | 0.506 |
| V1 | DN, HRF per voxel | 28 | 0.329 | 0.545 | 0.318 | 0.538 |
| V1 | DN, HRF per area | 28 | 0.322 | 0.536 | 0.311 | 0.53 |
| V1 | DoG, HRF per area (gain-fit pRF) | 28 | 0.312 | 0.518 | 0.306 | 0.513 |
| V1 | Gaussian, HRF per area | 28 | 0.297 | 0.5 | 0.292 | 0.496 |
| All areas | Gaussian, canonical HRF | 28 | 0.209 | 0.435 | 0.203 | 0.43 |
| All areas | DoG, canonical HRF | 28 | 0.219 | 0.449 | 0.214 | 0.442 |
| All areas | Gaussian, HRF per voxel | 28 | 0.238 | 0.471 | 0.23 | 0.464 |
| All areas | DoG, HRF per voxel | 28 | 0.248 | 0.482 | 0.238 | 0.474 |
| All areas | DN, canonical HRF | 28 | 0.228 | 0.461 | 0.219 | 0.456 |
| All areas | DN, HRF per voxel | 28 | 0.256 | 0.494 | 0.245 | 0.485 |
| All areas | DN, HRF per area | 28 | 0.246 | 0.485 | 0.235 | 0.476 |
| All areas | DoG, HRF per area (gain-fit pRF) | 28 | 0.239 | 0.478 | 0.23 | 0.469 |
| All areas | Gaussian, HRF per area | 28 | 0.229 | 0.462 | 0.22 | 0.457 |

Sources:
- `notes/data/prf_cv_insample_vs_heldout_r2_2026-12-09_summary.tsv`
- `per participant x fold x area: notes/data/prf_cv_insample_vs_heldout_r2_2026-12-09.tsv`
- `code: retsupp/modeling/cv/insample_vs_heldout_r2.py`
