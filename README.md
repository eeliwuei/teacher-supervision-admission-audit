# Supplementary File 2: Reproducibility package

Supplement to *When Geometry Checks Become Silent Supervision Filters: Runtime Auditing, Subgroup Discovery, and Empirical Impact in Detector Distillation*.

The E1 and E2b analyses in `experiments/e1_baselines/` and `experiments/e2_probes_stratified/` are from a rerun of
7 December 2026 in which the `resize_ceil_ne_round` flag is evaluated after the dataloader's clamp to the canvas size.
Admission counts, attachment baselines and root causes are identical to the first run; only quantities that use that flag changed.

The stock gate studied in the article admits a row only if IoU > 0.999 (strict inequality). The stand-alone
`admission_audit.py` is a general audit and counts rows with IoU >= threshold. No row of either benchmark has a gate
IoU of exactly 0.999, so the two conventions give the same counts on these data.

## What is here

| path | content |
|---|---|
| `admission_audit.py` | Stand-alone admission audit (numpy only). `python3 admission_audit.py --selftest` |
| `scripts/build_publication_figures.py` | Rebuilds Fig. 1–4 of the article from the tables in `experiments/` |
| `experiments/e1_baselines/` | E1a (attachment baselines, threshold sweep) and E1b (slice discovery): code and result tables |
| `experiments/e2_probes_stratified/` | E2a (FGD / YOLOX / Ultralytics geometry probes) and E2b (stratified re-evaluation): code and result tables |
| `experiments/e3_public_coco/` | E3 (43 public-COCO training runs): frozen protocol, code, per-run / per-arm / contrast tables, gate audit |
| `experiments/derived_aggregates/` | Small aggregate tables read by the figure script |
| `SHA256SUMS.txt` | SHA-256 of every file in this package (`shasum -a 256 -c SHA256SUMS.txt`) |

## Data availability and what is deliberately absent

Two benchmarks are used in the article.

**Public COCO subset (knife / baseball bat / scissors).** Row-level outputs are included:
`e1_baselines/e1a_rows_public.csv` (one line per teacher row, 10,476 lines) and
`e3_public_coco/audit/gate_audit_rows.csv` (10,476 lines), plus the validation ground truth and student
predictions in `e2_probes_stratified/public_eval/`. Image identifiers are COCO 2017 identifiers; images are
not redistributed. Tables derived from COCO annotations inherit the COCO annotation licence (CC BY 4.0).

**Industrial weapon benchmark (restricted).** Images, labels, box coordinates, image identifiers and
per-row outputs are not included and cannot be shared. Only aggregate tables are provided:

- `e1_baselines/e1a_baselines_weapon.csv` — one line per attachment method (counts, rates, gaps)
- `e1_baselines/e1b_methods_weapon.csv` — one line per validation / slice-discovery configuration
- `e2_probes_stratified/e2b_weapon_contrasts.csv` — paired mAP contrasts with intervals, per stratum
- `e2_probes_stratified/e2b_weapon_endpoints_stratified.csv` — mAP per training run and stratum
- `derived_aggregates/` — stratum sizes and admission rates for the seven strata of Fig. 1a, root-cause
  counts (Fig. 2c), validation stratum sizes (Fig. 4a)

Binary batch dumps (`runtime_dump_*.pkl`), model weights and server logs are omitted for both benchmarks.

## Rebuilding the figures

```
python3 scripts/build_publication_figures.py --out figures_out --previews figures_out/previews
```

Requires Python >= 3.10, numpy, pandas, matplotlib >= 3.7; `pdftoppm` (poppler) is used for the PNG
previews if present. The script reads only the tables in `experiments/`; no number is typed into it.

| figure | experiment | tables read |
|---|---|---|
| Fig. 1 | E1a | `e1a_baselines_{public,weapon}.csv`, `derived_aggregates/e1a_strata.csv` |
| Fig. 2 | E1b | `e1b_methods_{public,weapon}.csv`, `derived_aggregates/e1a_root_cause.csv` |
| Fig. 3 | E2a | `e2a_fgd_train_val.csv`, `e2a_yolox_ultralytics.csv` |
| Fig. 4 | E2b, E3 | `e2b_weapon_contrasts.csv`, `e2b_weapon_endpoints_stratified.csv`, `derived_aggregates/e2b_weapon_strata_counts.csv`, `e3_public_coco/results/{e3_runs,e3_arm_summary,e3_contrasts,e3_kd_loss_stats}.csv` |

## Re-running the experiments

The analysis and training scripts are the ones that produced the tables. They contain absolute paths of
the authors' server (`/deepet/...`) and expect the Ultralytics environment, the COCO subset and the cached
teacher outputs (evidence bank), which are not part of this package; edit the path constants at the top of
`e1_common.py`, `e2a_public_codebase_probes.py`, `e2b_stratified_eval.py` and `e3_public_coco/code/e3_common.py`.
Environment used: Python 3.10.12, ultralytics 8.4.24, torch 2.6.0+cu124, faster_coco_eval 1.7.2,
numpy 2.2.6, scipy 1.13.0, pandas 2.3.3.

| step | script | needs |
|---|---|---|
| E1 real-batch dump | `e1_baselines/e1_dump_runtime_batches.py` | dataset, evidence bank, training pipeline |
| E1a baselines | `e1_baselines/e1a_supervision_baselines.py` | the batch dump |
| E1b slice discovery | `e1_baselines/e1b_slice_discovery.py` | E1a row table |
| E2a probes | `e2_probes_stratified/e2a_public_codebase_probes.py` | COCO label caches (image sizes and boxes) |
| E2b stratified evaluation | `e2_probes_stratified/e2b_stratified_eval.py` | COCO-format ground truth and predictions (public ones are in `public_eval/`) |
| E3 training suite | `e3_public_coco/code/` (`e3_build_dataset.py` -> `e3_gate_audit.py` -> `e3_make_masks.py` -> `e3_queue.py` / `e3_train.py` -> `e3_eval.py` -> `e3_aggregate.py`) | one GPU, the protocol in `PROTOCOL_E3_PUBLIC_COCO.md` |

`e3_public_coco/ref_stock/` holds reference copies of pipeline modules that the E3 code patches in memory;
they are not runnable on their own.

## Column guide for the public row tables

`e1a_rows_public.csv`: `image_id`, `query_id`, `matched_gt_id` (COCO identifiers); `cls`; `shape`
(square: w0 = h0, tall: h0 > w0, wide otherwise); `w0`, `h0` (original size); `coco_area_scale`;
`resize_ceil_ne_round`, `anisotropic_scale_flag` (geometry diagnostics at canvas 960); `runtime_pad_total`,
`runtime_pad_parity`; `multi_instance`; `teacher_top1_score`; `admitted_runtime` (stock gate, IoU > 0.999, strict);
`admitted_legacy_floatpad`; `oracle_iou_library`; `stock_iou_to_oracle_label`, `floatpad_iou_to_oracle_label`;
`iou_padfix_only`, `iou_scalefix_only` (counterfactual re-mappings used for root-cause attribution).

`gate_audit_rows.csv`: `aspect_bin` uses the E3 rule (tall: w/h < 0.9, square: 0.9–1.1, wide: > 1.1), which
differs from `shape` above; `gate_iou_{stock,legacy,fix}` and `admitted_{stock,legacy,fix}` per mapping.

`e3_kd_loss_stats.csv`: per-run means over optimizer steps of the raw box / class distillation losses, the
task loss and their ratio (`mean_kd_to_human_loss_ratio`), taken from each run's `e3_run_info.json`.

## Known differences between the prose reports and the result files

`e3_public_coco/E3_COMPLETE_RESULTS.md` is the report written when the suite finished and is included
unedited. Where its prose differs from the machine-readable files, the files are authoritative and the
article follows them:

- Cells with nominal p < 0.05: the report lists three; `results/e3_contrasts.csv` has seven of 132
  (three on `stockgeom_differs`, three on `stockgeom_same`, one on `tall`; none on `overall`).
- Criterion self-test: the report says 70 batches; `audit/selftest.json` records 30. The cache check
  (480 batches) is 3 mappings x 160 batches in `audit/selftest_cache.json`.
- FGDMaskPadFixed seed 42: the report gives a mask hit rate of 1.000; `results/e3_runs.csv` records
  0.999828, with 52,206 box-distillation matches against 52,191 for FixAll seed 42. The two runs are the
  same treatment and near-identical, not provably identical.
- KD-to-task loss ratio: 0.260-0.277 for uniform thinning (U10 to FixAll), the geometry gates, SoftIoU,
  FGDMaskUnpadded and TallStarved50; ConfSel is 0.244 (`results/e3_kd_loss_stats.csv`).
- Shape strata: E1/E2b files use square = (w0 = h0); E3 files use aspect bins (square: 0.9 <= w/h <= 1.1).
- Weapon suite: 22 training runs give 15 distinct prediction sets (7 same-card reruns are byte-identical
  to their twins); with the 43 public runs this is 65 training runs and 58 distinct prediction sets.
