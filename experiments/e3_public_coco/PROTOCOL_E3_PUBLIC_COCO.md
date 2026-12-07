# PROTOCOL E3 — public COCO comparative distillation, supervision-selection and dose-response

Frozen before any confirmatory run (seeds 42, 1337, 20260703) was launched. The sha256 of this file is in
`PROTOCOL_E3_PUBLIC_COCO.sha256`; the freeze time is the mtime of that file on server102.
Everything that informed the choices below came from the gate audit (no training) and from pilot runs with
**seed 7**, which is not a confirmatory seed and is never pooled with them.

Workspace (server102): `/deepet/police_ai_video/experiments/kais_rev_20261207/e3_public_coco/` = `E3/`.

## 1. Hardware and safety rules

- server102, physical GPU 2 (NVIDIA A100 80GB PCIe, UUID `GPU-48034344-ad26-b01d-ff55-b3d89988061b`) only.
- Every GPU script calls `e3_common.gpu_guard()` first: `CUDA_VISIBLE_DEVICES` must be exactly `2`,
  `nvidia-smi -i 2` must report the 80 GB A100, CUDA is initialised before Ultralytics is imported, exactly one
  device must be visible, and the UUID of `cuda:0` must equal the UUID of physical GPU 2.
  Ultralytics is always given `device="2"` (its `select_device` overwrites `CUDA_VISIBLE_DEVICES`).
- Host RAM: at most 2 lanes, batch 32, 4 loader workers per job. The queue runner does not start a job with
  less than 45 GB available and kills all its children if available RAM falls below 20 GB.
- Nothing under `ccad_yolo26n/`, `ccad_yolo26n_public_coco/`, `tools/ccad/` or `envs/` is modified. Stock
  modules are copied to `E3/code/` unedited (`STOCK_COPIES.sha256`); every variant is an in-memory patch.

## 2. Benchmark: COCO-Handheld-Curated

Built by `code/e3_build_dataset.py` from `ccad_yolo26n_public_coco/yolo_dataset_v1` (read only).

| item | value |
|---|---|
| classes | 0 knife, 1 baseball_bat, 2 scissors |
| train | 8,000 images = all 6,932 positive train images + 1,068 hard negatives |
| hard negatives | background images with at least one human-labelled confounder object; `random.Random(42)` sample, allocated to tall / square / wide in the positives' proportions (212 / 68 / 788) |
| train GT boxes | 11,321 (knife 7,013, baseball bat 2,987, scissors 1,321) |
| teacher rows | all 10,476 E1 rows of the public evidence bank (9,504 also class-eligible), on 6,736 images |
| val | the full `val_holdout`: 3,863 images, 1,206 boxes (knife 757, baseball bat 289, scissors 160) |
| locked COCO-val2017 test | not used, not materialised |
| aspect bins (image width / height) | tall < 0.9, square 0.9–1.1, wide > 1.1 |
| train images by bin | 1,589 tall, 506 square, 5,905 wide |
| val images / boxes by bin | tall 880 / 240, square 217 / 60, wide 2,766 / 906 |

Pins: evidence bank `7b1fbabf669aeb7c6e633f9ec1f50c36ee21db626e716d6d28de118823f12cde`;
`splits/train.txt` `cafd79f1…a10e450`; `splits/val.txt` `b0b8feb5…bf08a11`; `val_gt_coco.json` `3a7d3a03…c00abb9`;
full values and label digests in `dataset/MANIFEST.json`.

## 3. Training recipe (identical for every arm)

| setting | value |
|---|---|
| student | `yolo26n.pt` (COCO-pretrained), 3-class head |
| teacher | D-FINE-X COCO, cached outputs only (public evidence bank, E1 rows) |
| image size | 960, square letterbox (`rect=False`), AMP on |
| batch | 32, `nbs=64` (gradient accumulation 2) |
| epochs | 5, cosine LR (`cos_lr=True`, `lrf=0.01`), warm-up 1 epoch, `warmup_bias_lr=0` |
| optimizer | SGD, Nesterov, `lr0=0.003`, momentum 0.9, weight decay 5e-4 |
| augmentation | stock CCAD overrides: mosaic, mixup, copy-paste, cutmix, flips, affine, erasing all 0 (HSV and the default 1% Albumentations stay on, as in the stock runs) |
| determinism | `deterministic=True`, seed = run seed |
| KD weights | **4 x** the calibrated public values: `lambda_box = 4 x 0.3614944055546806`, `lambda_cls = 4 x 0.3169531733254437` (`--lambda-scale 4`), T = 1, view `full` in every epoch |
| KD loss | stock `common_box_kd` (smooth-L1 + GIoU) and `projected_class_kd` (sigmoid BCE to teacher probabilities) on the one-to-one head, one anchor per label |
| checkpoint evaluated | final-epoch EMA weights, `weights/last.pt` |
| per-epoch validation | off (no model selection of any kind) |

Deviations from the stock public runs, with reasons (all measured in `E3_BENCHMARK_AND_PLAN.md`):

1. **SGD instead of MuSGD.** `optimizer=auto` resolved to MuSGD in the stock runs; its Newton–Schulz update
   takes about 55% of the step time. SGD is 2.1x faster.
2. **`lr0=0.003`, warm-up 1 epoch, 5 epochs** instead of 0.01, 3 epochs, 150 epochs. With `lr0=0.01` the
   pretrained student loses most of its accuracy in the first epochs (pilot, seed 7, No-KD, Ultralytics val
   after epoch 1: 0.025 at lr 0.01 with 1 warm-up epoch, 0.081 with 3, 0.099 at lr 0.003, 0.094 at 0.001;
   the stock 150-epoch runs fall to 0.003 at epoch 3 and need about 30 epochs to recover). The learning rate
   was chosen on the No-KD arm only.
3. **Batch 32 with accumulation 2** instead of 16 with accumulation 4 (same effective batch of 64).
4. Loader workers 4 instead of 0; no resume sidecar files.
5. **KD weights 4 x the calibrated values.** The calibration (`public_kd_hyperparameters_v1.yaml`) targets a
   KD-to-task gradient ratio of 0.05 for a 150-epoch schedule. In 5 epochs that weight does nothing: on the
   pilot seed `FixAll` at 1x equals `NoKD` (section 10). The scale was chosen among {1, 4, 12} on seed 7 with
   a rule written down before the 4x and 12x results existed: adopt a scale only if it beats seed-7 `NoKD`
   by at least 0.010 mAP50-95. Being the best of three single-seed runs, the pilot gain of 4x is biased
   upwards; the confirmatory seeds are the estimate.

Two implementation changes that do not change any number, both tested before the freeze:

- KD arms use `E3Criterion`, a re-implementation of the stock anchor-selection loop with one GPU-to-CPU
  transfer per batch. On 40 + 30 batches its loss equals the stock criterion's exactly (max abs diff 0.0);
  with all-ones weights the weighted path differs by 6e-8 (`audit/selftest.json`).
- Teacher targets are memoised per image. Against the stock `build_batch_teacher_targets`, 160 shuffled
  batches per mapping, with reuse: 0 mismatches for all three mappings (`audit/selftest_cache.json`).

## 4. Gate audit (training-free, done before the freeze)

`code/e3_gate_audit.py` passes the real training dataloader once and applies the stock IoU >= 0.999 gate under
three mappings. Geometry is the same in every epoch because no geometric augmentation is enabled.

| mapping | definition | rows admitted of 10,476 |
|---|---|---|
| stock | adapter `round` + integer pad (pinned `ccad_dataset_adapter.py`, sha `caea921e…`) | 7,123 (68.0%) |
| legacy | adapter `round` + float half-pad (`.prefix_float_pad_bak`) | 5,985 (57.1%) |
| corrected | per-axis `ceil` + integer pad (same arithmetic as `fixmap_patch.py`) | 10,476 (100%) |

Finding that shaped the design: on COCO the stock gate is **not** tall-biased (tall 67.5%, wide 66.6%,
square 87.4% admitted). It rejects almost every row on images whose resized short side is not an integer
(6 of 2,416 admitted) and 11.7% of rows elsewhere. The evaluator therefore reports, besides tall / square /
wide, the image-level slice `stockgeom_differs` (stock `round` size differs from Ultralytics' `ceil` size):
1,003 val images, 303 boxes; its complement `stockgeom_same`: 2,860 images, 903 boxes.

## 5. Arms

All KD arms use both box and class KD with the section 3 weights unless stated. "Rows" are E1 rows available
per epoch. A row that is not available leaves its label with the human loss only, exactly as a gate rejection
does. The KD losses are means over the admitted rows of a batch (stock behaviour), so removing rows does not
shrink the KD term; it concentrates it on the remaining rows.

### Suite E3-A: comparative KD and supervision-attachment baselines

| arm | mapping | rows | definition |
|---|---|---|---|
| `NoKD` | – | 0 | task loss only |
| `RespKD` | corrected | 9,504 cls | class (response) KD only, `lambda_box=0` |
| `BoxKD` | corrected | 10,476 box | box KD only (smooth-L1 + GIoU), `lambda_cls=0` |
| `FGDMaskUnpadded` | corrected | 10,476, mask-gated | see below |
| `FGDMaskPadFixed` | corrected | 10,476 | see below; equal to `FixAll` by construction |
| `ConfSel` | corrected | 7,123 | the 7,123 rows with the highest teacher score for the GT class (same row budget as the stock gate; lowest kept score in `masks/confsel.json`) |
| `SoftIoU` | corrected | 10,476, weighted | weight `max(0, IoU_gate)^gamma`, `IoU_gate` = the stock gate's IoU for that row, gamma = 50; self-normalised weighted mean |
| `StockGate` | stock | 7,123 | unmodified stock gate and stock mapping of the teacher box |
| `LegacyFloatPad` | legacy | 5,985 | legacy float-pad gate and mapping |
| `FixAll` | corrected | 10,476 | every E1 row admitted |

Notes on the two arms that needed a design decision:

- **FGD.** Feature-level FGD cannot be run: only teacher outputs are cached, and D-FINE-X features at 960
  would have to be recomputed on line (about 35x the student's forward cost). The arm is therefore an
  output-level analogue that isolates the one thing the FGD normalisation affects, namely *where* the
  foreground mask lies. A label's KD term is kept only if its selected anchor's cell lies inside the FGD
  foreground mask of that image and stride. Mask extents follow `yzd-v/FGD`,
  `mmdet/distillation/losses/fgd.py` (checked against the file): box / shape x feature size, `floor` on the
  min corner, `ceil` on the max corner, inclusive write, union over the image's GT boxes.
  `Unpadded` uses the resized image shape before padding (FGD's `img_metas['img_shape']`) with box
  coordinates relative to that image, on the feature map of the padded 960 x 960 input. `PadFixed` uses the
  padded shape. The teacher target at a kept anchor is the same in both; only the gating differs.
  Self-test at initial weights: `PadFixed` keeps 100% of selected anchors (so it is `FixAll`), `Unpadded`
  keeps about 70% (tall 68%, wide 70%, square 100%). `PadFixed` is run once (seed 42) as an identity check.
  This arm does not reproduce FGD's feature imitation, attention or global terms, and must not be
  described as "FGD".
- **Soft-IoU.** With gamma = 1 the weights of rejected rows are about 0.99 (median gate IoU 0.9865), which is
  `FixAll` to within 1%. gamma = 50 puts half weight at the median IoU of rows the hard gate rejects
  (ln 0.5 / ln 0.9865 = 51). Resulting weights: stock-admitted rows 0.998 on average, stock-rejected rows
  0.484, effective fraction 0.834.

### Suite E3-B: dose-response and subgroup-biased thinning (corrected mapping)

| arm | rows | definition |
|---|---|---|
| `FixAll` | 10,476 (100%) | shared with E3-A |
| `U70`, `U50`, `U25`, `U10` | 7,333 / 5,238 / 2,619 / 1,048 | nested prefixes of one `random.Random(seed)` shuffle of the sorted row keys; fixed for all epochs |
| `NoKD` | 0 | shared with E3-A |
| `TallStarved50` | 5,238 (50%) | every row on a tall image dropped (2,042 rows), then the first 5,238 rows on non-tall images in the same shuffle order as `U50` of that seed |

`TallStarved50` vs `U50` is compared on overall mAP50-95 and on the tall-image slice. Because the stock gate is
not tall-biased here (section 4), `StockGate` vs `FixAll` on `stockgeom_differs` is the matching test for the
gate's own bias.

Keep-sets and weights are in `E3/masks/` with sha256 in `masks/MASKS_MANIFEST.json`
(built by `code/e3_make_masks.py` from the audit CSV before the freeze).

## 6. Seeds, queue and budget

- Seeds 42, 1337, 20260703 for every trained arm: 14 arms x 3 = 42 runs, plus `FGDMaskPadFixed` seed 42.
- Throughput on GPU 2 is about 100–115 img/s in total regardless of the number of lanes, so a KD run of
  5 epochs takes about 13 minutes of a lane. Two lanes: about 2.5 h per tier.
- Tier 1 (runs first, seed-blocked): `NoKD, FixAll, StockGate, LegacyFloatPad, U50, TallStarved50, U25`.
- Tier 2: `RespKD, BoxKD, FGDMaskUnpadded, ConfSel, SoftIoU, U70, U10`, then `FGDMaskPadFixed` seed 42.
- A run directory is never overwritten. A failed run is reported as failed; it is rerun only for an
  infrastructure failure (process killed, I/O error), under the same name after the failed directory is moved
  to `runs_failed/`, and the rerun is listed in the results.

## 7. Evaluation

`code/e3_eval.py`, on GPU 2: Ultralytics val pass over all 3,863 val images (imgsz 960, batch 32, conf 0.001,
max_det 300, fp32, `last.pt`) with `save_json`; then `faster_coco_eval` 1.7.2 `COCOeval_faster` (bbox) against
`dataset/val_gt_coco.json`.

- Primary metric: mAP50-95, all images, mean over the 3 classes.
- Also: mAP50, mAP75, AR100, per-class AP, and all of these on the image slices tall, square, wide,
  `stockgeom_differs`, `stockgeom_same`.
- Ultralytics' own mAP is not used. It is inflated when recall is truncated: for the stock 150-epoch
  checkpoints it reads 0.106 / 0.130 where COCOeval gives 0.076 / 0.088.

## 8. Analysis (fixed now)

- Per arm: mean and sample SD over 3 seeds, with the three per-seed values.
- Contrasts are paired by seed (same seed, same data order): mean difference, per-seed differences, number of
  positive differences, t interval with 2 degrees of freedom. Three seeds cannot give a small p-value for a
  small effect (a two-sided paired t-test needs |t| > 4.30); the per-seed sign pattern is reported for that
  reason and no contrast is called significant on p alone.
- Primary contrasts: `FixAll - NoKD`; `StockGate - FixAll` and `LegacyFloatPad - FixAll` (overall and on
  `stockgeom_differs`); `TallStarved50 - U50` (overall and tall).
- Secondary: `RespKD`, `BoxKD` vs `NoKD` and vs `FixAll`; `FGDMaskUnpadded - FixAll`; `ConfSel - StockGate`
  (same row budget); `SoftIoU - StockGate` and `- FixAll`; `U70 - StockGate`.
- Dose-response: mAP50-95 against admitted fraction (0, 0.10, 0.25, 0.50, 0.70, 1.0) over 18 runs: OLS slope
  with SE and Spearman rho, for overall and each slice.
- No arm, seed, slice or metric is dropped after seeing results. No multiplicity correction is applied; the
  secondary contrasts are descriptive.
- Per-run admission is logged (`e3_run_info.json`: rows admitted per epoch, FGD mask hit rates) and compared
  with the audit counts above.

## 9. What this experiment can and cannot show

- It is a 5-epoch fine-tune of a COCO-pretrained student on a COCO subset; absolute mAP and effect sizes are
  not comparable with the 150-epoch stock runs.
- The KD gain target of +0.015 to +0.03 mAP50-95 for `FixAll - NoKD` is a hope, not a criterion. The pilot
  gain is +0.013 after picking the best of three KD weights; the confirmatory result is reported whatever
  it is.
- With the calibrated (1x) KD weight there is no KD gain in this recipe. Any statement about E3 has to say
  that the KD weight was raised fourfold.
- The No-KD student here (about 0.24 mAP50-95) is three times better than the stock 150-epoch No-KD run
  (0.076 under the same evaluator). The stock recipe's KD gain was measured on a badly trained baseline.
- Three seeds per arm.

## 10. Pilot with the frozen recipe (seed 7, 5 epochs)

Run through the same queue runner, trainer and evaluator as the confirmatory runs (2 lanes, GPU 2).

| run (seed 7) | KD weight | COCOeval mAP50-95 | mAP50 | AR100 | tall | square | wide | stockgeom_differs |
|---|---|---|---|---|---|---|---|---|
| NoKD | – | 0.2373 | 0.3779 | 0.5568 | 0.3031 | 0.2632 | 0.2254 | 0.2755 |
| FixAll | 1x (calibrated) | 0.2371 | 0.3820 | 0.5716 | 0.2805 | 0.2701 | 0.2334 | 0.3057 |
| FixAll | 4x | 0.2505 | 0.4014 | 0.5791 | 0.2949 | 0.2818 | 0.2463 | 0.3017 |
| FixAll | 12x | 0.2404 | 0.3772 | 0.6059 | 0.2998 | 0.2711 | 0.2287 | 0.2980 |

- `FixAll - NoKD`: -0.0002 at 1x, **+0.0132 at 4x**, +0.0031 at 12x. 4x adopted by the rule in section 3.
- Run-time admission in the FixAll pilot: 10,476 box rows and 9,504 class rows in each of the 5 epochs, as
  in the audit. Mean KD-to-task loss ratio 0.08 at 1x, 0.28 at 4x, 0.68 at 12x.
- Wall time with 2 lanes: NoKD 653 s, FixAll 777 s (the second half of FixAll ran alone).
- One seed; slice differences in this table are not evidence of anything.
