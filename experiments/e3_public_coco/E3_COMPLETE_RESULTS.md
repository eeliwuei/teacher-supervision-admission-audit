# E3 results — public COCO comparative distillation and supervision thinning

**Status: COMPLETE.** 43 of 43 runs finished with `train_rc=0 eval_rc=0`; none was rerun.
Queue ran 2026-12-06 17:27:49 to 22:20:16 UTC (4 h 52 min) on server102, physical GPU 2 only.

- Protocol: `PROTOCOL_E3_PUBLIC_COCO.md`, sha256 `d1172488a1f3d45fccf05a84b826a2038de29f881e37ee685f0fe1634f198e94`,
  frozen before the first confirmatory run.
- Benchmark, speed measurements and the two host incidents: `E3_BENCHMARK_AND_PLAN.md`.
- Generated tables (all contrasts, all slices): `results/E3_TABLES.md`. Per-run rows: `results/e3_runs.csv`.
  Arm means: `results/e3_arm_summary.csv`. Contrasts: `results/e3_contrasts.csv`. Everything: `results/e3_summary.json`.
- Metric: `faster_coco_eval` mAP50-95 of the final-epoch EMA weights on the full 3,863-image `val_holdout`
  (1,206 boxes). Seeds 42, 1337, 20260703. Recipe: YOLO26n, imgsz 960, 5 epochs, SGD lr0 0.003, KD weight
  4x the calibrated lambdas, 8,000 curated train images.

## Conclusion

**No arm is distinguishable from any other, or from No-KD, at three seeds.** The suite does not show the
hoped-for distillation gain, and it shows no cost of thinning supervision.

- `FixAll - NoKD` = **+0.0042** (per seed +0.0103, -0.0035, +0.0058; 95% interval [-0.013, +0.022]).
  The +0.015 to +0.03 target is not met.
- The 14 arm means span 0.2368 to 0.2525. The spread between arms (0.016) is about the same as the spread
  between seeds inside one arm (SD 0.003 to 0.013).
- **Noise floor, measured directly:** `FGDMaskPadFixed` seed 42 applies exactly the same loss as `FixAll`
  seed 42 (mask hit rate 1.000, same rows, same seed) and scored 0.2523 against 0.2467. Two runs of the
  same treatment and seed differ by 0.0056, so training is not bit-reproducible despite
  `deterministic=True`, and "paired by seed" removes little noise. Every difference below is of this size.

## Table 1. All arms

| arm | suite | rows admitted per epoch | mean | SD | seed 42 | seed 1337 | seed 20260703 | tall | stockgeom_differs |
|---|---|---|---|---|---|---|---|---|---|
| NoKD | A, B | 0 | 0.2392 | 0.0029 | 0.2364 | 0.2422 | 0.2391 | 0.2931 | 0.3092 |
| RespKD (class KD only) | A | 9,504 class | 0.2502 | 0.0042 | 0.2533 | 0.2518 | 0.2455 | 0.3018 | 0.3140 |
| BoxKD (box KD only) | A | 10,476 box | 0.2368 | 0.0101 | 0.2310 | 0.2484 | 0.2309 | 0.2797 | 0.2973 |
| FGDMaskUnpadded | A | 10,476 available, 74% kept by the mask | 0.2445 | 0.0109 | 0.2566 | 0.2417 | 0.2352 | 0.2933 | 0.3117 |
| FGDMaskPadFixed (identity check) | A | 10,476, 100% kept | 0.2523 | – | 0.2523 | – | – | 0.3233 | 0.3145 |
| ConfSel | A | 7,123 (68.0%) | 0.2469 | 0.0045 | 0.2507 | 0.2481 | 0.2419 | 0.2984 | 0.3055 |
| SoftIoU (gamma 50) | A | 10,476, weight sum 8,733 | 0.2486 | 0.0094 | 0.2595 | 0.2429 | 0.2433 | 0.3023 | 0.3024 |
| StockGate | A | 7,123 (68.0%) | 0.2525 | 0.0072 | 0.2537 | 0.2591 | 0.2449 | 0.3040 | 0.3333 |
| LegacyFloatPad | A | 5,985 (57.1%) | 0.2435 | 0.0049 | 0.2483 | 0.2435 | 0.2386 | 0.2976 | 0.3033 |
| FixAll | A, B | 10,476 (100%) | 0.2434 | 0.0042 | 0.2467 | 0.2386 | 0.2449 | 0.2969 | 0.3083 |
| U70 | B | 7,333 (70%) | 0.2515 | 0.0041 | 0.2559 | 0.2507 | 0.2478 | 0.3033 | 0.3111 |
| U50 | B | 5,238 (50%) | 0.2520 | 0.0114 | 0.2650 | 0.2444 | 0.2465 | 0.2985 | 0.3039 |
| U25 | B | 2,619 (25%) | 0.2476 | 0.0042 | 0.2453 | 0.2524 | 0.2451 | 0.2864 | 0.3043 |
| U10 | B | 1,048 (10%) | 0.2407 | 0.0086 | 0.2472 | 0.2441 | 0.2310 | 0.2826 | 0.2842 |
| TallStarved50 | B | 5,238 (50%), none on tall images | 0.2487 | 0.0129 | 0.2593 | 0.2525 | 0.2344 | 0.2894 | 0.3204 |

Slices: tall = 880 images, 240 boxes; `stockgeom_differs` = 1,003 images, 303 boxes (images where the stock
adapter's resize differs from Ultralytics'; the stock gate admits 6 of 2,416 training rows on such images).
Square, wide, per-class and mAP50 columns are in `results/E3_TABLES.md`.

## Suite E3-A: comparative KD and attachment baselines

Paired differences, overall mAP50-95 (3 pairs; the t interval has 2 degrees of freedom):

| contrast | mean diff | per-seed diffs | positive | 95% interval | p |
|---|---|---|---|---|---|
| FixAll - NoKD | +0.0042 | +0.0103, -0.0035, +0.0058 | 2/3 | [-0.013, +0.022] | 0.41 |
| RespKD - NoKD | +0.0110 | +0.0169, +0.0096, +0.0064 | 3/3 | [-0.002, +0.024] | 0.07 |
| BoxKD - NoKD | -0.0024 | -0.0054, +0.0062, -0.0081 | 1/3 | [-0.021, +0.017] | 0.64 |
| FixAll - RespKD | -0.0068 | -0.0066, -0.0131, -0.0006 | 0/3 | [-0.022, +0.009] | 0.20 |
| StockGate - NoKD | +0.0133 | +0.0172, +0.0169, +0.0058 | 3/3 | [-0.003, +0.029] | 0.07 |
| StockGate - FixAll | +0.0091 | +0.0070, +0.0204, -0.0000 | 2/3 | [-0.017, +0.035] | 0.27 |
| LegacyFloatPad - FixAll | +0.0001 | +0.0016, +0.0049, -0.0063 | 2/3 | [-0.014, +0.014] | 0.99 |
| LegacyFloatPad - StockGate | -0.0091 | -0.0054, -0.0155, -0.0063 | 0/3 | [-0.023, +0.005] | 0.11 |
| FGDMaskUnpadded - FixAll | +0.0011 | +0.0099, +0.0031, -0.0097 | 2/3 | [-0.024, +0.026] | 0.87 |
| ConfSel - StockGate (same 7,123-row budget) | -0.0056 | -0.0030, -0.0110, -0.0030 | 0/3 | [-0.017, +0.006] | 0.17 |
| ConfSel - FixAll | +0.0035 | +0.0040, +0.0094, -0.0030 | 2/3 | [-0.012, +0.019] | 0.44 |
| SoftIoU - FixAll | +0.0052 | +0.0128, +0.0043, -0.0016 | 2/3 | [-0.013, +0.023] | 0.34 |
| SoftIoU - StockGate | -0.0040 | +0.0058, -0.0161, -0.0016 | 1/3 | [-0.032, +0.024] | 0.60 |

What can be said:

- **Class KD carries whatever benefit there is; box KD carries none.** Class-only KD is +0.011 over No-KD on
  all three seeds; box-only KD is -0.002; adding box KD to class KD (`FixAll - RespKD`) is -0.007 on all
  three seeds. None of these intervals excludes zero.
- **The stock gate did not hurt.** `StockGate` has the highest mean of any arm and beats `FixAll` by +0.009
  (two of three seeds). On the slice it starves it is +0.025 against `FixAll` (per seed +0.047, +0.032,
  -0.004; interval [-0.040, +0.090]).
- **The legacy float-pad gate equals `FixAll`** (+0.0001) and trails the stock gate by 0.009 on all three
  seeds (p = 0.11).
- **FGD-style unpadded mask: no measurable effect.** The unpadded normalisation removed 26% of the KD
  terms (28% on tall and wide images, 0% on square ones, in all three runs), and the result is +0.001
  against `FixAll`. This is an output-level analogue with cached teacher outputs, not feature-level FGD.
- **Confidence-selective KD is not better than the geometry gate** at the same row budget (-0.006, all three
  seeds negative, p = 0.17).
- **Soft-IoU weighting equals `FixAll`** within noise (+0.005).

## Suite E3-B: dose-response and biased thinning

| fraction of E1 rows | 0% | 10% | 25% | 50% | 70% | 100% |
|---|---|---|---|---|---|---|
| overall mean (3 seeds) | 0.2392 | 0.2407 | 0.2476 | 0.2520 | 0.2515 | 0.2434 |
| tall slice | 0.2931 | 0.2826 | 0.2864 | 0.2985 | 0.3033 | 0.2969 |
| `stockgeom_differs` | 0.3092 | 0.2842 | 0.3043 | 0.3039 | 0.3111 | 0.3083 |

- **No monotone dose-response.** Over 18 runs the OLS slope is +0.0065 mAP per unit fraction (SE 0.0050,
  p = 0.21); Spearman rho +0.44 (p = 0.07). The means rise to 50–70% and fall back at 100%, but the largest
  step is 0.013, about two noise floors.
- `U70 - FixAll` +0.008 (3/3 seeds, p = 0.10); `U50 - FixAll` +0.009 (3/3, p = 0.23);
  `U10 - FixAll` -0.003 (2/3 positive). Removing rows never cost accuracy overall.
- `U70 - StockGate` (70% random vs 68% gate-selected): -0.001 overall.
- **Tall-starved vs uniform at 50%:** overall -0.0033 (per seed -0.0058, +0.0081, -0.0121); on the tall
  slice -0.0091 (per seed +0.0063, -0.0131, -0.0206; interval [-0.044, +0.025]). Removing every teacher row
  from tall images did not measurably lower accuracy on tall images.

A mechanical reason for the flat curve: the stock KD losses are means over the admitted rows of a batch, so
removing rows does not shrink the KD term. The logged KD-to-task loss ratio is 0.26–0.28 in every
box+class arm from 10% to 100% of rows (U10 0.26, U25 0.27, U50 to FixAll 0.27–0.28; class-only 0.21,
box-only 0.065). Thinning changes which labels carry the signal, not how much signal there is.

## Cells with a nominally small p-value

132 contrast-by-slice cells were computed without multiplicity correction. Three have p < 0.05, all on the
303-box `stockgeom_differs` slice, none a primary contrast:

| cell | mean diff | per-seed diffs | p |
|---|---|---|---|
| TallStarved50 - U50 | +0.0164 | +0.0144, +0.0173, +0.0176 | 0.004 |
| SoftIoU - StockGate | -0.0309 | -0.0316, -0.0380, -0.0231 | 0.019 |
| LegacyFloatPad - StockGate | -0.0300 | -0.0245, -0.0255, -0.0399 | 0.027 |

About six such cells are expected by chance. Two of the three say the same thing as the primary table: the
stock gate scores well on the very slice where it admits almost no teacher rows. That runs against the
thinning hypothesis and I have no mechanism for it; I would treat it as unexplained rather than as a result.

## Integrity checks

- Run-time admission equals the training-free audit in every run and every epoch: FixAll 10,476 box /
  9,504 class rows, StockGate 7,123 / 6,459, LegacyFloatPad 5,985 / 5,407, ConfSel 7,123 / 7,123,
  U70 7,333, U50 and TallStarved50 5,238, U25 2,619, U10 1,048, SoftIoU weight sum 8,733.
- `E3Criterion` equals the stock criterion (max abs loss difference 0.0 on 70 batches); the per-image
  target cache equals the stock function (0 mismatches on 480 batches); `audit/selftest*.json`.
- Every job logged `bound to physical GPU 2`. During the queue GPU 0 stayed at 38,085 MiB (vLLM), GPU 1 at
  0 MiB, and available host RAM above 90 GB.
- Seed 7 pilot runs are excluded from every table.

## Limits

- Three seeds, 5 epochs, one student, one teacher. The intervals are wide: the design can exclude a KD gain
  above about +0.022 and a loss below about -0.013 for `FixAll`, nothing finer.
- The recipe is not the stock one (SGD, lr0 0.003, 5 epochs, KD weight 4x chosen on a pilot seed). With the
  calibrated KD weight the pilot gain was -0.0002.
- The No-KD student here (0.239) is three times better than the stock 150-epoch No-KD checkpoint under the
  same evaluator (0.076; stock KD arms 0.088–0.089, one seed each). The stock recipe's KD gain is +0.012
  under COCOeval, half of what Ultralytics reports, on a baseline this recipe beats by 0.16.
- The FGD arm is an analogue of FGD's mask geometry only.
- The locked COCO-val2017 test split was not touched.
