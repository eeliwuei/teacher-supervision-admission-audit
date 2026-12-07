Generated from 43 evaluated confirmatory runs.

## Table 1. Arms: COCOeval mAP50-95 on the 3,863-image val_holdout (mean over seeds, sample SD)

| arm | seeds | rows admitted per epoch | overall mean | SD | per seed (42, 1337, 20260703) | mAP50 | tall | square | wide | stockgeom_differs | stockgeom_same |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NoKD | 3 | 0 (0.0%) | 0.2392 | 0.0029 | 0.2364 0.2422 0.2391 | 0.3827 | 0.2931 | 0.2398 | 0.2307 | 0.3092 | 0.2313 |
| RespKD | 3 | 10476 (100.0%) | 0.2502 | 0.0042 | 0.2533 0.2518 0.2455 | 0.3967 | 0.3018 | 0.3064 | 0.2407 | 0.3140 | 0.2451 |
| BoxKD | 3 | 10476 (100.0%) | 0.2368 | 0.0101 | 0.2310 0.2484 0.2309 | 0.3800 | 0.2797 | 0.2629 | 0.2296 | 0.2973 | 0.2314 |
| FGDMaskUnpadded | 3 | 10476 (100.0%) | 0.2445 | 0.0109 | 0.2566 0.2417 0.2352 | 0.3856 | 0.2933 | 0.2637 | 0.2354 | 0.3117 | 0.2369 |
| FGDMaskPadFixed | 1 | 10476 (100.0%) | 0.2523 | – | 0.2523 | 0.3987 | 0.3233 | 0.2695 | 0.2375 | 0.3145 | 0.2495 |
| ConfSel | 3 | 7123 (68.0%) | 0.2469 | 0.0045 | 0.2507 0.2481 0.2419 | 0.3938 | 0.2984 | 0.2794 | 0.2395 | 0.3055 | 0.2453 |
| SoftIoU | 3 | 10476 (100.0%) | 0.2486 | 0.0094 | 0.2595 0.2429 0.2433 | 0.3880 | 0.3023 | 0.3036 | 0.2415 | 0.3024 | 0.2435 |
| StockGate | 3 | 7123 (68.0%) | 0.2525 | 0.0072 | 0.2537 0.2591 0.2449 | 0.3901 | 0.3040 | 0.2823 | 0.2462 | 0.3333 | 0.2431 |
| LegacyFloatPad | 3 | 5985 (57.1%) | 0.2435 | 0.0049 | 0.2483 0.2435 0.2386 | 0.3854 | 0.2976 | 0.2285 | 0.2365 | 0.3033 | 0.2361 |
| FixAll | 3 | 10476 (100.0%) | 0.2434 | 0.0042 | 0.2467 0.2386 0.2449 | 0.3867 | 0.2969 | 0.2580 | 0.2354 | 0.3083 | 0.2376 |
| U70 | 3 | 7333 (70.0%) | 0.2515 | 0.0041 | 0.2559 0.2507 0.2478 | 0.3949 | 0.3033 | 0.2550 | 0.2447 | 0.3111 | 0.2469 |
| U50 | 3 | 5238 (50.0%) | 0.2520 | 0.0114 | 0.2650 0.2444 0.2465 | 0.3943 | 0.2985 | 0.2773 | 0.2427 | 0.3039 | 0.2492 |
| U25 | 3 | 2619 (25.0%) | 0.2476 | 0.0042 | 0.2453 0.2524 0.2451 | 0.3859 | 0.2864 | 0.2687 | 0.2427 | 0.3043 | 0.2444 |
| U10 | 3 | 1048 (10.0%) | 0.2407 | 0.0086 | 0.2472 0.2441 0.2310 | 0.3773 | 0.2826 | 0.2604 | 0.2349 | 0.2842 | 0.2402 |
| TallStarved50 | 3 | 5238 (50.0%) | 0.2487 | 0.0129 | 0.2593 0.2525 0.2344 | 0.3953 | 0.2894 | 0.2849 | 0.2431 | 0.3204 | 0.2418 |

## Table 2. Per-class AP50-95 (mean over seeds)

| arm | knife | baseball bat | scissors |
|---|---|---|---|
| NoKD | 0.1913 | 0.3318 | 0.1946 |
| RespKD | 0.2032 | 0.3455 | 0.2019 |
| BoxKD | 0.1864 | 0.3296 | 0.1943 |
| FGDMaskUnpadded | 0.1980 | 0.3340 | 0.2015 |
| FGDMaskPadFixed | 0.1999 | 0.3475 | 0.2094 |
| ConfSel | 0.2058 | 0.3415 | 0.1934 |
| SoftIoU | 0.2030 | 0.3387 | 0.2040 |
| StockGate | 0.2055 | 0.3462 | 0.2060 |
| LegacyFloatPad | 0.2019 | 0.3311 | 0.1974 |
| FixAll | 0.2007 | 0.3344 | 0.1951 |
| U70 | 0.2049 | 0.3498 | 0.1997 |
| U50 | 0.2059 | 0.3562 | 0.1938 |
| U25 | 0.1988 | 0.3453 | 0.1987 |
| U10 | 0.1934 | 0.3266 | 0.2023 |
| TallStarved50 | 0.2055 | 0.3381 | 0.2024 |

## Table 3. Paired contrasts (A minus B, same seed), mAP50-95

| contrast | slice | pairs | mean diff | per-seed diffs | positive | 95% t interval | p (2-sided, df = pairs - 1) |
|---|---|---|---|---|---|---|---|
| KD gain, all rows (FixAll - NoKD) | overall | 3 | +0.0042 | +0.0103 -0.0035 +0.0058 | 2/3 | [-0.0133, +0.0217] | 0.412 |
| KD gain, all rows (FixAll - NoKD) | tall | 3 | +0.0038 | +0.0128 +0.0112 -0.0127 | 2/3 | [-0.0318, +0.0393] | 0.693 |
| KD gain, all rows (FixAll - NoKD) | stockgeom_differs | 3 | -0.0009 | -0.0109 -0.0039 +0.0122 | 1/3 | [-0.0302, +0.0285] | 0.9104 |
| Stock gate vs all rows (StockGate - FixAll) | overall | 3 | +0.0091 | +0.0070 +0.0204 -0.0000 | 2/3 | [-0.0167, +0.0350] | 0.2676 |
| Stock gate vs all rows (StockGate - FixAll) | tall | 3 | +0.0072 | -0.0190 +0.0219 +0.0186 | 2/3 | [-0.0493, +0.0636] | 0.6389 |
| Stock gate vs all rows (StockGate - FixAll) | stockgeom_differs | 3 | +0.0250 | +0.0467 +0.0323 -0.0041 | 2/3 | [-0.0400, +0.0899] | 0.2401 |
| Legacy float-pad gate vs all rows (LegacyFloatPad - FixAll) | overall | 3 | +0.0001 | +0.0016 +0.0049 -0.0063 | 2/3 | [-0.0143, +0.0144] | 0.9887 |
| Legacy float-pad gate vs all rows (LegacyFloatPad - FixAll) | tall | 3 | +0.0008 | +0.0139 -0.0161 +0.0045 | 2/3 | [-0.0373, +0.0388] | 0.9382 |
| Legacy float-pad gate vs all rows (LegacyFloatPad - FixAll) | stockgeom_differs | 3 | -0.0050 | +0.0222 +0.0068 -0.0440 | 2/3 | [-0.0910, +0.0810] | 0.8254 |
| Legacy float-pad vs stock gate (LegacyFloatPad - StockGate) | overall | 3 | -0.0091 | -0.0054 -0.0155 -0.0063 | 0/3 | [-0.0230, +0.0049] | 0.1073 |
| Legacy float-pad vs stock gate (LegacyFloatPad - StockGate) | tall | 3 | -0.0064 | +0.0329 -0.0380 -0.0142 | 1/3 | [-0.0960, +0.0832] | 0.7872 |
| Legacy float-pad vs stock gate (LegacyFloatPad - StockGate) | stockgeom_differs | 3 | -0.0300 | -0.0245 -0.0255 -0.0399 | 0/3 | [-0.0514, -0.0085] | 0.0266 |
| Stock gate vs no KD (StockGate - NoKD) | overall | 3 | +0.0133 | +0.0172 +0.0169 +0.0058 | 3/3 | [-0.0028, +0.0294] | 0.0708 |
| Stock gate vs no KD (StockGate - NoKD) | tall | 3 | +0.0109 | -0.0062 +0.0332 +0.0059 | 2/3 | [-0.0391, +0.0611] | 0.4463 |
| Stock gate vs no KD (StockGate - NoKD) | stockgeom_differs | 3 | +0.0241 | +0.0358 +0.0284 +0.0081 | 3/3 | [-0.0115, +0.0597] | 0.1005 |
| Legacy float-pad gate vs no KD (LegacyFloatPad - NoKD) | overall | 3 | +0.0042 | +0.0119 +0.0014 -0.0005 | 2/3 | [-0.0123, +0.0208] | 0.3858 |
| Legacy float-pad gate vs no KD (LegacyFloatPad - NoKD) | tall | 3 | +0.0045 | +0.0267 -0.0048 -0.0083 | 1/3 | [-0.0433, +0.0524] | 0.7226 |
| Legacy float-pad gate vs no KD (LegacyFloatPad - NoKD) | stockgeom_differs | 3 | -0.0059 | +0.0113 +0.0029 -0.0318 | 2/3 | [-0.0626, +0.0509] | 0.6994 |
| Response (cls-only) KD vs no KD (RespKD - NoKD) | overall | 3 | +0.0110 | +0.0169 +0.0096 +0.0064 | 3/3 | [-0.0024, +0.0243] | 0.0716 |
| Response (cls-only) KD vs no KD (RespKD - NoKD) | tall | 3 | +0.0087 | +0.0169 +0.0136 -0.0044 | 2/3 | [-0.0197, +0.0371] | 0.3176 |
| Response (cls-only) KD vs no KD (RespKD - NoKD) | stockgeom_differs | 3 | +0.0049 | -0.0153 +0.0458 -0.0160 | 1/3 | [-0.0832, +0.0929] | 0.8349 |
| Box-only KD vs no KD (BoxKD - NoKD) | overall | 3 | -0.0024 | -0.0054 +0.0062 -0.0081 | 1/3 | [-0.0214, +0.0165] | 0.6358 |
| Box-only KD vs no KD (BoxKD - NoKD) | tall | 3 | -0.0134 | -0.0007 -0.0078 -0.0316 | 0/3 | [-0.0536, +0.0269] | 0.2888 |
| Box-only KD vs no KD (BoxKD - NoKD) | stockgeom_differs | 3 | -0.0119 | -0.0234 +0.0042 -0.0166 | 1/3 | [-0.0477, +0.0238] | 0.2871 |
| All rows (box+cls) vs cls-only (FixAll - RespKD) | overall | 3 | -0.0068 | -0.0066 -0.0131 -0.0006 | 0/3 | [-0.0224, +0.0088] | 0.2023 |
| All rows (box+cls) vs cls-only (FixAll - RespKD) | tall | 3 | -0.0050 | -0.0041 -0.0024 -0.0084 | 0/3 | [-0.0126, +0.0027] | 0.1084 |
| All rows (box+cls) vs cls-only (FixAll - RespKD) | stockgeom_differs | 3 | -0.0057 | +0.0044 -0.0497 +0.0281 | 2/3 | [-0.1048, +0.0934] | 0.8272 |
| All rows (box+cls) vs box-only (FixAll - BoxKD) | overall | 3 | +0.0066 | +0.0157 -0.0098 +0.0140 | 2/3 | [-0.0287, +0.0420] | 0.5049 |
| All rows (box+cls) vs box-only (FixAll - BoxKD) | tall | 3 | +0.0171 | +0.0135 +0.0191 +0.0189 | 3/3 | [+0.0092, +0.0250] | 0.0113 |
| All rows (box+cls) vs box-only (FixAll - BoxKD) | stockgeom_differs | 3 | +0.0111 | +0.0126 -0.0081 +0.0288 | 2/3 | [-0.0348, +0.0570] | 0.4083 |
| FGD-style mask, unpadded vs pad-fixed(=FixAll) (FGDMaskUnpadded - FixAll) | overall | 3 | +0.0011 | +0.0099 +0.0031 -0.0097 | 2/3 | [-0.0236, +0.0257] | 0.8666 |
| FGD-style mask, unpadded vs pad-fixed(=FixAll) (FGDMaskUnpadded - FixAll) | tall | 3 | -0.0036 | -0.0062 -0.0016 -0.0030 | 0/3 | [-0.0095, +0.0023] | 0.1188 |
| FGD-style mask, unpadded vs pad-fixed(=FixAll) (FGDMaskUnpadded - FixAll) | stockgeom_differs | 3 | +0.0034 | +0.0153 +0.0182 -0.0233 | 2/3 | [-0.0541, +0.0609] | 0.8228 |
| FGD-style mask unpadded vs no KD (FGDMaskUnpadded - NoKD) | overall | 3 | +0.0053 | +0.0201 -0.0005 -0.0038 | 1/3 | [-0.0270, +0.0375] | 0.5545 |
| FGD-style mask unpadded vs no KD (FGDMaskUnpadded - NoKD) | tall | 3 | +0.0002 | +0.0066 +0.0097 -0.0158 | 2/3 | [-0.0343, +0.0346] | 0.9855 |
| FGD-style mask unpadded vs no KD (FGDMaskUnpadded - NoKD) | stockgeom_differs | 3 | +0.0025 | +0.0044 +0.0143 -0.0111 | 2/3 | [-0.0293, +0.0343] | 0.7641 |
| Confidence-selective vs stock gate (same row budget) (ConfSel - StockGate) | overall | 3 | -0.0056 | -0.0030 -0.0110 -0.0030 | 0/3 | [-0.0171, +0.0059] | 0.1687 |
| Confidence-selective vs stock gate (same row budget) (ConfSel - StockGate) | tall | 3 | -0.0056 | +0.0252 -0.0301 -0.0120 | 1/3 | [-0.0757, +0.0645] | 0.7637 |
| Confidence-selective vs stock gate (same row budget) (ConfSel - StockGate) | stockgeom_differs | 3 | -0.0278 | -0.0195 -0.0113 -0.0526 | 0/3 | [-0.0822, +0.0266] | 0.1587 |
| Confidence-selective vs all rows (ConfSel - FixAll) | overall | 3 | +0.0035 | +0.0040 +0.0094 -0.0030 | 2/3 | [-0.0120, +0.0190] | 0.4363 |
| Confidence-selective vs all rows (ConfSel - FixAll) | tall | 3 | +0.0016 | +0.0063 -0.0081 +0.0066 | 2/3 | [-0.0193, +0.0225] | 0.7751 |
| Confidence-selective vs all rows (ConfSel - FixAll) | stockgeom_differs | 3 | -0.0028 | +0.0272 +0.0210 -0.0567 | 2/3 | [-0.1190, +0.1133] | 0.9258 |
| Soft-IoU weighting vs stock gate (SoftIoU - StockGate) | overall | 3 | -0.0040 | +0.0058 -0.0161 -0.0016 | 1/3 | [-0.0317, +0.0238] | 0.6004 |
| Soft-IoU weighting vs stock gate (SoftIoU - StockGate) | tall | 3 | -0.0017 | +0.0300 -0.0326 -0.0025 | 1/3 | [-0.0795, +0.0761] | 0.9338 |
| Soft-IoU weighting vs stock gate (SoftIoU - StockGate) | stockgeom_differs | 3 | -0.0309 | -0.0316 -0.0380 -0.0231 | 0/3 | [-0.0495, -0.0123] | 0.019 |
| Soft-IoU weighting vs all rows (SoftIoU - FixAll) | overall | 3 | +0.0052 | +0.0128 +0.0043 -0.0016 | 2/3 | [-0.0127, +0.0231] | 0.341 |
| Soft-IoU weighting vs all rows (SoftIoU - FixAll) | tall | 3 | +0.0055 | +0.0110 -0.0107 +0.0161 | 2/3 | [-0.0298, +0.0408] | 0.5725 |
| Soft-IoU weighting vs all rows (SoftIoU - FixAll) | stockgeom_differs | 3 | -0.0059 | +0.0151 -0.0057 -0.0271 | 1/3 | [-0.0584, +0.0465] | 0.6743 |
| Uniform 70% vs all rows (U70 - FixAll) | overall | 3 | +0.0081 | +0.0092 +0.0121 +0.0029 | 3/3 | [-0.0036, +0.0198] | 0.0973 |
| Uniform 70% vs all rows (U70 - FixAll) | tall | 3 | +0.0065 | +0.0091 +0.0141 -0.0037 | 2/3 | [-0.0163, +0.0293] | 0.3461 |
| Uniform 70% vs all rows (U70 - FixAll) | stockgeom_differs | 3 | +0.0028 | +0.0114 +0.0112 -0.0143 | 2/3 | [-0.0339, +0.0395] | 0.7745 |
| Uniform 50% vs all rows (U50 - FixAll) | overall | 3 | +0.0086 | +0.0183 +0.0058 +0.0016 | 3/3 | [-0.0131, +0.0302] | 0.2315 |
| Uniform 50% vs all rows (U50 - FixAll) | tall | 3 | +0.0017 | -0.0048 -0.0092 +0.0191 | 1/3 | [-0.0362, +0.0396] | 0.866 |
| Uniform 50% vs all rows (U50 - FixAll) | stockgeom_differs | 3 | -0.0044 | +0.0175 +0.0055 -0.0362 | 2/3 | [-0.0744, +0.0656] | 0.8125 |
| Uniform 25% vs all rows (U25 - FixAll) | overall | 3 | +0.0042 | -0.0014 +0.0138 +0.0002 | 2/3 | [-0.0165, +0.0249] | 0.4728 |
| Uniform 25% vs all rows (U25 - FixAll) | tall | 3 | -0.0104 | -0.0214 -0.0035 -0.0064 | 0/3 | [-0.0342, +0.0133] | 0.1991 |
| Uniform 25% vs all rows (U25 - FixAll) | stockgeom_differs | 3 | -0.0040 | +0.0047 +0.0108 -0.0276 | 2/3 | [-0.0554, +0.0473] | 0.767 |
| Uniform 10% vs all rows (U10 - FixAll) | overall | 3 | -0.0027 | +0.0005 +0.0054 -0.0139 | 2/3 | [-0.0276, +0.0223] | 0.6923 |
| Uniform 10% vs all rows (U10 - FixAll) | tall | 3 | -0.0143 | +0.0226 -0.0297 -0.0358 | 1/3 | [-0.0941, +0.0655] | 0.5216 |
| Uniform 10% vs all rows (U10 - FixAll) | stockgeom_differs | 3 | -0.0241 | -0.0261 +0.0040 -0.0503 | 1/3 | [-0.0917, +0.0435] | 0.2647 |
| Uniform 70% vs stock gate (68%) (U70 - StockGate) | overall | 3 | -0.0011 | +0.0023 -0.0084 +0.0029 | 2/3 | [-0.0168, +0.0147] | 0.7969 |
| Uniform 70% vs stock gate (68%) (U70 - StockGate) | tall | 3 | -0.0007 | +0.0281 -0.0079 -0.0224 | 1/3 | [-0.0653, +0.0639] | 0.967 |
| Uniform 70% vs stock gate (68%) (U70 - StockGate) | stockgeom_differs | 3 | -0.0222 | -0.0353 -0.0210 -0.0102 | 0/3 | [-0.0534, +0.0091] | 0.0927 |
| Tall-starved 50% vs uniform 50% (TallStarved50 - U50) | overall | 3 | -0.0033 | -0.0058 +0.0081 -0.0121 | 1/3 | [-0.0289, +0.0224] | 0.638 |
| Tall-starved 50% vs uniform 50% (TallStarved50 - U50) | tall | 3 | -0.0091 | +0.0063 -0.0131 -0.0206 | 1/3 | [-0.0435, +0.0253] | 0.3728 |
| Tall-starved 50% vs uniform 50% (TallStarved50 - U50) | stockgeom_differs | 3 | +0.0164 | +0.0144 +0.0173 +0.0176 | 3/3 | [+0.0121, +0.0208] | 0.0037 |

## Table 4. Dose-response over uniform retention (NoKD, U10, U25, U50, U70, FixAll)

| slice | runs | mean mAP50-95 at 0 / 10 / 25 / 50 / 70 / 100% | OLS slope per unit fraction (SE) | p (slope) | Spearman rho (p) |
|---|---|---|---|---|---|
| overall | 18 | 0.2392 / 0.2408 / 0.2476 / 0.2520 / 0.2515 / 0.2434 | +0.0065 (0.0050) | 0.2107 | +0.436 (0.0707) |
| tall | 18 | 0.2931 / 0.2826 / 0.2864 / 0.2985 / 0.3033 / 0.2968 | +0.0137 (0.0129) | 0.3054 | +0.248 (0.3217) |
| square | 18 | 0.2398 / 0.2604 / 0.2687 / 0.2773 / 0.2550 / 0.2580 | +0.0078 (0.0197) | 0.6969 | +0.116 (0.6467) |
| wide | 18 | 0.2307 / 0.2349 / 0.2427 / 0.2427 / 0.2447 / 0.2354 | +0.0054 (0.0051) | 0.2987 | +0.386 (0.1140) |
| stockgeom_differs | 18 | 0.3092 / 0.2842 / 0.3043 / 0.3039 / 0.3111 / 0.3083 | +0.0118 (0.0092) | 0.2151 | +0.210 (0.4028) |
| stockgeom_same | 18 | 0.2313 / 0.2402 / 0.2443 / 0.2492 / 0.2469 / 0.2376 | +0.0056 (0.0059) | 0.3609 | +0.404 (0.0960) |
