#!/usr/bin/env python3
"""E3: write results/E3_TABLES.md (tables only, generated) from results/e3_summary.json + run infos."""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as K

R = os.path.join(K.E3, "results")
S = json.load(open(os.path.join(R, "e3_summary.json")))
ORDER = ["NoKD", "RespKD", "BoxKD", "FGDMaskUnpadded", "FGDMaskPadFixed", "ConfSel", "SoftIoU", "StockGate", "LegacyFloatPad", "FixAll",
         "U70", "U50", "U25", "U10", "TallStarved50"]
arms = {a["arm"]: a for a in S["arms"]}
L = []
f4 = lambda x: "–" if x in ("", None) else f"{float(x):.4f}"
L.append(f"Generated from {S['n_runs']} evaluated confirmatory runs.\n")
L.append("## Table 1. Arms: COCOeval mAP50-95 on the 3,863-image val_holdout (mean over seeds, sample SD)\n")
L.append("| arm | seeds | rows admitted per epoch | overall mean | SD | per seed (42, 1337, 20260703) | mAP50 | tall | square | wide | stockgeom_differs | stockgeom_same |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for a in ORDER:
    if a not in arms:
        continue
    r = arms[a]
    L.append(f"| {a} | {r['n_seeds']} | {r['admitted_rows_per_epoch']:.0f} ({100 * r['admitted_fraction']:.1f}%) | {f4(r['overall_mAP50-95_mean'])} | "
             f"{f4(r['overall_mAP50-95_sd'])} | {r['overall_mAP50-95_per_seed']} | {f4(r['overall_mAP50_mean'])} | {f4(r['tall_mAP50-95_mean'])} | "
             f"{f4(r['square_mAP50-95_mean'])} | {f4(r['wide_mAP50-95_mean'])} | {f4(r['stockgeom_differs_mAP50-95_mean'])} | {f4(r['stockgeom_same_mAP50-95_mean'])} |")
L.append("\n## Table 2. Per-class AP50-95 (mean over seeds)\n")
L.append("| arm | knife | baseball bat | scissors |")
L.append("|---|---|---|---|")
for a in ORDER:
    if a in arms:
        r = arms[a]
        L.append(f"| {a} | {f4(r['AP50-95_knife_mean'])} | {f4(r['AP50-95_baseball_bat_mean'])} | {f4(r['AP50-95_scissors_mean'])} |")
L.append("\n## Table 3. Paired contrasts (A minus B, same seed), mAP50-95\n")
L.append("| contrast | slice | pairs | mean diff | per-seed diffs | positive | 95% t interval | p (2-sided, df = pairs - 1) |")
L.append("|---|---|---|---|---|---|---|---|")
for c in S["contrasts"]:
    if c["slice"] not in ("overall", "tall", "stockgeom_differs"):
        continue
    ci = f"[{c['ci95_lo']:+.4f}, {c['ci95_hi']:+.4f}]" if "ci95_lo" in c else "–"
    L.append(f"| {c['contrast']} ({c['A']} - {c['B']}) | {c['slice']} | {c['n_pairs']} | {c['mean_diff']:+.4f} | {c['per_seed_diff']} | "
             f"{c['n_positive']}/{c['n_pairs']} | {ci} | {c.get('p_two_sided', '–')} |")
if S.get("dose_response"):
    L.append("\n## Table 4. Dose-response over uniform retention (NoKD, U10, U25, U50, U70, FixAll)\n")
    L.append("| slice | runs | mean mAP50-95 at 0 / 10 / 25 / 50 / 70 / 100% | OLS slope per unit fraction (SE) | p (slope) | Spearman rho (p) |")
    L.append("|---|---|---|---|---|---|")
    for s, d in S["dose_response"].items():
        means = " / ".join(f"{d['means_by_fraction'][k]:.4f}" for k in sorted(d["means_by_fraction"], key=float))
        L.append(f"| {s} | {d['n_runs']} | {means} | {d['slope_mAP_per_unit_fraction']:+.4f} ({d['slope_se']:.4f}) | {d['p_slope']:.4f} | {d['spearman_rho']:+.3f} ({d['spearman_p']:.4f}) |")
open(os.path.join(R, "E3_TABLES.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
