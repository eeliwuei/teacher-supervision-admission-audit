#!/usr/bin/env python3
"""E3 aggregation (CPU): eval/*/metrics_e3.json + runs/*/e3_run_info.json -> CSVs + JSON summary.

Outputs (in E3/results): e3_runs.csv (one row per run), e3_arm_summary.csv, e3_contrasts.csv, e3_summary.json
Contrasts are paired by seed. With 3 seeds the t interval has 2 degrees of freedom; per-seed differences are
always listed so the reader can see the sign pattern.
"""
import csv, json, os, sys
from collections import defaultdict
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as K

OUT = os.path.join(K.E3, "results")
SLICES = ["overall", "tall", "square", "wide", "stockgeom_differs", "stockgeom_same"]
FRACTION = {"NoKD": 0.0, "U10": 0.10, "U25": 0.25, "U50": 0.50, "U70": 0.70, "FixAll": 1.0}
CONTRASTS = [  # (label, arm A, arm B) -> A minus B
    ("KD gain, all rows", "FixAll", "NoKD"),
    ("Stock gate vs all rows", "StockGate", "FixAll"),
    ("Legacy float-pad gate vs all rows", "LegacyFloatPad", "FixAll"),
    ("Legacy float-pad vs stock gate", "LegacyFloatPad", "StockGate"),
    ("Stock gate vs no KD", "StockGate", "NoKD"),
    ("Legacy float-pad gate vs no KD", "LegacyFloatPad", "NoKD"),
    ("Response (cls-only) KD vs no KD", "RespKD", "NoKD"),
    ("Box-only KD vs no KD", "BoxKD", "NoKD"),
    ("All rows (box+cls) vs cls-only", "FixAll", "RespKD"),
    ("All rows (box+cls) vs box-only", "FixAll", "BoxKD"),
    ("FGD-style mask, unpadded vs pad-fixed(=FixAll)", "FGDMaskUnpadded", "FixAll"),
    ("FGD-style mask unpadded vs no KD", "FGDMaskUnpadded", "NoKD"),
    ("Confidence-selective vs stock gate (same row budget)", "ConfSel", "StockGate"),
    ("Confidence-selective vs all rows", "ConfSel", "FixAll"),
    ("Soft-IoU weighting vs stock gate", "SoftIoU", "StockGate"),
    ("Soft-IoU weighting vs all rows", "SoftIoU", "FixAll"),
    ("Uniform 70% vs all rows", "U70", "FixAll"),
    ("Uniform 50% vs all rows", "U50", "FixAll"),
    ("Uniform 25% vs all rows", "U25", "FixAll"),
    ("Uniform 10% vs all rows", "U10", "FixAll"),
    ("Uniform 70% vs stock gate (68%)", "U70", "StockGate"),
    ("Tall-starved 50% vs uniform 50%", "TallStarved50", "U50"),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = []
    for d in sorted(os.listdir(os.path.join(K.E3, "eval"))):
        mp = os.path.join(K.E3, "eval", d, "metrics_e3.json")
        ip = os.path.join(K.E3, "runs", d, "e3_run_info.json")
        if not (os.path.exists(mp) and os.path.exists(ip)):
            continue
        m, info = json.load(open(mp)), json.load(open(ip))
        if info["seed"] not in K.SEEDS:
            continue  # pilot seed, never pooled with the confirmatory seeds
        adm = info.get("admission_by_epoch") or {}
        last = adm.get(str(max(int(e) for e in adm))) if adm else None
        r = {"run": d, "arm": info["arm"], "seed": info["seed"], "epochs": info["epochs"], "batch": info["batch"],
             "wall_seconds": round(info["wall_seconds"], 1), "n_pred": m["n_pred"],
             "available_rows": info.get("available_rows", 0), "admitted_rows_per_epoch": last["has_box"] if last else 0,
             "admitted_cls_rows_per_epoch": last["has_cls"] if last else 0,
             "weight_sum_per_epoch": round(last["weight_sum"], 2) if last else 0,
             "kd_matches_box_total": info["ccad_summary"]["kd_matches_box"], "kd_matches_cls_total": info["ccad_summary"]["kd_matches_cls"],
             "fgd_hit_rate": (info["fgd_stats"]["hit"] / max(1, info["fgd_stats"]["selected"])) if info.get("fgd_stats") else ""}
        for s in SLICES:
            for k in ("mAP50-95", "mAP50", "mAP75", "AR100"):
                r[f"{s}_{k}"] = m["slices"][s].get(k)
        for c in ("knife", "baseball_bat", "scissors"):
            r[f"AP50-95_{c}"] = m["slices"]["overall"].get(f"AP50-95_{c}")
            r[f"tall_AP50-95_{c}"] = m["slices"]["tall"].get(f"AP50-95_{c}")
        runs.append(r)
    if not runs:
        sys.exit("no finished runs")
    with open(os.path.join(OUT, "e3_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]))
        w.writeheader(); w.writerows(runs)
    by = defaultdict(dict)
    for r in runs:
        by[r["arm"]][r["seed"]] = r
    metrics = [f"{s}_mAP50-95" for s in SLICES] + ["overall_mAP50", "overall_mAP75", "overall_AR100", "AP50-95_knife", "AP50-95_baseball_bat", "AP50-95_scissors"]
    arm_rows = []
    for arm, d in by.items():
        row = {"arm": arm, "n_seeds": len(d), "seeds": " ".join(str(s) for s in sorted(d)),
               "admitted_rows_per_epoch": round(float(np.mean([x["admitted_rows_per_epoch"] for x in d.values()])), 1),
               "admitted_fraction": round(float(np.mean([x["admitted_rows_per_epoch"] for x in d.values()])) / 10476, 4)}
        for mname in metrics:
            v = np.array([d[s][mname] for s in sorted(d)], dtype=float)
            row[f"{mname}_mean"] = round(float(v.mean()), 5)
            row[f"{mname}_sd"] = round(float(v.std(ddof=1)), 5) if len(v) > 1 else ""
        row["overall_mAP50-95_per_seed"] = " ".join(f"{d[s]['overall_mAP50-95']:.4f}" for s in sorted(d))
        arm_rows.append(row)
    arm_rows.sort(key=lambda r: -r["overall_mAP50-95_mean"])
    with open(os.path.join(OUT, "e3_arm_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_rows[0]))
        w.writeheader(); w.writerows(arm_rows)
    con_rows = []
    for label, a, b in CONTRASTS:
        if a not in by or b not in by:
            continue
        seeds = sorted(set(by[a]) & set(by[b]))
        if not seeds:
            continue
        for s in SLICES:
            mname = f"{s}_mAP50-95"
            d = np.array([by[a][x][mname] - by[b][x][mname] for x in seeds], dtype=float)
            row = {"contrast": label, "A": a, "B": b, "slice": s, "n_pairs": len(d), "mean_diff": round(float(d.mean()), 5),
                   "per_seed_diff": " ".join(f"{x:+.4f}" for x in d), "n_positive": int((d > 0).sum())}
            if len(d) > 1:
                sd = float(d.std(ddof=1)); se = sd / np.sqrt(len(d)); tcrit = float(stats.t.ppf(0.975, len(d) - 1))
                row.update({"sd_diff": round(sd, 5), "ci95_lo": round(float(d.mean()) - tcrit * se, 5), "ci95_hi": round(float(d.mean()) + tcrit * se, 5),
                            "t": round(float(d.mean()) / se, 3) if se > 0 else "", "p_two_sided": round(float(stats.ttest_1samp(d, 0).pvalue), 4) if se > 0 else ""})
            con_rows.append(row)
    if con_rows:
        keys = ["contrast", "A", "B", "slice", "n_pairs", "mean_diff", "per_seed_diff", "n_positive", "sd_diff", "ci95_lo", "ci95_hi", "t", "p_two_sided"]
        with open(os.path.join(OUT, "e3_contrasts.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(con_rows)
    # dose-response over the uniform-retention arms
    dose = {}
    pts = [(FRACTION[a], r) for a in FRACTION if a in by for r in by[a].values()]
    if len({p[0] for p in pts}) >= 3:
        for s in SLICES:
            x = np.array([p[0] for p in pts]); y = np.array([p[1][f"{s}_mAP50-95"] for p in pts], dtype=float)
            lr = stats.linregress(x, y); sp = stats.spearmanr(x, y)
            dose[s] = {"n_runs": len(x), "slope_mAP_per_unit_fraction": float(lr.slope), "slope_se": float(lr.stderr), "intercept": float(lr.intercept),
                       "r": float(lr.rvalue), "p_slope": float(lr.pvalue), "spearman_rho": float(sp.correlation), "spearman_p": float(sp.pvalue),
                       "means_by_fraction": {str(fr): float(np.mean([p[1][f"{s}_mAP50-95"] for p in pts if p[0] == fr])) for fr in sorted({p[0] for p in pts})}}
    json.dump({"n_runs": len(runs), "arms": arm_rows, "contrasts": con_rows, "dose_response": dose}, open(os.path.join(OUT, "e3_summary.json"), "w"), indent=1)
    print(f"runs={len(runs)} arms={len(arm_rows)} contrasts={len(con_rows)}")
    for r in arm_rows:
        print(f"{r['arm']:16s} n={r['n_seeds']} adm={r['admitted_fraction']:.3f} mAP={r['overall_mAP50-95_mean']:.4f} sd={r['overall_mAP50-95_sd']} [{r['overall_mAP50-95_per_seed']}] tall={r['tall_mAP50-95_mean']:.4f} differs={r['stockgeom_differs_mAP50-95_mean']:.4f}")


if __name__ == "__main__":
    main()
