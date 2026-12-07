#!/usr/bin/env python3
"""Figures for E1/E2 (static PNG, matplotlib). Palette validated (dataviz validator, light): blue/orange/aqua/yellow.
Every figure has a legend + markers (identity never colour-only); all plotted numbers are tabulated in the report."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

K = "/deepet/police_ai_video/experiments/kais_rev_20261207"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]; MK = ["o", "s", "^", "D"]
TXT = "#191919"; GRID = "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TXT, "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})
os.makedirs(f"{K}/figures", exist_ok=True)

# 1 E1a tau sweep
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for i, ds in enumerate(["weapon", "public"]):
    d = pd.read_csv(f"{K}/e1_baselines/e1a_baselines_{ds}.csv")
    s = d[d.method.str.startswith("3 Relaxed")].copy()
    s["tau"] = s.method.str.extract(r"tau=([0-9.]+)").astype(float)
    s = s.sort_values("tau")
    ax.plot(s.tau, s.admitted_share_pct, marker=MK[i], color=C[i], ms=5,
            label={"weapon": "Private weapon (9,334 E1 rows)", "public": "Public COCO (10,476 E1 rows)"}[ds])
ax.set_xscale("function", functions=(lambda x: -np.log10(1.0005 - x), lambda y: 1.0005 - 10 ** (-y)))
ax.set_xticks([0.5, 0.9, 0.98, 0.99, 0.995, 0.999]); ax.set_xticklabels(["0.5", "0.9", "0.98", "0.99", ".995", ".999"])
ax.axvline(0.999, color="#999999", lw=1, ls="--"); ax.text(0.9985, 52, "stock τ ", ha="right", color="#666666", fontsize=8)
ax.set_xlabel("IoU admission threshold τ (stock label-major loop, IntPad)"); ax.set_ylabel("Admitted E1 rows (%)")
ax.set_ylim(50, 101); ax.legend(frameon=False, loc="lower left"); ax.set_title("E1a: admission vs. IoU threshold", color=TXT, loc="left")
fig.tight_layout(); fig.savefig(f"{K}/figures/fig_e1a_tau_sweep.png", dpi=200); plt.close(fig)

# 2 E1a strata (stock runtime gate)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
for ax, ds in zip(axes, ["weapon", "public"]):
    r = json.load(open(f"{K}/e1_baselines/e1a_results_{ds}.json"))["runtime_breakdown"]
    labs, st, lg = [], [], []
    for fam, key in (("shape", "shape"), ("resize_ceil_ne_round", "ceil≠round"), ("anisotropic_scale_flag", "aniso"), ("runtime_pad_parity", "pad")):
        for g in r[fam]:
            v = g[fam]; labs.append(f"{key}={v}" if key != "shape" else str(v)); st.append(100 * g["rate"]); lg.append(100 * g["rate_legacy_floatpad"])
    x = np.arange(len(labs)); w = 0.38
    ax.bar(x - w / 2 - 0.01, st, w, color=C[0], label="Stock (round+IntPad)")
    ax.bar(x + w / 2 + 0.01, lg, w, color=C[1], label="Legacy (round+FloatPad)")
    ax.set_xticks(x); ax.set_xticklabels(labs, rotation=50, ha="right", fontsize=7.5)
    ax.set_title({"weapon": "Private weapon", "public": "Public COCO"}[ds], loc="left", color=TXT)
axes[0].set_ylabel("Runtime admission rate (%)")
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, ncol=2, loc="upper center")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f"{K}/figures/fig_e1a_strata.png", dpi=200); plt.close(fig)

# 3 E2a FGD mask IoU
f = pd.read_csv(f"{K}/e2_probes_stratified/e2a_fgd_val.csv")
sc = list(dict.fromkeys(f.scenario))
fig, ax = plt.subplots(figsize=(7.0, 3.3))
x = np.arange(len(sc)); w = 0.26
for i, st in enumerate([8, 16, 32]):
    v = [f[(f.scenario == s) & (f.stride == st)].fg_mask_iou_all_mean.values[0] for s in sc]
    ax.bar(x + (i - 1) * (w + 0.01), v, w, color=C[i], label=f"stride {st}")
short = [s.split(")")[0] + ") " + s.split(") ")[1].replace("single-image ", "").replace("mmdet GroupSampler ", "GroupSampler ").replace(" top-left Pad", " TL-pad").replace(" centred letterbox", " letterbox").replace("Pad(size_divisor=32), Resize(1333,800)", "Pad/32") for s in sc]
ax.set_xticks(x); ax.set_xticklabels(short, rotation=30, ha="right", fontsize=7.5)
ax.set_ylabel("Mean FG-mask IoU, stock vs corrected"); ax.set_ylim(0, 1); ax.legend(frameon=False, ncol=3, loc="upper right")
ax.set_title("E2a: FGD foreground-mask agreement (COCO val, 745 images / 1,206 boxes)", loc="left", color=TXT)
fig.tight_layout(); fig.savefig(f"{K}/figures/fig_e2a_fgd_mask_iou.png", dpi=200); plt.close(fig)

# 4 E2a YOLOX/Ultralytics rejection vs canvas
y = pd.read_csv(f"{K}/e2_probes_stratified/e2a_yolox_ultralytics.csv"); y = y[y.set == "val"]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for i, (cb, lab) in enumerate([("YOLOX", "YOLOX preproc vs TrainTransform"), ("Ultralytics", "Ultralytics ceil vs external round map")]):
    s = y[y.codebase.str.startswith(cb)]
    ax.plot(s.canvas, s["reject_pct_tau0.999"], marker=MK[i], color=C[i], ms=5, label=lab)
ax.set_xticks([640, 800, 960, 1024, 1280]); ax.set_xlabel("Square canvas size (px)"); ax.set_ylabel("Boxes with IoU < 0.999 (%)")
ax.legend(frameon=False, fontsize=8); ax.set_title("E2a: hypothetical gate rejection (1,206 COCO val boxes)", loc="left", color=TXT)
fig.tight_layout(); fig.savefig(f"{K}/figures/fig_e2a_reject_vs_canvas.png", dpi=200); plt.close(fig)

# 5 E2b forest (weapon, mAP50-95)
p = f"{K}/e2_probes_stratified/e2b_weapon_contrasts.csv"
if os.path.exists(p):
    d = pd.read_csv(p); d = d[d.metric == "mAP50-95"]
    cons = ["std80 - nokd80", "fixall - std80", "fixall - nokd80", "oldmask - std80"]
    strata = ["all", "shape=tall", "shape=square", "shape=wide", "ceil!=round@960", "ceil==round@960", "anisotropic@960", "isotropic@960"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for i, c in enumerate(cons):
        s = d[d.contrast == c].set_index("stratum").loc[strata]
        yy = np.arange(len(strata)) + (i - 1.5) * 0.18
        ax.errorbar(s.mean_diff, yy, xerr=[s.mean_diff - s.boot_ci95_lo, s.boot_ci95_hi - s.mean_diff], fmt=MK[i], color=C[i], ms=4, lw=1.4, capsize=0, label=c)
    ax.axvline(0, color="#666666", lw=1); ax.axvspan(-0.01, 0.01, color="#efefef", zorder=0)
    ax.set_yticks(np.arange(len(strata))); ax.set_yticklabels(strata); ax.invert_yaxis()
    ax.set_xlabel("Δ mAP50-95 (mean over 3 seeds; image-cluster bootstrap 95% CI, B=5,000)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right"); ax.set_title("E2b: same-card contrasts by stratum (grey = ±0.01 TOST margin)", loc="left", color=TXT, fontsize=9)
    fig.tight_layout(); fig.savefig(f"{K}/figures/fig_e2b_weapon_forest.png", dpi=200); plt.close(fig)
print("figures:", sorted(os.listdir(f"{K}/figures")))
