#!/usr/bin/env python3
"""Build Fig1.pdf .. Fig4.pdf (vector, Type-42 fonts) for the manuscript
"When Geometry Checks Become Silent Supervision Filters".

Every plotted number is read from the saved experiment outputs
(experiments/{e1_baselines,e2_probes_stratified,e3_public_coco}); nothing is typed in.

Usage:
    python3 build_publication_figures.py [--experiments DIR] [--out DIR] [--previews DIR]

Layout detection: the experiments directory is searched at ../../experiments (working tree)
and ../experiments (Supplementary File 2 package). Weapon strata are read from the row-level / JSON outputs
when these exist; in the public package they are absent (restricted data), so the aggregate
tables in experiments/derived_aggregates/ are used instead. The aggregate tables are
(re)written whenever the full sources are present.
"""
import argparse
import json
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- style
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
          blue="#0072B2", verm="#D55E00", purple="#CC79A7", grey="#7F7F7F", lgrey="#D9D9D9")
MM = 1 / 25.4
W_FULL = 174 * MM  # 6.85 in

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.2, "lines.markersize": 4, "legend.frameon": False,
    "hatch.linewidth": 0.5, "mathtext.fontset": "dejavusans", "savefig.dpi": 300,
})
SMALL = 7


def panel_label(ax, s, dx=0.0, dy=1.035):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")


def n_fmt(n):
    return f"{int(n):,}"


# ---------------------------------------------------------------- data access
def find_experiments(cli):
    cands = [cli] if cli else [os.path.join(HERE, "..", "..", "experiments"), os.path.join(HERE, "..", "experiments")]
    for c in cands:
        if c and os.path.isdir(os.path.join(c, "e1_baselines")):
            return os.path.abspath(c)
    sys.exit("experiments directory not found; pass --experiments")


class Data:
    def __init__(self, exp):
        self.exp = exp
        self.e1 = os.path.join(exp, "e1_baselines")
        self.e2 = os.path.join(exp, "e2_probes_stratified")
        self.e3 = os.path.join(exp, "e3_public_coco")
        self.der = os.path.join(exp, "derived_aggregates")
        os.makedirs(self.der, exist_ok=True)
        self.build_derived()

    # ---- aggregate tables (the only weapon strata shipped in the public package)
    ZERO_RES = {"public": ["640x427", "427x640"], "weapon": ["837x600"]}

    def _strata_for(self, ds):
        jp = os.path.join(self.e1, f"e1a_results_{ds}.json")
        rp = os.path.join(self.e1, f"e1a_rows_{ds}.csv")
        if not (os.path.exists(jp) and os.path.exists(rp)):
            return None, None
        j = json.load(open(jp))
        res = {r["method"]: r for r in j["results"]}
        stock = next(v for k, v in res.items() if k.startswith("1 Stock Gate"))
        legacy = next(v for k, v in res.items() if k.startswith("2 Legacy Gate"))
        rows = [dict(dataset=ds, stratum="overall", n=j["n_e1_rows"], admitted_stock=stock["admitted"],
                     rate_stock_pct=stock["admitted_share_pct"], rate_legacy_pct=legacy["admitted_share_pct"])]
        for factor, items in j["runtime_breakdown"].items():
            for it in items:
                rows.append(dict(dataset=ds, stratum=f"{factor}={it[factor]}", n=it["n"], admitted_stock=it["admitted"],
                                 rate_stock_pct=100 * it["rate"], rate_legacy_pct=100 * it["rate_legacy_floatpad"]))
        r = pd.read_csv(rp)
        res_key = r.w0.astype(str) + "x" + r.h0.astype(str)
        m = res_key.isin(self.ZERO_RES[ds])
        rows.append(dict(dataset=ds, stratum="resolution=" + "/".join(self.ZERO_RES[ds]), n=int(m.sum()),
                         admitted_stock=int(r.admitted_runtime[m].sum()),
                         rate_stock_pct=100 * r.admitted_runtime[m].mean(),
                         rate_legacy_pct=100 * r.admitted_legacy_floatpad[m].mean()))
        rc = j["root_cause"]
        root = dict(dataset=ds, rejected=rc["rejected"], pad_only=rc["pad_only_cause"], scale_only=rc["scale_only_cause"],
                    both_required=rc["both_required"], either_fix_suffices=rc["either_fix_suffices"])
        return rows, root

    def build_derived(self):
        sp, rp = os.path.join(self.der, "e1a_strata.csv"), os.path.join(self.der, "e1a_root_cause.csv")
        old_s = pd.read_csv(sp) if os.path.exists(sp) else pd.DataFrame()
        old_r = pd.read_csv(rp) if os.path.exists(rp) else pd.DataFrame()
        S, R, regenerated = [], [], 0
        for ds in ("public", "weapon"):
            rows, root = self._strata_for(ds)
            if rows is None:  # restricted sources absent: keep shipped aggregates
                if old_s.empty or ds not in set(old_s.dataset):
                    sys.exit(f"no sources and no shipped aggregates for dataset '{ds}'")
                S.append(old_s[old_s.dataset == ds]); R.append(old_r[old_r.dataset == ds])
            else:
                S.append(pd.DataFrame(rows)); R.append(pd.DataFrame([root])); regenerated += 1
        self.strata = pd.concat(S, ignore_index=True)
        self.root = pd.concat(R, ignore_index=True)
        if regenerated == 2:  # full sources present: refresh the aggregate tables (package copies stay read-only)
            self.strata.to_csv(sp, index=False); self.root.to_csv(rp, index=False)
        # E2b weapon strata sizes (images / GT boxes)
        cp, mp = os.path.join(self.der, "e2b_weapon_strata_counts.csv"), os.path.join(self.e2, "e2b_weapon_meta.json")
        if os.path.exists(mp):
            m = json.load(open(mp))
            c = pd.DataFrame([dict(stratum=k, images=v["images"], gt_boxes=v["gt_boxes"]) for k, v in m["strata_counts"].items()])
            c["bootstrap_B"], c["tost_delta"] = m["B"], m["delta"]
            c.to_csv(cp, index=False)
        self.e2b_counts = pd.read_csv(cp)

    def stratum(self, ds, key):
        s = self.strata[(self.strata.dataset == ds) & (self.strata.stratum.str.startswith(key))]
        assert len(s) == 1, (ds, key, len(s))
        return s.iloc[0]

    def baselines(self, ds):
        return pd.read_csv(os.path.join(self.e1, f"e1a_baselines_{ds}.csv"))

    def e1b(self, ds):
        return pd.read_csv(os.path.join(self.e1, f"e1b_methods_{ds}.csv"))


DS_NAME = {"public": "Public COCO", "weapon": "Industrial Weapon"}
DS_COL = {"public": OI["blue"], "weapon": OI["verm"]}


# ---------------------------------------------------------------- Fig 1
def fig1(D, out):
    fig = plt.figure(figsize=(W_FULL, 122 * MM))
    gsa = fig.add_gridspec(1, 2, left=0.165, right=0.995, top=0.895, bottom=0.515, wspace=0.07)
    gsb = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.315, bottom=0.125, wspace=0.27)
    rows = [("overall", "Overall"), ("shape=square", "Square images"), ("shape=wide", "Wide images"),
            ("shape=tall", "Tall images"), ("resolution=", "0%-admission\nresolution family"),
            ("anisotropic_scale_flag=1", "Anisotropic scale = 1"), ("resize_ceil_ne_round=1", "ceil ≠ round")]
    y = np.arange(len(rows))[::-1]
    h = 0.37
    axes_a = []
    for i, ds in enumerate(("public", "weapon")):
        ax = fig.add_subplot(gsa[0, i]); axes_a.append(ax)
        n_all = int(D.stratum(ds, "overall").n)
        for (key, lab), yy in zip(rows, y):
            s = D.stratum(ds, key)
            ax.barh(yy + h / 2, s.rate_stock_pct, h, color=OI["blue"], lw=0)
            ax.barh(yy - h / 2, s.rate_legacy_pct, h, color=OI["orange"], lw=0)
            for v, off in ((s.rate_stock_pct, h / 2), (s.rate_legacy_pct, -h / 2)):
                ax.text(v + 1.2, yy + off, f"{v:.1f}", va="center", ha="left", fontsize=SMALL)
            txt = f"n = {n_fmt(s.n)}"
            if key == "resolution=":
                txt = s.stratum.split("=")[1].replace("x", "×").replace("/", " / ") + "\n" + txt
            ax.text(149, yy, txt, va="center", ha="right", fontsize=SMALL, color="#333333", linespacing=1.1)
        ax.set_xlim(0, 150); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.axvline(100, color=OI["lgrey"], lw=0.6, zorder=0)
        ax.set_yticks(y); ax.set_yticklabels([r[1] for r in rows] if i == 0 else [], linespacing=1.05)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Admitted teacher rows (%)", x=1 / 3)
        ax.set_title(f"{DS_NAME[ds]} ({n_fmt(n_all)} rows)", pad=4, x=1 / 3)
        ax.spines["bottom"].set_bounds(0, 100)
    fig.text(0.008, 0.985, "a", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.legend(handles=[Patch(color=OI["blue"], label="Stock gate (IntPad, IoU > 0.999)"),
                        Patch(color=OI["orange"], label="Legacy FloatPad gate (IoU > 0.999)")],
               loc="upper center", bbox_to_anchor=(0.56, 1.0), ncol=2, handlelength=1.2, columnspacing=2.0, borderaxespad=0.2)

    # ---- panel b: threshold sweep
    def tx(t):  # stretch the region near tau = 1
        return -np.log10(1 - np.asarray(t, float))

    ax1 = fig.add_subplot(gsb[0, 0]); ax2 = fig.add_subplot(gsb[0, 1])
    taus = None
    for ds in ("public", "weapon"):
        b = D.baselines(ds)
        sw = b[b.method.str.startswith("3 Relaxed IoU")].copy()
        sw["tau"] = sw.method.str.extract(r"tau=([0-9.]+)")[0].astype(float)
        sw = sw.sort_values("tau"); taus = sw.tau.values
        mk = "o" if ds == "public" else "s"
        ax1.plot(tx(sw.tau), sw.admitted_share_pct, marker=mk, color=DS_COL[ds], clip_on=False)
        ax2.plot(tx(sw.tau), sw.delta_max_pp, marker=mk, color=DS_COL[ds], clip_on=False)
        leg = b[b.method.str.startswith("2 Legacy Gate")].iloc[0]
        ax1.plot(tx(0.999), leg.admitted_share_pct, marker=mk, mfc="white", mec=DS_COL[ds], ls="none", ms=4.5, zorder=5)
        ax2.plot(tx(0.999), leg.delta_max_pp, marker=mk, mfc="white", mec=DS_COL[ds], ls="none", ms=4.5, zorder=5)
        mt = b[b.method.str.match(r"^(4 Greedy|5 Hungarian)")]
        assert len(mt) == 2 and (mt.admitted_share_pct == 100).all() and (mt.oracle_precision_pct == 100).all()
    for ax in (ax1, ax2):
        ax.axvspan(tx(0.98), tx(0.9995) + 0.1, color=OI["yellow"], alpha=0.28, lw=0, zorder=0)
        ax.axvline(tx(0.999), color=OI["grey"], lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(tx(0.5) - 0.08, tx(0.9995) + 0.1)
        ax.set_xticks(tx(taus)); ax.set_xticklabels([f"{t:g}" for t in taus], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlabel("IoU admission threshold τ (spaced by −log$_{10}$(1 − τ))")
        ax.text(tx(0.999), 1.02, "stock gate", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=SMALL, color="#333333")
    ax1.axhline(100, color=OI["green"], lw=1.0, ls=(0, (4, 2)), zorder=1)
    ax1.set_ylim(50, 104); ax1.set_yticks([50, 60, 70, 80, 90, 100]); ax1.set_ylabel("Admitted share (%)")
    ax1.text(tx(0.5), 94, "Greedy / Hungarian\nmatching: 100%", color=OI["green"], fontsize=SMALL, va="top", ha="left", linespacing=1.1)
    ax1.text(tx(0.98) + 0.05, 51.5, "sub-pixel cliff\n(τ > 0.98)", fontsize=SMALL, va="bottom", ha="left", linespacing=1.1)
    ax2.set_ylim(-3, 82); ax2.set_yticks([0, 20, 40, 60, 80]); ax2.set_ylabel("Subgroup gap $\\Delta_{\\max}$ (pp)")
    hs = [Line2D([], [], color=DS_COL[d], marker=m, label=DS_NAME[d]) for d, m in (("public", "o"), ("weapon", "s"))]
    hs.append(Line2D([], [], color=OI["grey"], marker="o", mfc="white", ls="none", label="Legacy FloatPad gate at τ = 0.999"))
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.54, 0.355), ncol=3, handlelength=1.8, columnspacing=2.0,
               handletextpad=0.5, borderaxespad=0.2)
    fig.text(0.008, 0.405, "b", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.savefig(out)
    return fig


# ---------------------------------------------------------------- Fig 2
def fig2(D, out):
    order = [("1 TFDV", "bank", "TFDV-style global check"), ("2 Static", "adapter", "Static self-audit"),
             ("3 Slice Finder", "metadata-only", "Slice Finder (TKDE)"), ("4 SliceLine", "metadata-only", "SliceLine"),
             ("5 DivExplorer", "metadata-only", "DivExplorer"),
             ("3 Slice Finder", "+geom", "Slice Finder (TKDE)"), ("4 SliceLine", "+geom", "SliceLine"),
             ("5 DivExplorer", "+geom", "DivExplorer"),
             ("6 Admission Accounting", None, "Counterfactual admission\naccounting (ours)")]
    n = len(order); y = np.arange(n)[::-1].astype(float)
    y[:2] += 1.2; y[2:5] += 0.8; y[5:8] += 0.4  # visual group gaps
    fig = plt.figure(figsize=(W_FULL, 132 * MM))
    gs = fig.add_gridspec(1, 2, left=0.305, right=0.99, top=0.88, bottom=0.305, wspace=0.07)
    gsc = fig.add_gridspec(1, 1, left=0.305, right=0.972, top=0.155, bottom=0.07)
    cols = {"precision": OI["sky"], "recall": OI["orange"], "f1": OI["blue"]}
    h = 0.26
    axs = []
    sel = lambda m, pref, fs: m[m.method.str.startswith(pref) & ((m.featureset == fs) if fs else True)]
    for i, ds in enumerate(("weapon", "public")):
        ax = fig.add_subplot(gs[0, i]); axs.append(ax)
        m = D.e1b(ds)
        root = D.root[D.root.dataset == ds].iloc[0]
        for (pref, fs, lab), yy in zip(order, y):
            r = sel(m, pref, fs)
            assert len(r) == 1, (ds, pref, fs)
            r = r.iloc[0]
            if r.alert == "No":
                assert r.flagged == 0 and r.recall == 0
                ax.text(0.02, yy, "no alert (0 rows flagged)", va="center", ha="left", fontsize=7.5, color=OI["verm"], style="italic")
                continue
            for k, (met, c) in enumerate(cols.items()):
                ax.barh(yy + (1 - k) * h, r[met], h, color=c, lw=0)
            ax.text(1.03, yy, f"F1 = {r.f1:.3f}", va="center", ha="left", fontsize=SMALL)
        ax.set_xlim(0, 1.3); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.spines["bottom"].set_bounds(0, 1); ax.axvline(1, color=OI["lgrey"], lw=0.6, zorder=0)
        ax.set_ylim(-0.65, y.max() + 0.65); ax.tick_params(axis="y", length=0)
        ax.set_yticks(y); ax.set_yticklabels([o[2] for o in order] if i == 0 else [], linespacing=1.05)
        ax.set_xlabel("Score for locating gate-rejected rows", x=0.385)
        ax.set_title(f"{DS_NAME[ds]}\n{n_fmt(root.rejected)} of {n_fmt(D.stratum(ds, 'overall').n)} rows rejected", pad=5, x=0.385, linespacing=1.15)
    a0 = axs[0]
    tr = a0.get_yaxis_transform()
    for (lo, hi, txt) in ((0, 1, "Global\nchecks"), (2, 4, "Metadata-only\nfeatures"), (5, 7, "+ geometric\ndiagnostics")):
        yc = (y[lo] + y[hi]) / 2
        a0.plot([-0.565, -0.565], [y[hi] - 0.42, y[lo] + 0.42], transform=tr, color=OI["grey"], lw=0.8, clip_on=False)
        a0.text(-0.59, yc, txt, transform=tr, rotation=90, va="center", ha="right", fontsize=7.5, color="#333333",
                linespacing=1.05, multialignment="center")
    fig.text(0.008, 0.985, "a", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.text(0.648, 0.985, "b", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.legend(handles=[Patch(color=cols["precision"], label="Precision"), Patch(color=cols["recall"], label="Recall"),
                        Patch(color=cols["f1"], label="F1")], loc="upper center", bbox_to_anchor=(0.31, 1.0), ncol=3,
               handlelength=1.2, borderaxespad=0.2, columnspacing=1.5)

    # ---- panel c: verified root-cause attribution (ours); all other methods verify none
    ax = fig.add_subplot(gsc[0, 0])
    rc_cols = [("pad_only", OI["yellow"], "pad-only"), ("scale_only", OI["green"], "scale-only"), ("both_required", OI["purple"], "both required")]
    for ds in ("weapon", "public"):
        m = D.e1b(ds)
        ours = m.method.str.startswith("6 Admission Accounting")
        assert (m[ours].root_cause_verified_frac == 1).all() and (m[~ours].root_cause_verified_frac == 0).all()
    for yy, ds in ((1, "weapon"), (0, "public")):
        root = D.root[D.root.dataset == ds].iloc[0]
        assert root.pad_only + root.scale_only + root.both_required == root.rejected and root.either_fix_suffices == 0
        left = 0
        for k, c, _ in rc_cols:
            v = 100 * root[k] / root.rejected
            ax.barh(yy, v, 0.62, left=left, color=c, lw=0)
            if v > 12:
                ax.text(left + v / 2, yy, f"{n_fmt(root[k])} ({v:.1f}%)", va="center", ha="center", fontsize=SMALL,
                        color="white")
            else:
                ax.text(-1.2, yy, f"{n_fmt(root[k])} ({v:.1f}%)", va="center", ha="right", fontsize=SMALL)
            left += v
    ax.set_xlim(-13.5, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.spines["bottom"].set_bounds(0, 100)
    ax.set_ylim(-0.5, 1.5); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    trc = ax.get_yaxis_transform()
    ax.text(-0.012, 1, "Industrial Weapon", transform=trc, va="center", ha="right")
    ax.text(-0.012, 0, "Public COCO", transform=trc, va="center", ha="right")
    ax.set_xlabel("Gate-rejected rows by counterfactually verified root cause (%)", x=0.56)
    ax.legend(handles=[Patch(color=c, label=l) for _, c, l in rc_cols], loc="lower right", bbox_to_anchor=(1.0, 1.02),
              ncol=3, handlelength=1.1, columnspacing=1.5, borderaxespad=0)
    fig.text(0.008, 0.232, "c", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.text(0.04, 0.232, "Root-cause attribution, counterfactual admission accounting\n(all eight other configurations: 0% of rejected rows verified)",
             va="top", ha="left", fontsize=8, linespacing=1.15)
    fig.savefig(out)
    return fig


# ---------------------------------------------------------------- Fig 3
def fig3(D, out):
    f = pd.read_csv(os.path.join(D.e2, "e2a_fgd_train_val.csv"))
    yx = pd.read_csv(os.path.join(D.e2, "e2a_yolox_ultralytics.csv"))
    n_img, n_wb = int(f.images.iloc[0]), int(f.images_with_boxes.iloc[0])
    scen = [("(i) single-image", "(i) Single\nimage,\n/32 pad"), ("(ii) mmdet GroupSampler batch_size=8", "(ii) Group-\nSampler,\nB = 8"),
            ("(ii) mmdet GroupSampler batch_size=16", "(ii) Group-\nSampler,\nB = 16"), ("(iii-a) square 960x960", "(iii) Square\n960, top-\nleft pad")]
    strides = [8, 16, 32]
    scol = {8: OI["sky"], 16: OI["blue"], 32: "#003A5D"}
    fig = plt.figure(figsize=(W_FULL, 128 * MM))
    gsa = fig.add_gridspec(1, 2, left=0.097, right=0.99, top=0.9, bottom=0.6, wspace=0.2)
    gsb = fig.add_gridspec(1, 1, left=0.097, right=0.62, top=0.405, bottom=0.085)
    a1, a2 = fig.add_subplot(gsa[0, 0]), fig.add_subplot(gsa[0, 1])
    b = fig.add_subplot(gsb[0, 0])
    bw = 0.27
    for gi, (key, lab) in enumerate(scen):
        for si, st in enumerate(strides):
            r = f[f.scenario.str.startswith(key) & (f.stride == st)]
            assert len(r) == 1
            r = r.iloc[0]
            x = gi + (si - 1) * bw
            a1.bar(x, r.fg_mask_iou_all_mean, bw * 0.92, color=scol[st], lw=0)
            a1.text(x, r.fg_mask_iou_all_mean + 0.015, f"{r.fg_mask_iou_all_mean:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=SMALL)
            sp, pad = 100 * r.spill_mass_frac_all_mean, 100 * r.spill_to_padding_frac_all_mean
            assert pad <= sp + 1e-9
            a2.bar(x, sp - pad, bw * 0.92, color=scol[st], lw=0)
            a2.bar(x, pad, bw * 0.92, bottom=sp - pad, color=scol[st], lw=0, hatch="//////", edgecolor="white")
            a2.text(x, sp + 1.2, f"{sp:.0f}", ha="center", va="bottom", fontsize=SMALL)
    for ax in (a1, a2):
        ax.set_xticks(range(len(scen))); ax.set_xticklabels([s[1] for s in scen], linespacing=1.1)
        ax.tick_params(axis="x", length=0); ax.set_xlim(-0.5, len(scen) - 0.5)
    a1.set_ylim(0, 1.06); a1.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); a1.spines["left"].set_bounds(0, 1)
    a1.set_ylabel("FGD foreground-mask IoU,\nstock vs padding-corrected", linespacing=1.1)
    a2.set_ylim(0, 85); a2.set_yticks([0, 20, 40, 60, 80]); a2.spines["left"].set_bounds(0, 80)
    a2.set_ylabel("Foreground-mask mass spilled (%)")
    h = [Patch(color=scol[s], label=f"stride {s}") for s in strides]
    h += [Patch(facecolor=OI["grey"], lw=0, label="spilled onto background"),
          Patch(facecolor=OI["grey"], hatch="//////", edgecolor="white", lw=0, label="spilled onto padding")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=5, handlelength=1.2, columnspacing=1.5,
               handletextpad=0.5, borderaxespad=0.2)
    fig.text(0.008, 0.985, "a", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.text(0.99, 0.468, f"{n_fmt(n_img)} COCO train+val images ({n_fmt(n_wb)} with target boxes); means over images with boxes",
             fontsize=SMALL, ha="right", va="bottom", color="#333333")

    # ---- panel b: rejection vs canvas
    cb = {"Ultralytics": ("Ultralytics (ceil vs round)", OI["verm"], "o"), "YOLOX": ("YOLOX (int resize vs float box)", OI["green"], "s")}
    canv = sorted(yx.canvas.unique()); xp = {c: i for i, c in enumerate(canv)}
    for key, (lab, c, mk) in cb.items():
        for st, kw in (("train+val", dict(ls="-", mfc=c)), ("val", dict(ls=(0, (2, 2)), mfc="white", lw=0.9))):
            d = yx[yx.codebase.str.startswith(key) & (yx.set == st)].sort_values("canvas")
            assert len(d) == len(canv)
            b.plot([xp[v] for v in d.canvas], d["reject_pct_tau0.999"], marker=mk, color=c, mec=c, **kw)
    lo = yx[yx.canvas.isin([640, 1280])]["reject_pct_tau0.999"]
    hi = yx[yx.canvas.isin([800, 960, 1024])]["reject_pct_tau0.999"]
    nb = {s: int(yx[yx.set == s].boxes.iloc[0]) for s in ("train+val", "val")}
    b.axhspan(0, lo.max(), color=OI["lgrey"], alpha=0.6, lw=0, zorder=0)
    b.text(2, lo.max() + 1.2, f"640 and 1280: ≤ {lo.max():.1f}%", ha="center", va="bottom", fontsize=SMALL)
    b.text(2, 52.5, f"800, 960 and 1024: {hi.min():.1f}–{hi.max():.1f}%", ha="center", va="center", fontsize=SMALL)
    b.set_xticks(range(len(canv))); b.set_xticklabels([str(c) for c in canv]); b.set_xlim(-0.3, len(canv) - 0.7)
    b.set_ylim(0, 56); b.set_yticks([0, 10, 20, 30, 40, 50]); b.spines["left"].set_bounds(0, 50)
    b.set_xlabel("Square training canvas (px)"); b.set_ylabel("Target boxes rejected at τ = 0.999 (%)")
    hs = [Line2D([], [], color=c, marker=mk, label=lab) for lab, c, mk in cb.values()]
    hs += [Line2D([], [], color=OI["grey"], marker="o", label=f"train+val ({n_fmt(nb['train+val'])} boxes)"),
           Line2D([], [], color=OI["grey"], marker="o", mfc="white", ls=(0, (2, 2)), lw=0.9, label=f"val ({n_fmt(nb['val'])} boxes)")]
    b.legend(handles=hs, loc="center left", bbox_to_anchor=(1.05, 0.5), ncol=1, handlelength=2.2, handletextpad=0.6,
             borderaxespad=0, labelspacing=0.7)
    fig.text(0.008, 0.455, "b", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.savefig(out)
    return fig


# ---------------------------------------------------------------- Fig 4
def fig4(D, out):
    con = pd.read_csv(os.path.join(D.e2, "e2b_weapon_contrasts.csv"))
    con = con[con.metric == "mAP50-95"]
    ep = pd.read_csv(os.path.join(D.e2, "e2b_weapon_endpoints_stratified.csv"))
    n_weapon_runs = ep.run.nunique()
    delta = float(D.e2b_counts.tost_delta.iloc[0])
    cnt = D.e2b_counts.set_index("stratum")
    strata = [("all", "All"), ("shape=tall", "Tall"), ("shape=wide", "Wide"), ("ceil!=round@960", "ceil ≠ round"),
              ("anisotropic@960", "Anisotropic"), ("class=stick", "Stick (class AP)")]
    cons = [("fixall - std80", "Gate fix: fixall − std80", OI["blue"], "o", 0.18),
            ("std80 - nokd80", "KD effect: std80 − nokd80", OI["orange"], "s", -0.18)]

    runs = pd.read_csv(os.path.join(D.e3, "results", "e3_runs.csv"))
    arms = pd.read_csv(os.path.join(D.e3, "results", "e3_arm_summary.csv")).set_index("arm")
    e3c = pd.read_csv(os.path.join(D.e3, "results", "e3_contrasts.csv"))
    kd = pd.read_csv(os.path.join(D.e3, "results", "e3_kd_loss_stats.csv"))
    n_e3_runs = len(runs)

    fig = plt.figure(figsize=(W_FULL, 162 * MM))
    gsa = fig.add_gridspec(1, 1, left=0.215, right=0.62, top=0.945, bottom=0.69)
    gsb = fig.add_gridspec(2, 1, left=0.085, right=0.99, top=0.505, bottom=0.215, height_ratios=[1.75, 1.1], hspace=0.12)

    # ---- panel a: weapon forest
    ax = fig.add_subplot(gsa[0, 0])
    y = np.arange(len(strata))[::-1]
    ax.axvspan(-delta, delta, color=OI["lgrey"], alpha=0.7, lw=0, zorder=0)
    ax.axvline(0, color="black", lw=0.6, zorder=1)
    tr = ax.get_yaxis_transform()
    for (sk, lab), yy in zip(strata, y):
        for ck, cl, c, mk, off in cons:
            r = con[(con.contrast == ck) & (con.stratum == sk)]
            assert len(r) == 1
            r = r.iloc[0]
            ax.plot([r.boot_ci95_lo, r.boot_ci95_hi], [yy + off] * 2, color=c, lw=1.3, solid_capstyle="butt", zorder=3)
            ax.plot(r.mean_diff, yy + off, marker=mk, color=c, ms=4.6, mec="white", mew=0.5, zorder=4)
            seeds = [float(v) for v in str(r.per_seed).split(";")]
            ax.plot(seeds, [yy + off] * len(seeds), ls="none", marker="|", ms=4.5, mew=0.7, color=c, alpha=0.8, zorder=2)
            ax.text(1.03, yy + off, f"{r.mean_diff:+.4f}".replace("-", "−"), transform=tr, va="center", ha="left", fontsize=SMALL, color=c)
            ax.text(1.19, yy + off, f"[{r.boot_ci95_lo:+.4f}, {r.boot_ci95_hi:+.4f}]".replace("-", "−"), transform=tr, va="center",
                    ha="left", fontsize=SMALL, color=c)
            ax.text(1.555, yy + off, f"{r.tost_p:.3f}", transform=tr, va="center", ha="left", fontsize=SMALL, color=c)
    for xh, th in ((1.03, "Mean Δ"), (1.19, "95% bootstrap CI"), (1.555, "TOST p")):
        ax.text(xh, len(strata) - 0.45, th, transform=tr, va="bottom", ha="left", fontsize=SMALL)
    labs = [f"{lab} ({n_fmt(cnt.loc[sk, 'images'])} images)" if sk in cnt.index else lab for sk, lab in strata]
    ax.set_yticks(y); ax.set_yticklabels(labs); ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, len(strata) - 0.45); ax.set_xlim(-0.034, 0.072)
    ax.set_xticks([-0.02, 0, 0.02, 0.04, 0.06]); ax.set_xticklabels(["−0.02", "0", "0.02", "0.04", "0.06"])
    ax.set_xlabel("Δ mAP50-95 (mean of 3 seeds; 95% paired image-bootstrap CI)", x=0.62)
    hs = [Line2D([], [], color=c, marker=mk, mec="white", mew=0.5, label=cl) for _, cl, c, mk, _ in cons]
    hs += [Line2D([], [], color=OI["grey"], marker="|", ls="none", ms=5, label="per-seed differences"),
           Patch(color=OI["lgrey"], alpha=0.7, label=f"TOST equivalence band (±{delta:g})")]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.085, 0.632), ncol=4, handlelength=1.5, columnspacing=1.6,
               handletextpad=0.5, borderaxespad=0)
    ax.set_title(f"Industrial Weapon ({n_weapon_runs} runs)", pad=5)
    fig.text(0.008, 0.99, "a", fontsize=9.5, fontweight="bold", va="top", ha="left")

    # ---- panel b: public COCO arms + KD/task ratio
    t, bt = fig.add_subplot(gsb[0, 0]), fig.add_subplot(gsb[1, 0])
    pct = lambda a: f"{100 * arms.loc[a, 'admitted_fraction']:.0f}%"
    dose = sorted(["NoKD", "U10", "U25", "U50", "LegacyFloatPad", "StockGate", "U70", "FixAll"],
                  key=lambda a: arms.loc[a, "admitted_fraction"])
    comp = ["RespKD", "BoxKD", "ConfSel", "SoftIoU", "FGDMaskUnpadded", "FGDMaskPadFixed", "TallStarved50"]
    assert set(dose + comp) == set(arms.index)
    uniform = ["U10", "U25", "U50", "U70"]
    kind = {a: "uniform" for a in uniform}
    kind.update(NoKD="ref", FixAll="ref", StockGate="gate", LegacyFloatPad="gate")
    kcol = {"ref": OI["black"], "uniform": OI["blue"], "gate": OI["verm"], "comp": OI["purple"]}
    kmk = {"ref": "o", "uniform": "o", "gate": "D", "comp": "s"}
    xs = {a: i for i, a in enumerate(dose)}
    xs.update({a: len(dose) + 0.7 + i for i, a in enumerate(comp)})
    nokd = arms.loc["NoKD", "overall_mAP50-95_mean"]
    t.axhline(nokd, color=OI["grey"], lw=0.7, ls=(0, (3, 2)), zorder=1)
    for a, x in xs.items():
        k = kind.get(a, "comp")
        rr = runs[runs.arm == a]["overall_mAP50-95"].values
        assert len(rr) == arms.loc[a, "n_seeds"]
        t.plot([x + 0.2] * len(rr), rr, ls="none", marker="o", ms=2.8, color=OI["grey"], alpha=0.6, mew=0, zorder=2)
        m, sd = arms.loc[a, "overall_mAP50-95_mean"], arms.loc[a, "overall_mAP50-95_sd"]
        if len(rr) > 1:
            assert abs(m - rr.mean()) < 1e-4 and abs(sd - rr.std(ddof=1)) < 1e-4
            t.errorbar(x, m, yerr=sd, color=kcol[k], marker=kmk[k], ms=5, capsize=2.2, elinewidth=1, capthick=1,
                       mec="white", mew=0.5, zorder=4)
        else:
            t.plot(x, m, marker=kmk[k], ms=4.6, mfc="white", mec=kcol[k], mew=1, zorder=4)
        q = kd[kd.arm == a].mean_kd_to_human_loss_ratio.values
        assert len(q) == len(rr)
        bt.bar(x, q.mean(), 0.62, color=kcol[k], lw=0, alpha=0.9 if len(rr) > 1 else 0.45)
        bt.text(x, q.mean() + 0.012, f"{q.mean():.3f}", ha="center", va="bottom", fontsize=SMALL)
    line = ["NoKD"] + uniform + ["FixAll"]
    t.plot([xs[a] for a in line], [arms.loc[a, "overall_mAP50-95_mean"] for a in line], color=OI["blue"], lw=0.8, alpha=0.6, zorder=3)
    fx = e3c[(e3c.A == "FixAll") & (e3c.B == "NoKD") & (e3c.slice == "overall")].iloc[0]
    t.text(0.008, 0.985, f"FixAll − NoKD = {fx.mean_diff:+.4f} (95% CI [{fx.ci95_lo:+.3f}, {fx.ci95_hi:+.3f}], p = {fx.p_two_sided:.2f})"
           .replace("-0", "−0"), transform=t.transAxes, ha="left", va="top", fontsize=SMALL)
    t.set_ylim(0.2215, 0.2735); t.set_yticks([0.23, 0.24, 0.25, 0.26, 0.27])
    t.set_ylabel("mAP50-95 (mean ± SD)")
    box_cls = uniform + ["FixAll"]
    qr = kd[kd.arm.isin(box_cls)].groupby("arm").mean_kd_to_human_loss_ratio.mean()
    bt.axhspan(qr.min(), qr.max(), color=OI["yellow"], alpha=0.5, lw=0, zorder=0)
    bt.text(0.008, 0.97, f"Uniform thinning, {pct(uniform[0])} to {pct('FixAll')} of rows: ratio {qr.min():.2f}–{qr.max():.2f} (shaded)",
            transform=bt.transAxes, ha="left", va="top", fontsize=SMALL)
    bt.set_ylim(0, 0.5); bt.set_yticks([0, 0.1, 0.2, 0.3]); bt.spines["left"].set_bounds(0, 0.3)
    bt.set_ylabel("KD-to-task\nloss ratio", linespacing=1.1)
    for axx in (t, bt):
        axx.set_xlim(-0.6, xs[comp[-1]] + 0.6)
        axx.axvline(len(dose) - 0.15, color=OI["lgrey"], lw=0.7, zorder=0)
    t.set_xticks([]); t.spines["bottom"].set_visible(False)
    lab = {a: f"{a} ({pct(a)})" for a in dose}
    lab.update({a: a for a in comp}); lab["FGDMaskPadFixed"] = "FGDMaskPadFixed (1 seed)"
    bt.set_xticks([xs[a] for a in xs]); bt.set_xticklabels([lab[a] for a in xs], rotation=35, ha="right", rotation_mode="anchor")
    bt.tick_params(axis="x", length=2, pad=2)
    tt = t.get_xaxis_transform()
    t.text((len(dose) - 1) / 2, 1.015, "Share of teacher rows admitted per epoch", transform=tt, ha="center", va="bottom")
    t.text((xs[comp[0]] + xs[comp[-1]]) / 2, 1.015, "KD and attachment variants", transform=tt, ha="center", va="bottom")
    hs = [Line2D([], [], color=kcol["uniform"], marker="o", mec="white", mew=0.5, label="uniform random thinning"),
          Line2D([], [], color=kcol["gate"], marker="D", ls="none", mec="white", mew=0.5, label="geometry-gate selected"),
          Line2D([], [], color=kcol["ref"], marker="o", ls="none", mec="white", mew=0.5, label="NoKD / FixAll"),
          Line2D([], [], color=kcol["comp"], marker="s", ls="none", mec="white", mew=0.5, label="other arms"),
          Line2D([], [], color=OI["grey"], marker="o", ms=2.8, ls="none", alpha=0.6, label="single runs"),
          Line2D([], [], color=OI["grey"], lw=0.7, ls=(0, (3, 2)), label="NoKD mean")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.54, 0.0), ncol=6, handlelength=1.3, columnspacing=1.3,
               handletextpad=0.4, borderaxespad=0.3)
    fig.text(0.54, 0.548, f"Public COCO ({n_e3_runs} runs: {int((arms.n_seeds == 3).sum())} arms × 3 seeds + {int((arms.n_seeds == 1).sum())} identity check)", ha="center", va="bottom", fontsize=8.5)
    fig.text(0.008, 0.572, "b", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.savefig(out)
    return fig


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments"); ap.add_argument("--out", default=os.path.join(HERE, ".."))
    ap.add_argument("--previews", default=os.path.join(HERE, "previews")); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    D = Data(find_experiments(a.experiments))
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.previews, exist_ok=True)
    for name, fn in (("Fig1", fig1), ("Fig2", fig2), ("Fig3", fig3), ("Fig4", fig4)):
        if a.only and name not in a.only:
            continue
        pdf = os.path.join(a.out, name + ".pdf")
        fig = fn(D, pdf)
        png = os.path.join(a.previews, name)
        try:  # rasterise the PDF itself so the preview shows exactly what the journal receives
            subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile", pdf, png], check=True)
        except (OSError, subprocess.CalledProcessError):
            fig.savefig(png + ".png", dpi=220)
        plt.close(fig)
        print("wrote", pdf, "and", png + ".png")


if __name__ == "__main__":
    main()
