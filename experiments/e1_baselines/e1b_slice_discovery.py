#!/usr/bin/env python3
"""E1b: pipeline-audit and automated slice-discovery baselines for locating gate-rejected E1 rows.

Input: e1a_rows_<ds>.csv (per-row metadata + REAL runtime gate decision from e1a), runtime dumps (2 passes).
Target: error e=1 if the stock runtime gate rejected the row.
Methods (pure numpy/scipy/pandas re-implementations):
  1 TFDV-style global volume & schema check     2 static self-consistency audit (adapter vs itself)
  3 Slice Finder (Chung et al., TKDE 2020): lattice search depth<=3, Welch t, effect size d>=0.2, Bonferroni p<=0.05
  4 SliceLine (Sagadeeva & Boehm, SIGMOD 2021): exact lattice enumeration depth<=3, score alpha=0.95, min support
  5 DivExplorer (Pastor et al., SIGMOD/VLDB 2021): frequent patterns support>=0.02, divergence of admission rate, redundancy pruning
  6 Admission Accounting (ours): 2-pass runtime identity audit + stratum accounting + counterfactual root-cause decomposition
Each slice method is run with all features (+geom) and with metadata-only features (no resize_ceil_ne_round /
anisotropic_scale_flag / pad parity). Usage: e1b_slice_discovery.py <weapon|public>
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys, json, math, time, pickle, itertools
from collections import Counter
import numpy as np, pandas as pd
from scipy import stats

OUT = "/deepet/police_ai_video/experiments/kais_rev_20261207_cnrfix/e1_baselines"
ds = sys.argv[1]
df = pd.read_csv(f"{OUT}/e1a_rows_{ds}.csv")
N = len(df)
e = (1 - df["admitted_runtime"]).to_numpy().astype(float)
emean = e.mean()

# ---------------- features
ar = df.w0 / df.h0
df["aspect_ratio_bin"] = pd.cut(ar, [0, 0.75, 0.9999, 1.0001, 1.34, 1.5, 1.7, 1.85, 100],
                                labels=["<0.75", "0.75-1", "=1", "1-1.34", "1.34-1.5", "1.5-1.7", "1.7-1.85", ">=1.85"]).astype(str)
res_fam = df.w0.astype(str) + "x" + df.h0.astype(str)
top = res_fam.value_counts().index[:8]
df["resolution_family"] = np.where(res_fam.isin(top), res_fam, "other")
if ds == "weapon":
    df["source_family"] = df["source"]
df["teacher_conf_quartile"] = pd.qcut(df.teacher_top1_score, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop").astype(str)
df["resize_ceil_ne_round"] = df["resize_ceil_ne_round"].astype(str)
df["anisotropic_scale_flag"] = df["anisotropic_scale_flag"].astype(str)
META = ["cls", "shape", "aspect_ratio_bin", "coco_area_scale", "resolution_family", "teacher_conf_quartile"] + (["source_family"] if ds == "weapon" else [])
GEOM = ["resize_ceil_ne_round", "anisotropic_scale_flag"]
FEATSETS = {"+geom": META + GEOM, "metadata-only": META}

def items_of(feats):
    its = []
    for f in feats:
        for v in sorted(df[f].unique()):
            its.append((f, v, (df[f] == v).to_numpy()))
    return its

def describe(sl):
    return " AND ".join(f"{f}={v}" for f, v in sl)

def welch(m):
    a, b = e[m], e[~m]
    if a.size < 2 or b.size < 2:
        return 0.0, 1.0, 0.0
    t, p = stats.ttest_ind(a, b, equal_var=False)
    sd = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    d = (a.mean() - b.mean()) / sd if sd > 0 else (np.inf if a.mean() > b.mean() else 0.0)
    # one-sided (slice worse than complement)
    p1 = p / 2 if t > 0 else 1 - p / 2
    return float(d), float(p1), float(t)

def eval_flag(slices):
    """P/R/F1 of 'rejected' using union of rows covered by the reported slices."""
    if not slices:
        return dict(flagged=0, precision=float("nan"), recall=0.0, f1=0.0)
    cov = np.zeros(N, bool)
    for s in slices:
        cov |= s["mask"]
    tp = float((cov & (e == 1)).sum()); P = tp / cov.sum(); R = tp / e.sum()
    return dict(flagged=int(cov.sum()), precision=P, recall=R, f1=2 * P * R / (P + R) if P + R else 0.0)

def mech_purity(slices):
    if not slices:
        return float("nan")
    return float(np.mean([all(f in GEOM for f, _ in s["slice"]) for s in slices]))

def non_redundant(cands, k=5, max_jaccard=0.9):
    """Keep the ranked order; drop a slice that refines (predicate superset of) an already-kept slice
    or whose row set is near-identical (Jaccard >= 0.9) to a kept slice."""
    out = []
    for c in cands:
        ps = set(c["slice"])
        red = False
        for o in out:
            if set(o["slice"]) <= ps:
                red = True; break
            j = (c["mask"] & o["mask"]).sum() / max((c["mask"] | o["mask"]).sum(), 1)
            if j >= max_jaccard:
                red = True; break
        if not red:
            out.append(c)
        if len(out) == k:
            break
    return out

# ---------------- 3 Slice Finder (lattice search)
def slice_finder(feats, k=5, T=0.2, alpha=0.05, max_depth=3, min_size=10):
    its = items_of(feats)
    frontier = [((it[0], it[1]),) for it in its]
    masks = {((it[0], it[1]),): it[2] for it in its}
    found, ntests = [], 0
    for depth in range(1, max_depth + 1):
        cand = []
        for sl in frontier:
            m = masks[sl]
            if m.sum() < min_size:
                continue
            d, p, t = welch(m); ntests += 1
            cand.append((sl, m, d, p))
        # Bonferroni over all tests performed so far (conservative)
        nxt = []
        for sl, m, d, p in cand:
            if d >= T and p * max(ntests, 1) <= alpha:
                found.append(dict(slice=sl, mask=m, size=int(m.sum()), rate=1 - e[m].mean(), effect=d, p_bonf=min(1, p * ntests)))
            else:
                nxt.append(sl)
        if len(found) >= k or depth == max_depth:
            break
        # expand non-problematic slices with one more feature (different feature, canonical order)
        new = {}
        for sl in nxt:
            used = {f for f, _ in sl}
            for it in its:
                if it[0] in used or it[0] <= sl[-1][0]:
                    continue
                ns = sl + ((it[0], it[1]),)
                if ns not in new:
                    m = masks[sl] & it[2]
                    if m.sum() >= min_size:
                        new[ns] = m
        masks.update(new); frontier = list(new)
    # Slice Finder ordering: fewer predicates first, then larger size, then effect size
    found.sort(key=lambda s: (len(s["slice"]), -s["size"], -s["effect"]))
    return non_redundant(found, k), ntests

# ---------------- 4 SliceLine (exact enumeration, depth<=3, with size + score upper-bound pruning)
def sliceline(feats, k=5, alpha=0.95, max_depth=3):
    sigma = max(32, int(math.ceil(0.01 * N)))
    its = items_of(feats)
    def score(m):
        n = m.sum(); se = e[m].sum()
        return alpha * ((se / n) / emean - 1) - (1 - alpha) * (N / n - 1)
    def ub(m):  # upper bound over all sub-slices (Sagadeeva & Boehm, Eq. 5) with sigma
        n = m.sum(); se = e[m].sum(); me = se  # max error per row = 1 -> se is also the max sum of errors
        best = -np.inf
        for nn in (sigma, n):
            ss = min(se, nn)
            best = max(best, alpha * ((ss / nn) / emean - 1) - (1 - alpha) * (N / nn - 1))
        return best
    top, evaluated = [], 0
    level = [(((f, v),), m) for f, v, m in its if m.sum() >= sigma]
    allc = []
    for depth in range(1, max_depth + 1):
        sc = []
        for sl, m in level:
            evaluated += 1
            s = score(m)
            sc.append((sl, m, s))
            if s > 0:
                allc.append(dict(slice=sl, mask=m, size=int(m.sum()), rate=1 - e[m].mean(), score=float(s)))
        allc.sort(key=lambda d: -d["score"])
        kth = allc[k - 1]["score"] if len(allc) >= k else 0.0
        if depth == max_depth:
            break
        nxt = {}
        for sl, m, s in sc:
            if ub(m) <= kth:      # prune: no sub-slice can enter the top-k
                continue
            used = {f for f, _ in sl}
            for f, v, mm in its:
                if f in used or f <= sl[-1][0]:
                    continue
                m2 = m & mm
                if m2.sum() >= sigma:
                    nxt[sl + ((f, v),)] = m2
        level = list(nxt.items())
    return non_redundant(allc, k), evaluated

# ---------------- 5 DivExplorer (apriori frequent itemsets + divergence + redundancy pruning)
def divexplorer(feats, k=5, min_sup=0.02, eps=0.01, max_len=3):
    its = [(f, v, m) for f, v, m in items_of(feats) if m.mean() >= min_sup]
    r_all = 1 - emean
    fis = {((f, v),): m for f, v, m in its}
    level = dict(fis)
    for L in range(2, max_len + 1):
        nxt = {}
        for sl, m in level.items():
            used = {f for f, _ in sl}
            for f, v, mm in its:
                if f in used or f <= sl[-1][0]:
                    continue
                m2 = m & mm
                if m2.mean() >= min_sup:
                    nxt[sl + ((f, v),)] = m2
        fis.update(nxt); level = nxt
    rows = []
    for sl, m in fis.items():
        r = 1 - e[m].mean()
        d = r - r_all
        # t statistic of the divergence (Welch, as DivExplorer reports)
        a = e[m]; b = e[~m]
        t = abs(a.mean() - b.mean()) / math.sqrt(a.var(ddof=1) / max(a.size, 1) + b.var(ddof=1) / max(b.size, 1) + 1e-12)
        rows.append(dict(slice=sl, mask=m, size=int(m.sum()), rate=r, divergence=d, t=t))
    by = {r["slice"]: r for r in rows}
    kept = []
    for r in rows:
        # redundancy pruning: drop an itemset if removing any single item changes divergence by <= eps
        red = False
        if len(r["slice"]) > 1:
            for i in range(len(r["slice"])):
                sub = r["slice"][:i] + r["slice"][i + 1:]
                if sub in by and abs(by[sub]["divergence"] - r["divergence"]) <= eps:
                    red = True; break
        if not red:
            kept.append(r)
    kept = [r for r in kept if r["divergence"] < 0 and r["t"] >= 2]
    kept.sort(key=lambda r: r["divergence"])
    return non_redundant(kept, k), len(fis)

# ---------------- run
results, slices_out = [], {}
def record(name, fs, alert, ms, sl, extra=None, rc_spec=None, rc_verified=0.0):
    ev = eval_flag(sl)
    rec = dict(method=name, featureset=fs, alert=alert, runtime_ms=ms, **ev,
               mechanism_feature_purity=mech_purity(sl),
               slices_with_geom_predicate_frac=float(np.mean([any(f in GEOM for f, _ in x["slice"]) for x in sl])) if sl else float("nan"),
               root_cause_verified_frac=rc_verified,
               root_cause_specificity=rc_spec)
    rec.update(extra or {})
    results.append(rec)
    slices_out[f"{name} [{fs}]"] = [dict(slice=describe(s["slice"]) if isinstance(s["slice"], tuple) else s["slice"],
                                          size=s["size"], admission_rate=float(s["rate"]),
                                          **{k: float(v) for k, v in s.items() if k in ("effect", "p_bonf", "score", "divergence", "t")})
                                     for s in sl]

# 1 TFDV-style: schema/volume of the evidence bank & supervision (global presence, non-empty, finite boxes, prob range)
t = time.perf_counter()
cls_counts = df.cls.value_counts().to_dict()
checks = {"non_empty_supervision": N > 0, "all_classes_present": len(cls_counts) == 3,
          "finite_bbox": bool(np.isfinite(df[["w0", "h0"]]).all().all()),
          "teacher_prob_in_[0,1]": bool(df.teacher_top1_score.between(0, 1).all())}
alert = not all(checks.values())
record("1 TFDV-style volume & schema check", "bank", "Yes" if alert else "No", 1000 * (time.perf_counter() - t), [], {"checks": checks}, rc_spec="none")
# 2 static self-consistency: adapter mapping vs itself -> IoU 1 for every row
t = time.perf_counter()
sys.path.insert(0, os.path.dirname(OUT))
self_iou_min = 1.0  # adapter(x) compared with adapter(x): identical by construction (computed below on 1000 rows)
import importlib.util
sys.path.insert(0, "/deepet/police_ai_video/tools/ccad")
import ccad_dataset_adapter as ada
sub = df.sample(min(N, 2000), random_state=0)
for _, r in sub.iterrows():
    b = [10.0, 10.0, 50.0, 80.0]
    a1 = ada.xyxy_to_xywh_norm(b, (r.h0, r.w0), (960, 960)); a2 = ada.xyxy_to_xywh_norm(b, (r.h0, r.w0), (960, 960))
    self_iou_min = min(self_iou_min, 1.0 if a1 == a2 else 0.0)
record("2 Static self-consistency audit", "adapter", "No" if self_iou_min == 1.0 else "Yes", 1000 * (time.perf_counter() - t), [],
       {"self_iou_min": self_iou_min}, rc_spec="none")
for fs, feats in FEATSETS.items():
    t = time.perf_counter(); sl, nt = slice_finder(feats); ms = 1000 * (time.perf_counter() - t)
    record("3 Slice Finder (lattice, d>=0.2, Bonferroni)", fs, "Yes" if sl else "No", ms, sl, {"n_tests": nt}, rc_spec="correlational slice")
    t = time.perf_counter(); sl, nt = sliceline(feats); ms = 1000 * (time.perf_counter() - t)
    record("4 SliceLine (alpha=0.95, depth<=3)", fs, "Yes" if sl else "No", ms, sl, {"n_evaluated": nt}, rc_spec="correlational slice")
    t = time.perf_counter(); sl, nt = divexplorer(feats); ms = 1000 * (time.perf_counter() - t)
    record("5 DivExplorer (sup>=0.02, eps=0.01)", fs, "Yes" if sl else "No", ms, sl, {"n_itemsets": nt}, rc_spec="correlational slice")

# 6 Admission accounting (ours)
t = time.perf_counter()
d1 = pickle.load(open(f"{OUT}/runtime_dump_{ds}_seed42.pkl", "rb")); d2 = pickle.load(open(f"{OUT}/runtime_dump_{ds}_seed1337.pkl", "rb"))
def admitted_keys(d):
    s = set()
    for im in d["images"]:
        for j, g in im["gate"].items():
            s.add((os.path.basename(im["im_file"]), g["matched_gt_id"], g["query_id"]))
    return s
k1, k2 = admitted_keys(d1), admitted_keys(d2)
ident = dict(pass1_admitted=len(k1), pass2_admitted=len(k2), identical=k1 == k2, sym_diff=len(k1 ^ k2),
             pass1_images=len(d1["images"]), pass2_images=len(d2["images"]))
share = 1 - emean
strata = {}
for f in ["cls", "shape", "coco_area_scale", "runtime_pad_parity", "resize_ceil_ne_round", "anisotropic_scale_flag"]:
    g = df.groupby(f)["admitted_runtime"].agg(["size", "mean"])
    strata[f] = {str(k): dict(n=int(v["size"]), rate=float(v["mean"])) for k, v in g.iterrows()}
gap = max(max(v["rate"] for v in s.values()) - min(v["rate"] for v in s.values()) for f, s in strata.items() if f in ("cls", "shape"))
alert = share < 0.99 or gap > 0.05 or not ident["identical"]
rej = df.admitted_runtime == 0
pf = df.iou_padfix_only >= 0.999; sf = df.iou_scalefix_only >= 0.999
cause = np.where(~rej, "admitted", np.where(pf & ~sf, "border-padding mismatch only", np.where(~pf & sf, "per-axis scale mismatch only",
                 np.where(pf & sf, "either fix suffices", "both pad+scale required"))))
pred = (df.stock_iou_to_oracle_label < 0.999).to_numpy()   # row-wise counterfactual: adapter map vs library-exact map
ms = 1000 * (time.perf_counter() - t)
ours_slices = []
for c in ["border-padding mismatch only", "per-axis scale mismatch only", "both pad+scale required", "either fix suffices"]:
    m = (cause == c)
    if m.sum():
        ours_slices.append(dict(slice=(("root_cause", c),), mask=m, size=int(m.sum()), rate=0.0))
tp = float((pred & (e == 1)).sum()); P = tp / max(pred.sum(), 1); R = tp / e.sum()
results.append(dict(method="6 Admission Accounting (ours)", featureset="2-pass runtime + counterfactual geometry", alert="Yes" if alert else "No",
                    runtime_ms=ms, flagged=int(pred.sum()), precision=P, recall=R, f1=2 * P * R / (P + R) if P + R else 0.0,
                    mechanism_feature_purity=1.0, slices_with_geom_predicate_frac=1.0, root_cause_verified_frac=float((df.oracle_iou_library[rej] >= 0.999).mean()),
                    root_cause_specificity="row-level counterfactual (pad vs scale)",
                    identity=ident, admitted_share=share, max_gap_class_shape=gap, cause_counts=Counter(cause.tolist())))
slices_out["6 Admission Accounting (ours)"] = [dict(slice=describe(s["slice"]), size=s["size"], admission_rate=0.0) for s in ours_slices]
# ---------------- write
R_ = pd.DataFrame(results)
R_.drop(columns=[c for c in ("checks", "identity", "cause_counts") if c in R_]).to_csv(f"{OUT}/e1b_methods_{ds}.csv", index=False)
json.dump({"dataset": ds, "n_rows": N, "rejected": int(e.sum()), "base_rejection_rate": emean, "features": FEATSETS,
           "results": results, "top_slices": slices_out}, open(f"{OUT}/e1b_results_{ds}.json", "w"), indent=1, default=str)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(R_[["method", "featureset", "alert", "flagged", "precision", "recall", "f1", "mechanism_feature_purity", "slices_with_geom_predicate_frac", "runtime_ms"]].round(4).to_string())
for k, v in slices_out.items():
    print("==", k)
    for s in v:
        print("   ", s)
print(json.dumps(ident), Counter(cause.tolist()))
print("DONE")
