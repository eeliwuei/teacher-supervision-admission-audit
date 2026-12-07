#!/usr/bin/env python3
"""E1a: runtime gate parity audit + 9 supervision-attachment / selective-filtering baselines on real batches.

Input: runtime_dump_<ds>_seed42.pkl (real Ultralytics dataloader + real stock gate, e1_dump_runtime_batches.py)
Oracle: library-exact mapping of matched_gt_bbox paired to the batch label by per-image/class Hungarian.
CPU only, read-only. Usage: e1a_supervision_baselines.py <weapon|public>
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "4"
import sys, json, math, time
from collections import Counter, defaultdict
import numpy as np, pandas as pd
import torch
torch.set_num_threads(4)
from scipy.optimize import linear_sum_assignment
from e1_common import *
import ccad_dataset_adapter as ada

ds = sys.argv[1]
CL = CLASSES[ds]
t0 = time.time()
rows, by_stem = load_bank(ds)
dump = load_dump(ds, 42)
units = build_units(ds, dump, by_stem)
N = len(rows)
print(ds, "E1 rows", N, "units", len(units), "load %.1fs" % (time.time() - t0), flush=True)

# ---------------------------------------------------------------- per-unit matrices
def t32_iou(batch_xyxy, norm_xywh_list):
    """IoU exactly as the stock gate: float32 tensors, ada.xywh_iou on normalised xywh."""
    b = batch_xyxy
    bx = torch.tensor([[(b[0] + b[2]) / 2 / S, (b[1] + b[3]) / 2 / S, (b[2] - b[0]) / S, (b[3] - b[1]) / S]], dtype=torch.float32)
    return [float(ada.xywh_iou(bx, torch.tensor([t], dtype=torch.float32))[0]) for t in norm_xywh_list]

for u in units:
    L = u["labels"]; R = u["rows"]; nl, nr = len(L), len(R)
    w0, h0 = u["w0"], u["h0"]
    u["rcls"] = np.array([int(r["matched_gt_class_id"]) for r in R], int)
    u["lcls"] = L[:, 0].astype(int) if nl else np.zeros(0, int)
    same = (u["rcls"][:, None] == u["lcls"][None, :]) if nl and nr else np.zeros((nr, nl), bool)
    u["same"] = same
    # stock adapter normalized boxes (exact library call) and float-pad legacy normalized boxes
    # recover the batch box exactly as the dataloader produced it (float32 xywh) from the dump
    im = u
    lab_xywh = [None] * nl
    for j in range(nl):
        x1, y1, x2, y2 = L[j, 1:]
        lab_xywh[j] = [(x1 + x2) / 2 / S, (y1 + y2) / 2 / S, (x2 - x1) / S, (y2 - y1) / S]
    u["lab_xywh"] = lab_xywh
    def norm(b):
        return [(b[0] + b[2]) / 2 / S, (b[1] + b[3]) / 2 / S, (b[2] - b[0]) / S, (b[3] - b[1]) / S]
    ori = (h0, w0); rs = (960, 960)
    gt_int = [ada.xyxy_to_xywh_norm(r["matched_gt_bbox"], ori, rs) for r in R]
    gt_flt = [norm(adapter_xyxy(r["matched_gt_bbox"], w0, h0, float_pad=True)) for r in R]
    gt_lib = [norm(library_xyxy(r["matched_gt_bbox"], w0, h0)) for r in R]
    gt_libf = [norm(library_xyxy(r["matched_gt_bbox"], w0, h0, float_pad=True)) for r in R]
    def mat(gts):
        M = np.zeros((nr, nl))
        for j in range(nl):
            bx = torch.tensor([lab_xywh[j]], dtype=torch.float32)
            for i in range(nr):
                M[i, j] = float(ada.xywh_iou(bx, torch.tensor([gts[i]], dtype=torch.float32))[0])
        return M
    u["I_int"], u["I_flt"], u["I_lib"], u["I_libf"] = mat(gt_int), mat(gt_flt), mat(gt_lib), mat(gt_libf)
    g = np.array(gt_int).reshape(-1, 4); lb = np.array(lab_xywh).reshape(-1, 4)
    u["L1"] = np.abs(g[:, None, :] - lb[None, :, :]).sum(-1) if nl and nr else np.zeros((nr, nl))
print("matrices %.1fs" % (time.time() - t0), flush=True)

# ---------------------------------------------------------------- oracle
oracle, oiou = {}, {}
for u in units:
    for c in set(u["rcls"].tolist()):
        ri = np.where(u["rcls"] == c)[0]; lj = np.where(u["lcls"] == c)[0]
        if len(lj) == 0:
            continue
        M = u["I_lib"][np.ix_(ri, lj)]
        a, b = linear_sum_assignment(1 - M)
        for x, y in zip(a, b):
            oracle[u["rows"][ri[x]]["_idx"]] = (u["im_file"], int(lj[y]))
            oiou[u["rows"][ri[x]]["_idx"]] = float(M[x, y])
oi = np.array(list(oiou.values()))
print("oracle pairs", len(oracle), "min IoU", oi.min(), flush=True)

# ---------------------------------------------------------------- matchers
def stock_loop(u, I, tau):
    """Exact control flow of build_batch_teacher_targets (label-major greedy, strict >, used set)."""
    out, used = {}, set()
    for j in range(len(u["labels"])):
        best, bi = 0.0, None
        for i in range(len(u["rows"])):
            if not u["same"][i, j] or i in used:
                continue
            if I[i, j] > best:
                best, bi = I[i, j], i
        if bi is None or best < tau:
            continue
        used.add(bi); out[bi] = j
    return out

def greedy_global(u, I, tau, higher_better=True):
    pairs = [(I[i, j], i, j) for i in range(len(u["rows"])) for j in range(len(u["labels"])) if u["same"][i, j]]
    pairs.sort(key=lambda t: -t[0] if higher_better else t[0])
    out, ur, ul = {}, set(), set()
    for v, i, j in pairs:
        if (higher_better and v < tau) or (not higher_better and v > tau):
            break
        if i in ur or j in ul:
            continue
        out[i] = j; ur.add(i); ul.add(j)
    return out

def hungarian(u, C, accept):
    out = {}
    for c in set(u["rcls"].tolist()):
        ri = np.where(u["rcls"] == c)[0]; lj = np.where(u["lcls"] == c)[0]
        if len(lj) == 0:
            continue
        a, b = linear_sum_assignment(C[np.ix_(ri, lj)])
        for x, y in zip(a, b):
            if accept(ri[x], lj[y]):
                out[int(ri[x])] = int(lj[y])
    return out

def run(matcher):
    A = {}
    for u in units:
        for i, j in matcher(u).items():
            A[u["rows"][i]["_idx"]] = (u["im_file"], j)
    return A

# row-level metadata
meta = {}
for u in units:
    for i, r in enumerate(u["rows"]):
        w0, h0 = u["w0"], u["h0"]
        shape = "square" if w0 == h0 else ("tall" if h0 > w0 else "wide")
        nsame = int((u["lcls"] == u["rcls"][i]).sum())
        meta[r["_idx"]] = dict(cls=CL[int(r["matched_gt_class_id"])], shape=shape, multi=nsame >= 2,
                               p_top1=float(r["teacher_top1_score"]), probs=np.array(r["class_probabilities"], float),
                               y=int(r["matched_gt_class_id"]))
assert len(meta) == N, (len(meta), N)

def metrics(A, name):
    corr = sum(1 for k, v in A.items() if oracle.get(k) == v)
    nA, nO = len(A), len(oracle)
    multi_adm = [k for k in A if meta[k]["multi"]]
    mis = sum(1 for k in multi_adm if oracle.get(k) != A[k])
    rej_with_or = sum(1 for k in oracle if k not in A)
    union = nA + nO - corr
    res = {"method": name, "admitted": nA, "admitted_share_pct": 100 * nA / N,
           "oracle_precision_pct": 100 * corr / nA if nA else float("nan"),
           "oracle_recall_pct": 100 * corr / nO, "multi_inst_admitted": len(multi_adm),
           "wrong_object_mispair_pct": 100 * mis / len(multi_adm) if multi_adm else 0.0,
           "false_rejection_pct": 100 * rej_with_or / nO, "jaccard_oracle": corr / union if union else 1.0}
    gaps = {}
    for fam in ("cls", "shape"):
        rates = {}
        for gname in sorted(set(m[fam] for m in meta.values())):
            ids = [k for k, m in meta.items() if m[fam] == gname]
            rates[gname] = sum(1 for k in ids if k in A) / len(ids)
        gaps[fam] = (max(rates.values()) - min(rates.values()), rates)
    res["delta_max_class_pp"] = 100 * gaps["cls"][0]; res["delta_max_shape_pp"] = 100 * gaps["shape"][0]
    res["delta_max_pp"] = max(res["delta_max_class_pp"], res["delta_max_shape_pp"])
    res["rates_class"] = gaps["cls"][1]; res["rates_shape"] = gaps["shape"][1]
    cells = Counter((m["cls"], m["shape"]) for m in meta.values())
    ca = Counter((meta[k]["cls"], meta[k]["shape"]) for k in A)
    kl = 0.0
    for c, q in cells.items():
        p = ca.get(c, 0) / max(nA, 1); qq = q / N
        if p > 0:
            kl += p * math.log(p / qq)
    res["subgroup_kl_nats"] = kl
    return res

results, timing = [], {}
def bench(name, matcher_or_A):
    t = time.perf_counter()
    A = run(matcher_or_A) if callable(matcher_or_A) else matcher_or_A
    timing[name] = 1000 * (time.perf_counter() - t)
    r = metrics(A, name); r["runtime_ms"] = timing[name]; results.append(r)
    return A

# ---- parity of the reimplemented stock gate with the REAL runtime gate
A_runtime = {}
for u in units:
    rowkey = {(int(r["matched_gt_id"]), int(r["query_id"])): i for i, r in enumerate(u["rows"])}
    for j, gd in u["gate"].items():
        i = rowkey[(gd["matched_gt_id"], gd["query_id"])]
        A_runtime[u["rows"][i]["_idx"]] = (u["im_file"], int(j))
A_stock = bench("1 Stock Gate (Adapter Round + IntPad, IoU>=0.999)", lambda u: stock_loop(u, u["I_int"], 0.999))
parity = {"runtime_gate_admitted": len(A_runtime), "reimpl_stock_admitted": len(A_stock),
          "pairs_identical": A_runtime == A_stock,
          "sym_diff": len(set(A_runtime.items()) ^ set(A_stock.items()))}
A_leg = bench("2 Legacy Gate (Adapter Round + FloatPad, IoU>=0.999)", lambda u: stock_loop(u, u["I_flt"], 0.999))
for tau in (0.9995, 0.999, 0.995, 0.99, 0.98, 0.95, 0.90, 0.75, 0.50):
    bench(f"3 Relaxed IoU (stock loop, IntPad) tau={tau}", lambda u, tau=tau: stock_loop(u, u["I_int"], tau))
bench("4 Greedy class-aware max-IoU (tau=0.50)", lambda u: greedy_global(u, u["I_int"], 0.50))
bench("5 Hungarian class-aware 1-IoU (tau=0.50)", lambda u: hungarian(u, 1 - u["I_int"], lambda i, j, u=u: u["I_int"][i, j] >= 0.50))
for th in (0.0025, 0.005, 0.01, 0.05):
    bench(f"6 Normalized-L1 cxcywh Hungarian (L1<={th})", lambda u, th=th: hungarian(u, u["L1"], lambda i, j, u=u: u["L1"][i, j] <= th))
# selection-only baselines: pair every row by unthresholded Hungarian max-IoU, then filter by a score
A_pair = run(lambda u: hungarian(u, 1 - u["I_int"], lambda i, j, u=u: u["I_int"][i, j] > 0))
K = len(A_stock)
def select(score, k=None, thr=None, name=""):
    t = time.perf_counter()
    keys = list(A_pair)
    if thr is not None:
        keep = [k_ for k_ in keys if score(k_) >= thr]
    else:
        keep = sorted(keys, key=lambda k_: -score(k_))[:k]
    A = {k_: A_pair[k_] for k_ in keep}
    timing[name] = 1000 * (time.perf_counter() - t)
    r = metrics(A, name); r["runtime_ms"] = timing[name]; results.append(r)
    return A
select(lambda k: meta[k]["p_top1"], thr=0.50, name="7a Teacher top-1 confidence p>=0.50")
select(lambda k: meta[k]["p_top1"], k=K, name="7b Teacher top-1 confidence (budget=Stock)")
def ent(k):
    p = meta[k]["probs"]; p = p / p.sum(); return float(-(p * np.log(np.clip(p, 1e-12, 1))).sum())
def margin(k):
    p = np.sort(meta[k]["probs"])[::-1]; return float(p[0] - p[1])
select(lambda k: -ent(k), k=K, name="8a Predictive entropy, lowest (budget=Stock)")
select(lambda k: margin(k), k=K, name="8b Top1-top2 margin, highest (budget=Stock)")
# 9 Confident learning (Northcutt et al. 2021) on target-class probabilities with given label y
def confident_learning(method):
    keys = list(A_pair); nC = len(CL)
    P = np.array([meta[k]["probs"][:nC] for k in keys]); y = np.array([meta[k]["y"] for k in keys])
    P = P / P.sum(1, keepdims=True)
    t = np.array([P[y == j, j].mean() for j in range(nC)])
    above = P >= t[None, :]
    yhat = np.where(above.any(1), np.argmax(np.where(above, P, -1), 1), -1)
    issue = (yhat >= 0) & (yhat != y)
    if method == "prune_by_noise_rate":
        C = np.zeros((nC, nC), int)
        for a_, b_ in zip(y[yhat >= 0], yhat[yhat >= 0]):
            C[a_, b_] += 1
        issue = np.zeros(len(keys), bool)
        for i_ in range(nC):
            for j_ in range(nC):
                if i_ == j_ or C[i_, j_] == 0:
                    continue
                idx = np.where(y == i_)[0]
                mg = P[idx, j_] - P[idx, i_]
                issue[idx[np.argsort(-mg)[:C[i_, j_]]]] = True
    return {k: A_pair[k] for k, bad in zip(keys, issue) if not bad}, t.tolist(), int(issue.sum())
cl_info = {}
for mth in ("confident_learning", "prune_by_noise_rate"):
    t = time.perf_counter(); A, thr, nis = confident_learning(mth)
    nm = f"9 Confident learning ({mth})"; timing[nm] = 1000 * (time.perf_counter() - t)
    r = metrics(A, nm); r["runtime_ms"] = timing[nm]; results.append(r); cl_info[mth] = {"thresholds": thr, "n_pruned": nis}
# library-exact reference rows (not baselines; parity / variants)
bench("R1 Library ceil + IntPad (exact pipeline arithmetic), stock loop", lambda u: stock_loop(u, u["I_lib"], 0.999))
bench("R2 Library ceil + FloatPad, stock loop", lambda u: stock_loop(u, u["I_libf"], 0.999))
bench("R3 Oracle (upper bound)", dict(oracle))

# ---------------------------------------------------------------- parity / geometry audit
geo = Counter(); rr = []
for u in units:
    g = library_geom(u["w0"], u["h0"])
    geo["lb_in_hw==library(h,w)"] += int(tuple(u["lb_in_hw"]) == (g["h"], g["w"]))
    geo["pad_lt==library(left,top)"] += int(tuple(u["pad_lt"]) == (g["left"], g["top"]))
    geo["units"] += 1
    r_ = min(S / u["w0"], S / u["h0"])
    for i, r in enumerate(u["rows"]):
        k = r["_idx"]; m = meta[k]
        sw, sh = u["w0"] * r_, u["h0"] * r_
        cnr = (min(math.ceil(sw), S) != min(round(sw), S)) or (min(math.ceil(sh), S) != min(round(sh), S))  # compare after the loader's clamp to S
        aniso = abs(g["sx"] - g["sy"]) > 1e-12
        bw, bh = r["matched_gt_bbox"][2] - r["matched_gt_bbox"][0], r["matched_gt_bbox"][3] - r["matched_gt_bbox"][1]
        area = bw * bh
        tot = (960 - g["w"]) if g["w"] < 960 else (960 - g["h"])
        jo = oracle.get(k, (None, None))[1]
        rr.append(dict(row_idx=k, bank_line=r["_line"], image_id=r["image_id"], query_id=int(r["query_id"]),
                       matched_gt_id=int(r["matched_gt_id"]), cls=m["cls"], shape=m["shape"], w0=int(u["w0"]), h0=int(u["h0"]),
                       coco_area_scale="small" if area < 32 ** 2 else ("medium" if area < 96 ** 2 else "large"),
                       resize_ceil_ne_round=int(cnr), anisotropic_scale_flag=int(aniso),
                       runtime_pad_total=int(tot), runtime_pad_parity="odd" if tot % 2 else "even",
                       multi_instance=int(m["multi"]), teacher_top1_score=m["p_top1"],
                       admitted_runtime=int(k in A_runtime), admitted_legacy_floatpad=int(k in A_leg),
                       oracle_iou_library=oiou.get(k), stock_iou_to_oracle_label=float(u["I_int"][i, jo]) if jo is not None else None,
                       floatpad_iou_to_oracle_label=float(u["I_flt"][i, jo]) if jo is not None else None,
                       iou_padfix_only=float(iou_xyxy(hybrid_xyxy(r["matched_gt_bbox"], u["w0"], u["h0"], "adapter", "library"), u["labels"][jo, 1:])) if jo is not None else None,
                       iou_scalefix_only=float(iou_xyxy(hybrid_xyxy(r["matched_gt_bbox"], u["w0"], u["h0"], "library", "adapter"), u["labels"][jo, 1:])) if jo is not None else None,
                       source=("D2" if "/ari-dasci__OD-WeaponDetection/" in str(r.get("image_path_resolved")) else
                               "D4" if "/dangerous_items_voc_2024/" in str(r.get("image_path_resolved")) else
                               "D3" if os.path.basename(str(r.get("image_path_resolved"))).startswith("hf_w_turki_ds_") else
                               "other") if ds == "weapon" else "coco_train2017"))
rdf = pd.DataFrame(rr).sort_values("row_idx")
rdf.to_csv(f"{OUT}/e1a_rows_{ds}.csv", index=False)
def brk(col):
    g = rdf.groupby(col)["admitted_runtime"].agg(["size", "sum", "mean"]).reset_index()
    g.columns = [col, "n", "admitted", "rate"]; g["rejected"] = g["n"] - g["admitted"]
    gl = rdf.groupby(col)["admitted_legacy_floatpad"].mean().reset_index(drop=True); g["rate_legacy_floatpad"] = gl
    return g.to_dict("records")
breakdown = {c: brk(c) for c in ["cls", "shape", "coco_area_scale", "runtime_pad_parity", "resize_ceil_ne_round",
                                  "anisotropic_scale_flag", "source", "multi_instance"]}
# static (row-wise, non-greedy) adapter decision vs runtime
st = (rdf["stock_iou_to_oracle_label"] >= 0.999).astype(int)
parity.update(
    static_rowwise_adapter_int_admitted=int(st.sum()),
    static_rowwise_vs_runtime_agree=int((st == rdf["admitted_runtime"]).sum()),
    library_oracle_iou_min=float(rdf["oracle_iou_library"].min()),
    library_oracle_iou_p001=float(rdf["oracle_iou_library"].quantile(0.001)),
    rows_oracle_iou_lt_0p9999=int((rdf["oracle_iou_library"] < 0.9999).sum()),
    rows_resize_ceil_ne_round=int(rdf["resize_ceil_ne_round"].sum()),
    rows_anisotropic=int(rdf["anisotropic_scale_flag"].sum()),
    geometry=dict(geo),
    runtime_meta={k: v for k, v in dump["meta"].items() if k != "transforms"})
# root-cause decomposition of runtime rejections
rej = rdf[rdf.admitted_runtime == 0]
pf = rej["iou_padfix_only"] >= 0.999; sf = rej["iou_scalefix_only"] >= 0.999
rootcause = {"rejected": int(len(rej)), "padfix_alone_admits": int(pf.sum()), "scalefix_alone_admits": int(sf.sum()),
             "pad_only_cause": int((pf & ~sf).sum()), "scale_only_cause": int((~pf & sf).sum()),
             "either_fix_suffices": int((pf & sf).sum()), "both_required": int((~pf & ~sf).sum())}
res = pd.DataFrame(results)
res.drop(columns=["rates_class", "rates_shape"]).to_csv(f"{OUT}/e1a_baselines_{ds}.csv", index=False)
out = {"dataset": ds, "n_e1_rows": N, "n_units": len(units), "oracle_pairs": len(oracle),
       "parity": parity, "runtime_breakdown": breakdown, "root_cause": rootcause, "confident_learning": cl_info,
       "results": results, "elapsed_s": round(time.time() - t0, 1)}
json.dump(out, open(f"{OUT}/e1a_results_{ds}.json", "w"), indent=1, default=float)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(json.dumps(parity, indent=1, default=str)); print(json.dumps(rootcause))
print(res[["method", "admitted", "admitted_share_pct", "oracle_precision_pct", "oracle_recall_pct", "wrong_object_mispair_pct",
           "false_rejection_pct", "jaccard_oracle", "delta_max_pp", "subgroup_kl_nats", "runtime_ms"]].round(3).to_string())
for c, v in breakdown.items():
    print(c, pd.DataFrame(v).round(4).to_string(index=False))
print("DONE %.1fs" % (time.time() - t0))
