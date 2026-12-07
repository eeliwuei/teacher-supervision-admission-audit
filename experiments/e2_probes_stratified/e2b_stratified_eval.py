#!/usr/bin/env python3
"""E2b: stratified COCO evaluation (faster_coco_eval point estimates + verified numpy COCO-AP image-cluster bootstrap).

Usage: e2b_stratified_eval.py weapon   -> 20 mechanism runs (+ protocol C0-R/C1-M for reference), paired same-card contrasts
       e2b_stratified_eval.py public   -> 4 public students (CPU YOLO.val predictions), single seed, paired image bootstrap
Strata: image shape (tall/square/wide); gate-vulnerability at 960 (short side ceil!=round; anisotropic per-axis scale);
        class; COCO box area (small/medium/large, GT 'area').
CPU only, read-only on existing assets.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "8"
import contextlib, hashlib, io, json, math, sys, time
from collections import defaultdict
import numpy as np, pandas as pd
from scipy import stats
from faster_coco_eval import COCO, COCOeval_faster

MODE = sys.argv[1]
B = int(os.environ.get("B", "5000"))
DELTA = 0.01                     # equivalence margin in mAP (= Addendum-06 BAND)
OUT = "/deepet/police_ai_video/experiments/kais_rev_20261207_cnrfix/e2_probes_stratified"
E = "/deepet/police_ai_video/experiments/ccad_yolo26n/eval/factorial_v3_freeze"
PUB = "/deepet/police_ai_video/experiments/ccad_yolo26n_public_coco/yolo_dataset_v1"
IOUS = np.linspace(0.5, 0.95, 10); RECS = np.linspace(0, 1, 101)
AREAS = {"all": (0, 1e10), "small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e10)}
S = 960


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def vuln_flags(w0, h0, S=S):
    r = S / max(h0, w0)
    sw, sh = w0 * r, h0 * r
    cnr = (min(math.ceil(sw), S) != min(round(sw), S)) or (min(math.ceil(sh), S) != min(round(sh), S))  # compare after the loader's clamp to S
    w, h = min(math.ceil(sw), S), min(math.ceil(sh), S)
    aniso = abs(w / w0 - h / h0) > 1e-12
    return int(cnr), int(aniso)


# ---------------------------------------------------------------- data
if MODE == "weapon":
    def mech(m, s): return f"C1-M-{m}_seed{s}_kaisv4mech"
    SEEDS = [42, 1337, 20260703]
    ARMS = {"nokd80": lambda s: f"C0-R-std-c80_seed{s}_kaisv4mech", "std80": lambda s: f"C1-M-std-c80_seed{s}_kaisv4mech",
            "fixall": lambda s: mech("fixall", s), "oldmask": lambda s: mech("oldmask", s),
            "rand80": lambda s: mech("randmask", s) if s != 20260703 else "C1-M-randmask-c80_seed20260703_kaisv4mech",
            "nokd40": lambda s: f"C0-R-std_seed{s}_kaisv4mech" if s != 20260703 else f"C0-R_seed{s}_kaisv4",
            "std40": lambda s: mech("std", s) if s != 20260703 else f"C1-M_seed{s}_kaisv4"}
    CONTRASTS = [("std80", "nokd80"), ("fixall", "nokd80"), ("fixall", "std80"), ("oldmask", "std80"),
                 ("oldmask", "rand80"), ("rand80", "fixall"), ("std40", "nokd40")]
    runs = sorted({f(s) for f in ARMS.values() for s in SEEDS} |
                  {d for d in os.listdir(E) if d.endswith("_kaisv4mech")})
    gt_path = f"{E}/C1-M_seed42_kaisv4/val_gt_coco.json"
    gt_sha = {r: sha(f"{E}/{r}/val_gt_coco.json") for r in runs}
    assert len(set(gt_sha.values())) == 1, "GT copies differ"
    gt = json.load(open(gt_path))
    pred_files = {r: f"{E}/{r}/predictions_coco.json" for r in runs}
    CATS = {1: "knife", 2: "gun", 3: "stick"}
    # verify (w0,h0) against image files (header read)
    from PIL import Image
    roots = ["/deepet/police_ai_video/00_data/weapon_detection_ccad_v2/images/val",
             "/deepet/police_ai_video/00_data/weapon_detection_ccad_v2_dfine_full5/images/val"]
    size_check = {"checked": 0, "mismatch": 0, "missing": 0}
    for im in gt["images"]:
        p = next((f"{r}/{im['file_name']}" for r in roots if os.path.exists(f"{r}/{im['file_name']}")), None)
        if p is None:
            size_check["missing"] += 1; continue
        with Image.open(p) as I:
            w, h = I.size
        size_check["checked"] += 1; size_check["mismatch"] += int((w, h) != (im["width"], im["height"]))
else:
    SEEDS = [42]
    ARMS = {a: (lambda s, a=a: a) for a in ["P-C0-R", "P-C1-M", "P-C4-M", "P-C4MixFT-M"]}
    CONTRASTS = [("P-C1-M", "P-C0-R"), ("P-C4-M", "P-C0-R"), ("P-C4MixFT-M", "P-C0-R"), ("P-C1-M", "P-C4-M")]
    runs = list(ARMS)
    d = np.load(f"{PUB}/labels/val.cache", allow_pickle=True).item()
    images, anns = [], []
    for l in d["labels"]:
        h0, w0 = l["shape"]; iid = int(os.path.splitext(os.path.basename(l["im_file"]))[0])
        images.append({"id": iid, "file_name": os.path.basename(l["im_file"]), "width": int(w0), "height": int(h0)})
        for c, b in zip(np.asarray(l["cls"]).ravel(), np.asarray(l["bboxes"]).reshape(-1, 4)):
            b = [float(x) for x in b]; bw, bh = b[2] * w0, b[3] * h0
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": int(c) + 1,
                         "bbox": [(b[0] - b[2] / 2) * w0, (b[1] - b[3] / 2) * h0, bw, bh], "area": bw * bh, "iscrowd": 0})
    gt = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "knife"}, {"id": 2, "name": "baseball_bat"}, {"id": 3, "name": "scissors"}]}
    gt_path = f"{OUT}/public_eval/public_val_gt_coco.json"
    json.dump(gt, open(gt_path, "w"))
    pred_files = {}
    for r in runs:
        P = json.load(open(f"{OUT}/public_eval/{r}/predictions.json"))
        for p in P:
            p["image_id"] = int(p["image_id"])
        pf = f"{OUT}/public_eval/{r}/predictions_coco.json"; json.dump(P, open(pf, "w")); pred_files[r] = pf
    CATS = {1: "knife", 2: "baseball_bat", 3: "scissors"}
    size_check = {"source": "Ultralytics val.cache shapes (exif-corrected), 3863 images"}
    gt_sha = {"public_val_gt_coco.json": sha(gt_path)}

img_ids = sorted(im["id"] for im in gt["images"]); NI = len(img_ids); iidx = {i: k for k, i in enumerate(img_ids)}
info = {im["id"]: im for im in gt["images"]}
shape = np.array(["square" if info[i]["width"] == info[i]["height"] else ("tall" if info[i]["height"] > info[i]["width"] else "wide") for i in img_ids])
vf = np.array([vuln_flags(info[i]["width"], info[i]["height"]) for i in img_ids])
STRATA = {"all": np.ones(NI, bool), "shape=tall": shape == "tall", "shape=square": shape == "square", "shape=wide": shape == "wide",
          "ceil!=round@960": vf[:, 0] == 1, "ceil==round@960": vf[:, 0] == 0,
          "anisotropic@960": vf[:, 1] == 1, "isotropic@960": vf[:, 1] == 0}
gt_by = defaultdict(list)
for a in gt["annotations"]:
    gt_by[(a["image_id"], a["category_id"])].append(a)
strata_counts = {k: {"images": int(m.sum()), "gt_boxes": int(sum(len(gt_by[(img_ids[j], c)]) for j in np.where(m)[0] for c in CATS))}
                 for k, m in STRATA.items()}
print(MODE, "runs", len(runs), "images", NI, strata_counts, size_check, flush=True)


# ---------------------------------------------------------------- faster_coco_eval point estimates
def fce(pred_file, imgs=None, cat=None, area="all"):
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(gt_path); cd = cg.loadRes(pred_file)
        ev = COCOeval_faster(cg, cd, "bbox")
        ev.params.catIds = [cat] if cat else sorted(CATS)
        if imgs is not None:
            ev.params.imgIds = imgs
        ev.evaluate(); ev.accumulate(); ev.summarize()
    ai = ["all", "small", "medium", "large"].index(area)
    p = ev.eval["precision"][:, :, :, ai, -1]           # T,R,K at maxDets=100
    def m(x):
        x = x[x > -1]; return float(x.mean()) if x.size else float("nan")
    return m(p), m(p[0])


# ---------------------------------------------------------------- numpy COCO AP (pycocotools semantics) with image weights
def iou_xywh(d, g):
    dx1, dy1, dx2, dy2 = d[:, 0], d[:, 1], d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]
    gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]
    iw = np.clip(np.minimum(dx2[:, None], gx2[None]) - np.maximum(dx1[:, None], gx1[None]), 0, None)
    ih = np.clip(np.minimum(dy2[:, None], gy2[None]) - np.maximum(dy1[:, None], gy1[None]), 0, None)
    inter = iw * ih
    return inter / (d[:, 2:3] * d[:, 3:4] + (g[:, 2] * g[:, 3])[None] - inter)


def prep_run(pred_file):
    P = json.load(open(pred_file))
    dt_by = defaultdict(list)
    for p in P:
        if p["image_id"] in iidx and p["category_id"] in CATS:
            dt_by[(p["image_id"], p["category_id"])].append(p)
    R = {}
    for an, (a0, a1) in AREAS.items():
        for c in CATS:
            img, sc, tp, ig = [], [], [], []
            ng = np.zeros(NI)
            for i in img_ids:
                g = gt_by.get((i, c), []); d = dt_by.get((i, c), [])
                gar = np.array([x["area"] for x in g]); gig = (gar < a0) | (gar > a1) if len(g) else np.zeros(0, bool)
                ng[iidx[i]] = int((~gig).sum())
                if not d:
                    continue
                d = sorted(d, key=lambda x: -x["score"])[:100]
                order = np.argsort(gig, kind="mergesort"); gig = gig[order]; gb = np.array([g[k]["bbox"] for k in order]).reshape(-1, 4)
                db = np.array([x["bbox"] for x in d]).reshape(-1, 4)
                ious = iou_xywh(db, gb) if len(g) else np.zeros((len(d), 0))
                dtm = np.zeros((10, len(d)), bool); dig = np.zeros((10, len(d)), bool)
                for t, thr in enumerate(IOUS):
                    gtm = np.zeros(len(g), bool)
                    for di in range(len(d)):
                        best = min(thr, 1 - 1e-10); m = -1
                        for gi in range(len(g)):
                            if gtm[gi]:
                                continue
                            if m > -1 and (not gig[m]) and gig[gi]:
                                break
                            if ious[di, gi] < best:
                                continue
                            best = ious[di, gi]; m = gi
                        if m == -1:
                            continue
                        dig[t, di] = gig[m]; dtm[t, di] = True; gtm[m] = True
                dar = db[:, 2] * db[:, 3]
                out = (dar < a0) | (dar > a1)
                dig |= (~dtm) & out[None]
                img += [iidx[i]] * len(d); sc += [x["score"] for x in d]; tp.append(dtm); ig.append(dig)
            if img:
                sc = np.array(sc); o = np.argsort(-sc, kind="mergesort")
                R[(an, c)] = dict(img=np.array(img)[o], tp=np.concatenate(tp, 1)[:, o], ig=np.concatenate(ig, 1)[:, o], ng=ng)
            else:
                R[(an, c)] = dict(img=np.zeros(0, int), tp=np.zeros((10, 0), bool), ig=np.zeros((10, 0), bool), ng=ng)
    return R


def ap_weighted(r, W):
    """W: (b, NI) image weights. Returns (b, 10) AP per IoU threshold; NaN if no GT."""
    npig = W @ r["ng"]                                     # (b,)
    b = W.shape[0]
    out = np.full((b, 10), np.nan)
    if r["img"].size == 0:
        out[npig > 0] = 0.0
        return out
    wd = W[:, r["img"]]                                    # (b, nd)
    for t in range(10):
        keep = ~r["ig"][t]
        tpw = np.cumsum(wd[:, keep] * r["tp"][t, keep][None], 1)
        fpw = np.cumsum(wd[:, keep] * (~r["tp"][t, keep])[None], 1)
        if tpw.shape[1] == 0:
            out[:, t] = np.where(npig > 0, 0.0, np.nan); continue
        with np.errstate(divide="ignore", invalid="ignore"):
            rc = tpw / npig[:, None]
            pr = tpw / np.maximum(tpw + fpw, np.finfo(float).eps)
        pr = np.maximum.accumulate(pr[:, ::-1], 1)[:, ::-1]
        # zero-weight dets (images not drawn) keep cumsum flat; harmless for precision envelope
        q = np.zeros((b, 101))
        nd = rc.shape[1]
        for k in range(b):
            inds = np.searchsorted(rc[k], RECS, side="left")
            valid = inds < nd
            q[k] = np.where(valid, pr[k, np.minimum(inds, nd - 1)], 0.0)
        out[:, t] = np.where(npig > 0, q.mean(1), np.nan)
    return out


def metric_from(Rr, W, area="all", cats=None):
    """mAP50-95 and mAP50 over cats (mean over cats with GT), batched over weight rows."""
    cats = cats or list(CATS)
    A = np.concatenate([np.stack([ap_weighted(Rr[(area, c)], W[s:s + 250]) for c in cats], 1)
                        for s in range(0, W.shape[0], 250)], 0)  # (b, K, 10)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        return np.nanmean(A.reshape(A.shape[0], -1), 1), np.nanmean(A[:, :, 0], 1)


# ---------------------------------------------------------------- run
t0 = time.time()
CELLS = [(s, "all", None) for s in STRATA] + [("all", "all", c) for c in CATS] + [("all", a, None) for a in ("small", "medium", "large")]
def cell_name(s, a, c):
    return s if (a == "all" and c is None) else (f"class={CATS[c]}" if c else f"area={a}")
point = {}
for r in runs:
    for (s, a, c) in CELLS:
        imgs = None if s == "all" else [img_ids[j] for j in np.where(STRATA[s])[0]]
        point[(r, cell_name(s, a, c))] = fce(pred_files[r], imgs, c, a)
print("faster_coco_eval points %.0fs" % (time.time() - t0), flush=True)

rng = np.random.default_rng(20261207)
draw = rng.integers(0, NI, size=(B, NI))
Wb = np.zeros((B, NI))
for k in range(B):
    Wb[k] = np.bincount(draw[k], minlength=NI)
boot, parity = {}, []
for r in runs:
    if not any(r == f(s) for f in ARMS.values() for s in SEEDS):
        continue
    Rr = prep_run(pred_files[r])
    for (s, a, c) in CELLS:
        nm = cell_name(s, a, c)
        W1 = STRATA[s][None].astype(float)
        m1, m50 = metric_from(Rr, W1, a, [c] if c else None)
        parity.append(dict(run=r, cell=nm, numpy_map=float(m1[0]), fce_map=point[(r, nm)][0],
                           numpy_map50=float(m50[0]), fce_map50=point[(r, nm)][1]))
        Wm = Wb * STRATA[s][None]
        boot[(r, nm)] = metric_from(Rr, Wm, a, [c] if c else None)
    print("boot", r, "%.0fs" % (time.time() - t0), flush=True)
par = pd.DataFrame(parity); par["abs_diff_map"] = (par.numpy_map - par.fce_map).abs(); par["abs_diff_map50"] = (par.numpy_map50 - par.fce_map50).abs()
par.to_csv(f"{OUT}/e2b_{MODE}_numpy_vs_fce_parity.csv", index=False)

rows = []
for (A_, B_) in CONTRASTS:
    for (s, a, c) in CELLS:
        nm = cell_name(s, a, c)
        for mi, mname in ((0, "mAP50-95"), (1, "mAP50")):
            d = np.array([point[(ARMS[A_](sd), nm)][mi] - point[(ARMS[B_](sd), nm)][mi] for sd in SEEDS])
            bd = np.mean([boot[(ARMS[A_](sd), nm)][mi] - boot[(ARMS[B_](sd), nm)][mi] for sd in SEEDS], 0)
            bd = bd[~np.isnan(bd)]
            lo, hi = np.percentile(bd, [2.5, 97.5]); lo90, hi90 = np.percentile(bd, [5, 95])
            rec = dict(contrast=f"{A_} - {B_}", stratum=nm, metric=mname, n_seeds=len(SEEDS),
                       per_seed=";".join("%.4f" % x for x in d), mean_diff=float(d.mean()),
                       A_mean=float(np.mean([point[(ARMS[A_](sd), nm)][mi] for sd in SEEDS])),
                       B_mean=float(np.mean([point[(ARMS[B_](sd), nm)][mi] for sd in SEEDS])),
                       boot_ci95_lo=float(lo), boot_ci95_hi=float(hi), boot_ci90_lo=float(lo90), boot_ci90_hi=float(hi90),
                       boot_equiv_delta=bool(lo90 > -DELTA and hi90 < DELTA))
            if len(SEEDS) > 1:
                sd_ = d.std(ddof=1); se = sd_ / math.sqrt(len(d)); df = len(d) - 1
                tq = stats.t.ppf(0.975, df)
                rec.update(t_ci95_lo=float(d.mean() - tq * se), t_ci95_hi=float(d.mean() + tq * se),
                           same_sign=bool(np.all(d > 0) or np.all(d < 0)))
                if se > 0:
                    p_lo = 1 - stats.t.cdf((d.mean() + DELTA) / se, df); p_hi = stats.t.cdf((d.mean() - DELTA) / se, df)
                    rec.update(tost_p=float(max(p_lo, p_hi)), tost_equiv_0p05=bool(max(p_lo, p_hi) < 0.05))
            rows.append(rec)
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/e2b_{MODE}_contrasts.csv", index=False)
ep = pd.DataFrame([dict(run=r, stratum=k, mAP50_95=v[0], mAP50=v[1]) for (r, k), v in point.items()])
ep.to_csv(f"{OUT}/e2b_{MODE}_endpoints_stratified.csv", index=False)
json.dump({"mode": MODE, "B": B, "delta": DELTA, "n_images": NI, "strata_counts": strata_counts, "size_check": size_check,
           "gt_path": gt_path, "gt_sha256": gt_sha if MODE == "public" else {"all_identical": list(set(gt_sha.values()))[0]},
           "pred_sha256": {r: sha(p) for r, p in pred_files.items()},
           "parity_max_abs_diff_map": float(par.abs_diff_map.max()), "parity_max_abs_diff_map50": float(par.abs_diff_map50.max()),
           "elapsed_s": round(time.time() - t0, 1)}, open(f"{OUT}/e2b_{MODE}_meta.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 500)
print("parity max |numpy - fce|:", par.abs_diff_map.max(), par.abs_diff_map50.max())
print(res[res.metric == "mAP50-95"].drop(columns=["metric"]).round(4).to_string())
print("DONE %.0fs" % (time.time() - t0))
