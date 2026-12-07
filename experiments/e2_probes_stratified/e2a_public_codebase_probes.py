#!/usr/bin/env python3
"""E2a: runtime array execution of the exact coordinate arithmetic of surveyed public codebases on real COCO data.

Data: ccad_yolo26n_public_coco/yolo_dataset_v1 (val: 3,863 images / 1,206 target boxes; extended: train+val
38,628 images / 12,527 boxes). Image (h0,w0) and normalized boxes are read from the existing Ultralytics label
caches (np.load, read-only).

Probe 1  FGD FeatureLoss.forward (yzd-v/FGD mmdet/mmrazor; same arithmetic in PaddleDetection FGD & DETRDistill):
    new_box[:,0::2] = gt[:,0::2] / img_meta['img_shape'][1] * W ;  new_box[:,1::2] = gt[:,1::2]/img_shape[0]*H
    wmin=floor(x1) wmax=ceil(x2) hmin=floor(y1) hmax=ceil(y2); Mask_fg[hmin:hmax+1, wmin:wmax+1]=max(.,1/((hmax+1-hmin)(wmax+1-wmin)))
  where (H,W) is the feature map of the PADDED batch tensor and img_shape the unpadded resized shape.
  Corrected projection: gt / stride (= gt / pad_shape * feat_shape).
  Scenarios: (i) single image, mmdet Resize(1333,800,keep_ratio)+Pad(size_divisor=32);
             (ii) mmdet GroupSampler 2-aspect-group batches (bs=8,16), batch pad = max H/W in batch (div 32);
             (iii) square canvas 960 / 1024: (a) top-left pad (mmdet Pad(size=)), (b) centred letterbox (YOLO style).
Probe 2  YOLOX preproc (int() resize, top-left pad) + TrainTransform (boxes *= r):
    content box = box * floor(w0 r)/w0 (per axis), label box = box * r.
Probe 3  Ultralytics load_image (ceil per-axis resize) + LetterBox (round pad) vs an external LetterBox-style
    mapping (round size, uniform r, int pad round(dw-0.1)) applied to original coordinates (the CCAD adapter).
CPU only. Outputs CSV/JSON in e2_probes_stratified/.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, math, sys, time
import numpy as np, pandas as pd

ROOT = "/deepet/police_ai_video/experiments/ccad_yolo26n_public_coco/yolo_dataset_v1"
OUT = "/deepet/police_ai_video/experiments/kais_rev_20261207/e2_probes_stratified"
rng = np.random.default_rng(20261207)


def load(split):
    d = np.load(f"{ROOT}/labels/{split}.cache", allow_pickle=True).item()
    ims = []
    for l in d["labels"]:
        h0, w0 = l["shape"]
        b = np.asarray(l["bboxes"], float).reshape(-1, 4)
        xyxy = np.stack([(b[:, 0] - b[:, 2] / 2) * w0, (b[:, 1] - b[:, 3] / 2) * h0,
                         (b[:, 0] + b[:, 2] / 2) * w0, (b[:, 1] + b[:, 3] / 2) * h0], 1) if len(b) else np.zeros((0, 4))
        ims.append(dict(f=os.path.basename(l["im_file"]), w0=int(w0), h0=int(h0), box=xyxy, cls=np.asarray(l["cls"]).ravel()))
    return ims


def iou(a, b):
    lt = np.maximum(a[:, :2], b[:, :2]); rb = np.minimum(a[:, 2:], b[:, 2:])
    wh = np.clip(rb - lt, 0, None); inter = wh[:, 0] * wh[:, 1]
    A = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); B = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(A + B - inter, 1e-12)


def q(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return dict(n=0)
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), p95=float(np.percentile(x, 95)),
                max=float(x.max()), min=float(x.min()))


# ---------------------------------------------------------------- FGD
def mmdet_resize(w0, h0, scale=(1333, 800)):
    # mmcv.rescale_size / imrescale with keep_ratio: scale_factor = min(max_long/long, max_short/short); new = int(w*sf+0.5)
    long_, short_ = max(scale), min(scale)
    sf = min(long_ / max(h0, w0), short_ / min(h0, w0))
    return int(w0 * sf + 0.5), int(h0 * sf + 0.5), sf


def fgd_masks(boxes, img_hw, feat_hw, stride, offset=(0.0, 0.0)):
    """Return (stock Mask_fg, corrected Mask_fg) on the feature grid. boxes in padded-canvas pixels."""
    H, W = feat_hw
    ih, iw = img_hw
    st = np.zeros((H, W)); co = np.zeros((H, W))
    for which, M in (("stock", st), ("corr", co)):
        if which == "stock":
            nb = np.stack([boxes[:, 0] / iw * W, boxes[:, 1] / ih * H, boxes[:, 2] / iw * W, boxes[:, 3] / ih * H], 1)
        else:
            nb = boxes / stride
        wmin = np.floor(nb[:, 0]).astype(int); wmax = np.ceil(nb[:, 2]).astype(int)
        hmin = np.floor(nb[:, 1]).astype(int); hmax = np.ceil(nb[:, 3]).astype(int)
        area = 1.0 / (hmax + 1 - hmin) / (wmax + 1 - wmin)
        for j in range(len(nb)):
            sl = M[max(hmin[j], 0):hmax[j] + 1, max(wmin[j], 0):wmax[j] + 1]
            np.maximum(sl, area[j], out=sl)
    return st, co


def fgd_scenario(ims, scenario, strides=(8, 16, 32), bs=None, canvas=None, centred=False):
    """Yield per-image records for one scenario."""
    # 1) resized shapes and boxes in resized frame
    R = []
    for im in ims:
        if canvas is None:
            nw, nh, sf = mmdet_resize(im["w0"], im["h0"])
            sx = nw / im["w0"]; sy = nh / im["h0"]  # mmdet scales boxes by w_scale,h_scale = new/old per axis
            off = (0.0, 0.0)
        else:
            r = min(canvas / im["w0"], canvas / im["h0"])
            nw, nh = round(im["w0"] * r), round(im["h0"] * r)
            sx = sy = r
            off = ((round((canvas - nw) / 2 - 0.1), round((canvas - nh) / 2 - 0.1)) if centred else (0, 0))
        b = im["box"].copy()
        if len(b):
            b[:, [0, 2]] = b[:, [0, 2]] * sx + off[0]; b[:, [1, 3]] = b[:, [1, 3]] * sy + off[1]
        R.append(dict(f=im["f"], nw=nw, nh=nh, box=b, off=off))
    # 2) pad shapes
    if canvas is not None:
        for r in R:
            r["pw"] = r["ph"] = canvas
    elif bs is None:
        for r in R:
            r["pw"], r["ph"] = int(math.ceil(r["nw"] / 32) * 32), int(math.ceil(r["nh"] / 32) * 32)
    else:  # mmdet GroupSampler: groups by flag (w/h > 1), shuffled within group, chunked into batches
        flag = np.array([1 if r["nw"] / r["nh"] > 1 else 0 for r in R])
        for g in (0, 1):
            idx = np.where(flag == g)[0]; idx = idx[rng.permutation(len(idx))]
            for s in range(0, len(idx), bs):
                ch = idx[s:s + bs]
                pw = int(math.ceil(max(R[i]["nw"] for i in ch) / 32) * 32); ph = int(math.ceil(max(R[i]["nh"] for i in ch) / 32) * 32)
                for i in ch:
                    R[i]["pw"], R[i]["ph"] = pw, ph
    recs = []
    for r in R:
        nbx = len(r["box"])
        # FGD img_shape = unpadded resized shape (for letterbox canvases, img_shape = resized content shape)
        ih, iw = r["nh"], r["nw"]
        padded = (r["pw"] != iw) or (r["ph"] != ih)
        for st in strides:
            H, W = r["ph"] // st, r["pw"] // st
            rec = dict(scenario=scenario, f=r["f"], stride=st, n_boxes=nbx, padded=int(padded), img_w=iw, img_h=ih,
                       pad_w=r["pw"], pad_h=r["ph"])
            if nbx:
                b = r["box"]
                stock_px = np.stack([b[:, 0] / iw * W * st, b[:, 1] / ih * H * st, b[:, 2] / iw * W * st, b[:, 3] / ih * H * st], 1)
                shift = np.abs(stock_px - b)  # per edge, input pixels
                Ms, Mc = fgd_masks(b, (ih, iw), (H, W), st)
                fs, fc = Ms > 0, Mc > 0
                inter = (fs & fc).sum(); uni = (fs | fc).sum()
                pad_mask = np.zeros((H, W), bool)
                # padding region on the feature grid: cells whose centre lies outside the content rectangle
                ys = (np.arange(H) + 0.5) * st; xs = (np.arange(W) + 0.5) * st
                ox, oy = r["off"]
                pad_mask = ~(((ys >= oy) & (ys < oy + ih))[:, None] & ((xs >= ox) & (xs < ox + iw))[None, :])
                mass = Ms.sum()
                # per-box integer mask comparison
                nb_s = stock_px / st; nb_c = b / st
                ks = np.stack([np.floor(nb_s[:, 0]), np.floor(nb_s[:, 1]), np.ceil(nb_s[:, 2]), np.ceil(nb_s[:, 3])], 1)
                kc = np.stack([np.floor(nb_c[:, 0]), np.floor(nb_c[:, 1]), np.ceil(nb_c[:, 2]), np.ceil(nb_c[:, 3])], 1)
                box_aff = (ks != kc).any(1)
                bi = iou(ks + np.array([0, 0, 1, 1]), kc + np.array([0, 0, 1, 1]))
                rec.update(edge_shift_px_max=float(shift.max()), edge_shift_px_mean=float(shift.mean()),
                           edge_shift_cells_max=float(shift.max() / st), n_boxes_affected=int(box_aff.sum()),
                           box_cell_iou_min=float(bi.min()), box_cell_iou_mean=float(bi.mean()),
                           img_affected=int(box_aff.any()), fg_mask_iou=float(inter / uni) if uni else 1.0,
                           spill_mass_frac=float(Ms[~fc].sum() / mass) if mass else 0.0,
                           spill_to_padding_frac=float(Ms[pad_mask].sum() / mass) if mass else 0.0,
                           shift_list=shift.max(1).tolist(), boxcell_iou_list=bi.tolist())
            recs.append(rec)
    return recs


def summarize_fgd(recs):
    df = pd.DataFrame(recs)
    out = []
    for (sc, st), g in df.groupby(["scenario", "stride"], sort=False):
        gb = g[g.n_boxes > 0]
        shifts = np.concatenate([np.array(x) for x in gb.shift_list]) if len(gb) else np.zeros(0)
        bious = np.concatenate([np.array(x) for x in gb.boxcell_iou_list]) if len(gb) else np.zeros(0)
        aff = gb[gb.img_affected == 1]
        out.append(dict(scenario=sc, stride=st, images=len(g), images_with_boxes=len(gb), boxes=int(gb.n_boxes.sum()),
                        images_padded_pct=100 * g.padded.mean(),
                        images_affected_pct=100 * gb.img_affected.mean() if len(gb) else 0,
                        boxes_affected_pct=100 * gb.n_boxes_affected.sum() / max(gb.n_boxes.sum(), 1),
                        box_max_edge_shift_px=q(shifts), box_max_edge_shift_cells=q(shifts / st),
                        box_cell_iou=q(bious),
                        fg_mask_iou_all=q(gb.fg_mask_iou), fg_mask_iou_affected=q(aff.fg_mask_iou),
                        spill_mass_frac_all=q(gb.spill_mass_frac), spill_mass_frac_affected=q(aff.spill_mass_frac),
                        spill_to_padding_frac_all=q(gb.spill_to_padding_frac)))
    return out


# ---------------------------------------------------------------- YOLOX / Ultralytics
def yolox_probe(ims, S):
    sh, ious = [], []
    for im in ims:
        if not len(im["box"]):
            continue
        r = min(S / im["h0"], S / im["w0"])
        cw, ch = int(im["w0"] * r), int(im["h0"] * r)
        content = im["box"] * np.array([cw / im["w0"], ch / im["h0"], cw / im["w0"], ch / im["h0"]])
        label = im["box"] * r
        sh.append(np.abs(label - content).max(1)); ious.append(iou(label, content))
    return np.concatenate(sh), np.concatenate(ious)


def ultra_probe(ims, S):
    sh, ious, aff = [], [], []
    for im in ims:
        if not len(im["box"]):
            continue
        w0, h0 = im["w0"], im["h0"]
        r = S / max(h0, w0)
        w, h = min(math.ceil(w0 * r), S), min(math.ceil(h0 * r), S)
        r2 = min(S / h, S / w); nw, nh = round(w * r2), round(h * r2)
        left, top = round((S - nw) / 2 - 0.1), round((S - nh) / 2 - 0.1)
        lib = im["box"] * np.array([w / w0 * r2, h / h0 * r2] * 2) + np.array([left, top, left, top])
        ra = min(S / w0, S / h0); aw, ah = round(w0 * ra), round(h0 * ra)
        px, py = int(round((S - aw) / 2 - 0.1)), int(round((S - ah) / 2 - 0.1))
        ext = im["box"] * ra + np.array([px, py, px, py])
        sh.append(np.abs(lib - ext).max(1)); ious.append(iou(lib, ext))
        aff.append(np.full(len(im["box"]), (math.ceil(min(w0, h0) * r) != round(min(w0, h0) * r))))
    return np.concatenate(sh), np.concatenate(ious), np.concatenate(aff)


def main():
    t0 = time.time()
    val = load("val"); tr = load("train")
    allims = val + tr
    meta = dict(val_images=len(val), val_boxes=int(sum(len(i["box"]) for i in val)),
                ext_images=len(allims), ext_boxes=int(sum(len(i["box"]) for i in allims)))
    print(meta, flush=True)
    res = {"meta": meta, "fgd": {}, "yolox": [], "ultralytics": []}
    for setname, ims in (("val", val), ("train+val", allims)):
        recs = []
        recs += fgd_scenario(ims, "(i) single-image Pad(size_divisor=32), Resize(1333,800)")
        for bs in (8, 16):
            recs += fgd_scenario(ims, f"(ii) mmdet GroupSampler batch_size={bs}", bs=bs)
        for c in (960, 1024):
            recs += fgd_scenario(ims, f"(iii-a) square {c}x{c} top-left Pad", canvas=c)
            recs += fgd_scenario(ims, f"(iii-b) square {c}x{c} centred letterbox", canvas=c, centred=True)
        summ = summarize_fgd(recs)
        res["fgd"][setname] = summ
        flat = pd.DataFrame([{**{k: v for k, v in s.items() if not isinstance(v, dict)},
                              **{f"{k}_{kk}": vv for k, v in s.items() if isinstance(v, dict) for kk, vv in v.items()}} for s in summ])
        flat.to_csv(f"{OUT}/e2a_fgd_{setname.replace('+', '_')}.csv", index=False)
        print(setname, "FGD done %.0fs" % (time.time() - t0), flush=True)
        for S in (640, 800, 960, 1024, 1280):
            s1, i1 = yolox_probe(ims, S)
            s2, i2, a2 = ultra_probe(ims, S)
            for nm, s, i in (("YOLOX preproc+TrainTransform", s1, i1), ("Ultralytics load_image(ceil)+LetterBox vs LetterBox-style external map", s2, i2)):
                row = dict(set=setname, codebase=nm, canvas=S, boxes=len(s), boxes_drift_gt0_pct=100 * float((s > 1e-9).mean()),
                           edge_drift_px=q(s), box_iou=q(i), **{f"reject_pct_tau{t}": 100 * float((i < t).mean()) for t in (0.99, 0.995, 0.999)})
                if nm.startswith("Ultra"):
                    row["boxes_in_ceil_ne_round_images_pct"] = 100 * float(a2.mean())
                res["yolox" if nm.startswith("YOLOX") else "ultralytics"].append(row)
    rows = res["yolox"] + res["ultralytics"]
    pd.DataFrame([{**{k: v for k, v in r.items() if not isinstance(v, dict)},
                   **{f"{k}_{kk}": vv for k, v in r.items() if isinstance(v, dict) for kk, vv in v.items()}} for r in rows]
                 ).to_csv(f"{OUT}/e2a_yolox_ultralytics.csv", index=False)
    res["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(res, open(f"{OUT}/e2a_results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(res["fgd"]["val"], indent=0, default=float)[:6000])
    print(pd.read_csv(f"{OUT}/e2a_yolox_ultralytics.csv").to_string()[:6000])
    print("DONE", res["elapsed_s"])


if __name__ == "__main__":
    main()
