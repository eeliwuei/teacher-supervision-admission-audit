"""E1 shared helpers: load real-batch dump + E1 bank rows, geometry transforms, oracle pairing.

Geometry (imgsz S=960):
  adapter (stock, tools/ccad/ccad_dataset_adapter.py): r=min(S/w0,S/h0); new=round(w0 r),round(h0 r);
      pad=int(round((S-new)/2-0.1)) [IntPad] or (S-new)/2 [FloatPad, .prefix_float_pad_bak]; x=x0*r+pad.
  library (ultralytics 8.4.24 BaseDataset.load_image + LetterBox): r=S/max(h0,w0);
      w=min(ceil(w0 r),S), h=min(ceil(h0 r),S); labels normalized by (w0,h0) and denormalised by (w,h)
      (per-axis scale w/w0, h/h0); LetterBox r2=min(S/h,S/w), new=round(w r2),round(h r2),
      left=round((S-new_w)/2-0.1), top=round((S-new_h)/2-0.1).
"""
from __future__ import annotations
import json, math, os, pickle, sys
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = "/deepet/police_ai_video"
sys.path.insert(0, ROOT + "/tools/ccad")
OUT = ROOT + "/experiments/kais_rev_20261207_cnrfix/e1_baselines"
S = 960.0
BANKS = {
    "weapon": ROOT + "/experiments/ccad_yolo26n/label_banks/evidence/selected_best_stg1_v2/evidence_bank.jsonl",
    "public": ROOT + "/experiments/ccad_yolo26n_public_coco/evidence/coco_lpccad_handheld_v1/evidence_bank.jsonl",
}
CLASSES = {"weapon": ["knife", "gun", "stick"], "public": ["knife", "baseball_bat", "scissors"]}


def stem_aliases(value):
    stem = os.path.splitext(os.path.basename(str(value)))[0]
    al = {stem}
    parts = stem.rsplit("_", 2)
    if len(parts) == 3 and parts[-1] == parts[-2]:
        al.add("_".join(parts[:2]))
    return al


def load_bank(ds):
    """Same filter + aliasing as CCADEvidenceIndex. Returns rows (with line no) and by_stem index."""
    rows, by_stem = [], defaultdict(list)
    with open(BANKS[ds], encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            if '"E1_matched_refinement"' not in line:
                continue
            r = json.loads(line)
            if r.get("evidence_type") != "E1_matched_refinement":
                continue
            if not r.get("box_kd_allowed", r.get("e1_box_eligible", False)):
                continue
            r["_line"] = ln
            r["_idx"] = len(rows)
            rows.append(r)
            keys = set(stem_aliases(r["image_id"]))
            for k in ("image_path", "image_path_resolved"):
                if r.get(k):
                    keys |= stem_aliases(r[k])
            for k in keys:
                by_stem[k].append(r)
    return rows, by_stem


def load_dump(ds, seed=42):
    with open(f"{OUT}/runtime_dump_{ds}_seed{seed}.pkl", "rb") as f:
        return pickle.load(f)


# ---------------- transforms: original xyxy -> 960 abs xyxy ----------------
def adapter_xyxy(box, w0, h0, float_pad=False):
    r = min(S / max(w0, 1.0), S / max(h0, 1.0))
    nw, nh = round(w0 * r), round(h0 * r)
    if float_pad:
        px, py = (S - nw) / 2.0, (S - nh) / 2.0
    else:
        px, py = float(int(round((S - nw) / 2.0 - 0.1))), float(int(round((S - nh) / 2.0 - 0.1)))
    x1, y1, x2, y2 = box
    return np.array([x1 * r + px, y1 * r + py, x2 * r + px, y2 * r + py])


def library_geom(w0, h0):
    r = S / max(h0, w0)
    w, h = min(math.ceil(w0 * r), int(S)), min(math.ceil(h0 * r), int(S))
    r2 = min(S / h, S / w)
    nw, nh = round(w * r2), round(h * r2)
    dw, dh = (S - nw) / 2, (S - nh) / 2
    left, top = round(dw - 0.1), round(dh - 0.1)
    return dict(w=w, h=h, r2=r2, nw=nw, nh=nh, left=left, top=top, dw=dw, dh=dh,
                sx=(w / w0) * r2, sy=(h / h0) * r2)


def library_xyxy(box, w0, h0, float_pad=False):
    g = library_geom(w0, h0)
    px, py = (g["dw"], g["dh"]) if float_pad else (g["left"], g["top"])
    x1, y1, x2, y2 = box
    return np.array([x1 * g["sx"] + px, y1 * g["sy"] + py, x2 * g["sx"] + px, y2 * g["sy"] + py])


def hybrid_xyxy(box, w0, h0, scale="adapter", pad="library"):
    """Counterfactual: mix scale model and pad model (root-cause decomposition)."""
    r = min(S / w0, S / h0)
    g = library_geom(w0, h0)
    if scale == "adapter":
        sx = sy = r
    else:
        sx, sy = g["sx"], g["sy"]
    if pad == "library":
        px, py = g["left"], g["top"]
    else:
        nw, nh = round(w0 * r), round(h0 * r)
        px, py = float(int(round((S - nw) / 2.0 - 0.1))), float(int(round((S - nh) / 2.0 - 0.1)))
    x1, y1, x2, y2 = box
    return np.array([x1 * sx + px, y1 * sy + py, x2 * sx + px, y2 * sy + py])


def xywhn_to_xyxy(b):
    cx, cy, w, h = b
    return np.array([(cx - w / 2) * S, (cy - h / 2) * S, (cx + w / 2) * S, (cy + h / 2) * S])


def iou_xyxy(a, b):
    lt = np.maximum(a[..., :2], b[..., :2]); rb = np.minimum(a[..., 2:], b[..., 2:])
    wh = np.clip(rb - lt, 0, None); inter = wh[..., 0] * wh[..., 1]
    aa = np.clip(a[..., 2] - a[..., 0], 0, None) * np.clip(a[..., 3] - a[..., 1], 0, None)
    bb = np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)
    return inter / np.maximum(aa + bb - inter, 1e-7)


def build_units(ds, dump, by_stem):
    """One 'unit' per (image occurrence) with its batch labels and evidence rows.

    Returns list of dicts: im_file, w0,h0, labels (L x 5: cls, x1..y2 abs 960), rows (bank rows),
    gate (local label idx -> (matched_gt_id, query_id)) from the REAL runtime gate.
    """
    units = []
    for im in dump["images"]:
        rows = by_stem.get(os.path.splitext(os.path.basename(im["im_file"]))[0], [])
        if not rows and not im["gate"]:
            continue
        h0, w0 = im["ori_hw"]
        labs = np.array([[l[0]] + list(xywhn_to_xyxy(l[1:])) for l in im["labels"]], dtype=np.float64).reshape(-1, 5)
        units.append(dict(im_file=im["im_file"], w0=float(w0), h0=float(h0), labels=labs, rows=rows,
                          gate=im["gate"], pad_lt=im["pad_lt"], lb_in_hw=im["lb_in_hw"], batch_i=im["batch_i"]))
    return units


def oracle_pairs(units):
    """Oracle: per image & class, Hungarian on 1-IoU between library-exact mapped matched_gt_bbox and batch labels."""
    oracle, oiou = {}, {}
    for u in units:
        for c in set(int(r["matched_gt_class_id"]) for r in u["rows"]):
            rr = [r for r in u["rows"] if int(r["matched_gt_class_id"]) == c]
            li = [i for i in range(len(u["labels"])) if int(u["labels"][i, 0]) == c]
            if not li:
                continue
            M = np.array([[iou_xyxy(library_xyxy(r["matched_gt_bbox"], u["w0"], u["h0"]), u["labels"][j, 1:]) for j in li] for r in rr])
            ri, cj = linear_sum_assignment(1 - M)
            for a, b in zip(ri, cj):
                oracle[rr[a]["_idx"]] = (u["im_file"], li[b])
                oiou[rr[a]["_idx"]] = float(M[a, b])
    return oracle, oiou
