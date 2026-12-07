#!/usr/bin/env python3
"""E3 run-time gate audit (CPU only, no model, no GPU).

Iterates the real Ultralytics training dataloader of the curated set once (same augmentation overrides as the
trainer; no geometric augmentation is enabled, so box geometry is identical in every epoch) and, for each of the
three mappings (stock = round+int-pad, legacy = round+float-pad, fix = ceil per axis + int-pad), records for every
E1 evidence row whether the IoU >= 0.999 gate admits it and the gate IoU itself.

Cross-check: for each mapping the admitted set is compared with what the unmodified stock
build_batch_teacher_targets returns when its xyxy_to_xywh_norm is swapped in memory.
Outputs: audit/gate_audit_rows.csv, audit/gate_audit_summary.json
"""
import csv, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as K

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(K.E3, "ultra_cfg"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only
import torch
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
import ccad_dataset_adapter as A

THR = 0.999
AUG = dict(mosaic=0, close_mosaic=0, mixup=0, copy_paste=0, cutmix=0, degrees=0, translate=0, scale=0, shear=0,
           perspective=0, fliplr=0, flipud=0, erasing=0, multi_scale=0)


def audit_labels(batch, evidence, mapfn):
    """Replica of the stock matching loop that also returns the gate IoU. One record per human label."""
    out = []
    used = set()
    bidx = batch["batch_idx"].long()
    cls = batch["cls"].view(-1).long()
    bboxes = batch["bboxes"].float()
    for i in range(int(cls.shape[0])):
        bi = int(bidx[i])
        im_file, ori, rs = batch["im_file"][bi], batch["ori_shape"][bi], batch["resized_shape"][bi]
        cands = [r for r in evidence.for_image(im_file) if int(r.get("matched_gt_class_id", -1)) == int(cls[i])]
        best = (0.0, None)
        for r in cands:
            if K.key_of(r) in used:
                continue
            tg = torch.tensor(mapfn(r["matched_gt_bbox"], ori, rs), dtype=torch.float32).unsqueeze(0)
            iou = float(A.xywh_iou(bboxes[i].unsqueeze(0), tg)[0])
            if iou > best[0]:
                best = (iou, r)
        adm = best[1] is not None and best[0] >= THR
        if adm:
            used.add(K.key_of(best[1]))
        out.append({"stem": Path(im_file).stem, "has_cand": bool(cands), "key": K.key_of(best[1]) if best[1] is not None else None,
                    "iou": best[0], "admitted": adm})
    return out


def main():
    out_dir = Path(K.E3) / "audit"
    out_dir.mkdir(exist_ok=True)
    cfg = get_cfg(overrides=dict(imgsz=K.IMGSZ, batch=32, workers=24, task="detect", mode="train", deterministic=True, seed=42, **AUG))
    data = check_det_dataset(K.DATA_YAML)
    ds = build_yolo_dataset(cfg, data["train"], 32, data, mode="train", rect=False, stride=32)
    dl = build_dataloader(ds, 32, 24, shuffle=False, rank=-1)
    ev = A.CCADEvidenceIndex(K.BANK)
    rows = {}
    for lst in ev.by_stem.values():
        for r in lst:
            rows[K.key_of(r)] = r
    meta = json.load(open(Path(K.E3) / "dataset/image_meta.json"))["train"]
    res = {k: {m: {"iou": None, "admitted": False} for m in K.MAPS} for k in rows}
    lab = {m: Counter() for m in K.MAPS}
    xcheck = {m: {"labels": 0, "has_box_stock_fn": 0, "has_box_replica": 0, "mismatch_batches": 0} for m in K.MAPS}
    shapes = Counter()
    n_img = 0
    for batch in dl:
        n_img += len(batch["im_file"])
        for rs in batch["resized_shape"]:
            shapes[tuple(int(x) for x in rs)] += 1
        for m, fn in K.MAPS.items():
            recs = audit_labels(batch, ev, fn)
            A.xyxy_to_xywh_norm = fn
            stock = A.build_batch_teacher_targets(batch, ev, torch.device("cpu"), THR)
            a_rep = sorted(f"{r['stem']}:{r['key'][1]}" for r in recs if r["admitted"])
            a_stk = sorted(f"{u.split(':')[0]}:{u.split(':')[2]}" for u in stock["gt_uid"] if not u.endswith((":unmatched", ":no_teacher")))
            xcheck[m]["labels"] += len(recs)
            xcheck[m]["has_box_replica"] += len(a_rep)
            xcheck[m]["has_box_stock_fn"] += len(a_stk)
            xcheck[m]["mismatch_batches"] += int(a_rep != a_stk)
            for r in recs:
                lab[m]["labels"] += 1
                lab[m]["no_teacher" if not r["has_cand"] else ("admitted" if r["admitted"] else "unmatched")] += 1
                if r["key"] is not None:
                    cur = res[r["key"]][m]
                    if cur["iou"] is None or r["iou"] > cur["iou"]:
                        cur["iou"] = r["iou"]
                    cur["admitted"] = cur["admitted"] or r["admitted"]
    fields = ["image_id", "query_id", "aspect_bin", "img_w", "img_h", "stock_geometry_differs", "class_id", "class_kd_allowed",
              "teacher_score_for_gt_class", "iou_to_gt"] + [f"{p}_{m}" for m in K.MAPS for p in ("gate_iou", "admitted")]
    with open(out_dir / "gate_audit_rows.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for k in sorted(rows):
            r, im = rows[k], meta[k[0]]
            d = {"image_id": k[0], "query_id": k[1], "aspect_bin": im["bin"], "img_w": im["w"], "img_h": im["h"],
                 "stock_geometry_differs": int(K.stock_geometry_differs(im["w"], im["h"])),
                 "class_id": int(r["matched_gt_class_id"]), "class_kd_allowed": int(bool(r.get("class_kd_allowed", False))),
                 "teacher_score_for_gt_class": r.get("teacher_score_for_gt_class"), "iou_to_gt": r.get("iou_to_gt")}
            for m in K.MAPS:
                d[f"gate_iou_{m}"] = res[k][m]["iou"]
                d[f"admitted_{m}"] = int(res[k][m]["admitted"])
            wr.writerow(d)
    summ = {"images_seen": n_img, "resized_shape_counts": {str(k): v for k, v in shapes.items()}, "e1_rows": len(rows),
            "threshold": THR, "label_level": {m: dict(lab[m]) for m in K.MAPS}, "crosscheck_vs_stock_function": xcheck, "by_mapping": {}}
    for m in K.MAPS:
        adm = [k for k in rows if res[k][m]["admitted"]]
        by_bin, tot_bin, by_geo, tot_geo, by_cls = Counter(), Counter(), Counter(), Counter(), Counter()
        for k in rows:
            im = meta[k[0]]
            g = "differs" if K.stock_geometry_differs(im["w"], im["h"]) else "same"
            tot_bin[im["bin"]] += 1
            tot_geo[g] += 1
            if res[k][m]["admitted"]:
                by_bin[im["bin"]] += 1
                by_geo[g] += 1
                by_cls[int(rows[k]["matched_gt_class_id"])] += 1
        ious = sorted(res[k][m]["iou"] for k in rows if res[k][m]["iou"] is not None and not res[k][m]["admitted"])
        summ["by_mapping"][m] = {
            "admitted_rows": len(adm), "admitted_fraction": len(adm) / len(rows),
            "admitted_cls_allowed": sum(bool(rows[k].get("class_kd_allowed", False)) for k in adm),
            "admitted_by_bin": {b: [by_bin[b], tot_bin[b]] for b in tot_bin},
            "admitted_by_stock_geometry": {g: [by_geo[g], tot_geo[g]] for g in tot_geo},
            "admitted_by_class": dict(by_cls),
            "rejected_gate_iou_quantiles": {q: ious[min(len(ious) - 1, int(q * len(ious)))] for q in (0.0, 0.01, 0.1, 0.5, 0.9, 1.0)} if ious else {},
        }
    (out_dir / "gate_audit_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
