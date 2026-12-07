#!/usr/bin/env python3
"""E3 unified evaluator. GPU 2 only.

For each checkpoint: Ultralytics val pass on the full 3,863-image val_holdout (imgsz 960, conf 0.001, max_det 300,
fp32) with save_json, then faster_coco_eval COCOeval on dataset/val_gt_coco.json:
overall, per class, per image-aspect bin (tall / square / wide), per bin x class, and the image-level slice where
the stock adapter's resize geometry differs from Ultralytics' (stock_geometry_differs).

Usage: CUDA_VISIBLE_DEVICES=2 python e3_eval.py --name <tag> --ckpt <path> [--name ... --ckpt ...]
"""
import argparse, json, os, sys
from contextlib import redirect_stdout
from io import StringIO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as K

K.gpu_guard()
import numpy as np
from ultralytics import YOLO
from faster_coco_eval import COCO, COCOeval_faster

GT = os.path.join(K.E3, "dataset/val_gt_coco.json")
NAMES = {1: "knife", 2: "baseball_bat", 3: "scissors"}


def coco_stats(gt, dt, img_ids=None):
    ev = COCOeval_faster(gt, dt, "bbox")
    if img_ids is not None:
        ev.params.imgIds = sorted(img_ids)
    with redirect_stdout(StringIO()):
        ev.evaluate(); ev.accumulate(); ev.summarize()
    s = [float(x) for x in ev.stats]
    out = {"mAP50-95": s[0], "mAP50": s[1], "mAP75": s[2], "AP_small": s[3], "AP_medium": s[4], "AP_large": s[5], "AR100": s[8]}
    prec = ev.eval["precision"]  # T, R, K, A, M
    for k, cid in enumerate(ev.params.catIds):
        p = prec[:, :, k, 0, -1]
        p50 = prec[0, :, k, 0, -1]
        out[f"AP50-95_{NAMES[cid]}"] = float(p[p > -1].mean()) if (p > -1).any() else None
        out[f"AP50_{NAMES[cid]}"] = float(p50[p50 > -1].mean()) if (p50 > -1).any() else None
    return out


def evaluate(name, ckpt, out_root, batch):
    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)
    pj = os.path.join(out_dir, "val", "predictions.json")
    K.assert_gpu2()
    if not os.path.exists(pj):
        YOLO(ckpt).val(data=K.DATA_YAML, split="val", imgsz=K.IMGSZ, batch=batch, conf=0.001, iou=0.7, max_det=300, half=False,
                       device=K.ULTRA_DEVICE, workers=8, save_json=True, plots=False, verbose=False, project=out_dir, name="val", exist_ok=True)
    gtj = json.load(open(GT))
    by_stem = {int(os.path.splitext(i["file_name"])[0]): i for i in gtj["images"]}
    preds = [{"image_id": by_stem[int(p["image_id"])]["id"], "category_id": int(p["category_id"]), "bbox": p["bbox"], "score": p["score"]}
             for p in json.load(open(pj))]
    assert all(p["category_id"] in NAMES for p in preds)
    json.dump(preds, open(os.path.join(out_dir, "predictions_coco.json"), "w"))
    with redirect_stdout(StringIO()):
        gt = COCO(GT)
        dt = gt.loadRes(preds) if preds else None
    res = {"name": name, "ckpt": ckpt, "n_pred": len(preds), "n_images": len(gtj["images"]), "n_gt": len(gtj["annotations"]),
           "evaluator": "faster_coco_eval COCOeval_faster bbox", "slices": {}}
    slices = {"overall": None}
    for b in ("tall", "square", "wide"):
        slices[b] = {i["id"] for i in gtj["images"] if i["aspect_bin"] == b}
    slices["stockgeom_differs"] = {i["id"] for i in gtj["images"] if K.stock_geometry_differs(i["width"], i["height"])}
    slices["stockgeom_same"] = {i["id"] for i in gtj["images"] if not K.stock_geometry_differs(i["width"], i["height"])}
    n_gt = {}
    for s, ids in slices.items():
        n_gt[s] = sum(1 for a in gtj["annotations"] if ids is None or a["image_id"] in ids)
        res["slices"][s] = coco_stats(gt, dt, ids) if dt is not None else {}
        res["slices"][s]["n_images"] = len(gtj["images"]) if ids is None else len(ids)
        res["slices"][s]["n_gt"] = n_gt[s]
    json.dump(res, open(os.path.join(out_dir, "metrics_e3.json"), "w"), indent=1)
    o = res["slices"]
    print(json.dumps({"name": name, "mAP50-95": o["overall"].get("mAP50-95"), "mAP50": o["overall"].get("mAP50"),
                      "tall": o["tall"].get("mAP50-95"), "square": o["square"].get("mAP50-95"), "wide": o["wide"].get("mAP50-95"),
                      "differs": o["stockgeom_differs"].get("mAP50-95")}), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", action="append", required=True)
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--out-root", default=os.path.join(K.E3, "eval"))
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    assert len(a.name) == len(a.ckpt)
    for n, c in zip(a.name, a.ckpt):
        evaluate(n, c, a.out_root, a.batch)


if __name__ == "__main__":
    main()
