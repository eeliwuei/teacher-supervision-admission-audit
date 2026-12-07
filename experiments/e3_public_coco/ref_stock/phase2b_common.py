#!/usr/bin/env python3
"""Shared helpers for CCAD Phase 2B evaluator contract repair."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from ccad_core import (
    bbox_area,
    configured_final_classes,
    exp_dir,
    image_path_from_entry,
    iou_xyxy,
    label_path_for_image,
    load_config,
    md_table,
    parse_yolo_line,
    project_root,
    read_split,
    read_yaml,
    split_config_paths,
    video_id_from_path,
    write_json,
    write_report,
    write_yaml,
)


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            h.update(block)
    return h.hexdigest()


def run_capture(cmd: list[str], cwd: Path | None = None, timeout: int = 60) -> dict[str, Any]:
    try:
        p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, capture_output=True, timeout=timeout)
        return {
            "ok": p.returncode == 0,
            "returncode": p.returncode,
            "stdout": p.stdout.strip(),
            "stderr": p.stderr.strip(),
            "cmd": cmd,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "cmd": cmd}


def image_size(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as img:
            return img.size
    except Exception:
        return 1, 1


def split_images(cfg: dict[str, Any], split: str) -> list[Path]:
    root = project_root(cfg)
    split_path = split_config_paths(cfg).get(split)
    return [image_path_from_entry(root, row) for row in read_split(split_path) if split_path]


def load_yolo_gt(cfg: dict[str, Any], split: str, category_base: int = 1) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    final_classes = configured_final_classes(cfg)
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ann_id = 1
    seen: set[str] = set()
    for ip in split_images(cfg, split):
        if not ip.exists():
            continue
        image_id = ip.stem
        if image_id in seen:
            continue
        seen.add(image_id)
        width, height = image_size(ip)
        images.append({"id": image_id, "file_name": ip.name, "width": width, "height": height, "path": str(ip)})
        lp = label_path_for_image(ip)
        if not lp.exists():
            continue
        for raw in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            rec = parse_yolo_line(raw, width, height)
            if not rec:
                continue
            cid0 = int(rec["class_id"])
            if cid0 not in final_classes:
                continue
            x1, y1, x2, y2 = [float(x) for x in rec["bbox_xyxy"]]
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            row = {
                "id": ann_id,
                "image_id": image_id,
                "category_id": cid0 + category_base,
                "category_id0": cid0,
                "bbox": [x1, y1, bw, bh],
                "bbox_xyxy": [x1, y1, x2, y2],
                "area": bw * bh,
                "iscrowd": 0,
            }
            annotations.append({k: v for k, v in row.items() if k not in {"bbox_xyxy", "category_id0"}})
            by_image[image_id].append(row)
            ann_id += 1
    return images, annotations, by_image


def write_split_gt_coco(cfg: dict[str, Any], split: str, out_path: Path, category_base: int = 1) -> dict[str, Any]:
    final_classes = configured_final_classes(cfg)
    images, annotations, _ = load_yolo_gt(cfg, split, category_base=category_base)
    image_id_map = {str(row["id"]): idx + 1 for idx, row in enumerate(images)}
    coco_images = []
    for row in images:
        coco_images.append({
            "id": image_id_map[str(row["id"])],
            "original_id": str(row["id"]),
            "file_name": row["file_name"],
            "width": row["width"],
            "height": row["height"],
        })
    coco_annotations = []
    for ann in annotations:
        row = dict(ann)
        row["original_image_id"] = str(row["image_id"])
        row["image_id"] = image_id_map[str(row["image_id"])]
        coco_annotations.append(row)
    payload = {
        "info": {"description": f"CCAD {split} GT for unified COCO evaluation"},
        "licenses": [],
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": cid + category_base, "name": name} for cid, name in sorted(final_classes.items())],
    }
    write_json(out_path, payload)
    write_json(out_path.with_suffix(".image_id_map.json"), image_id_map)
    return {"images": len(images), "annotations": len(annotations), "path": str(out_path), "image_id_map": image_id_map}


def normalize_prediction_rows(
    pred_json: Path,
    final_category_ids: set[int],
    category_id_base: str = "auto",
    score_threshold: float = 0.0,
    image_id_map: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    raw = json.loads(pred_json.read_text(encoding="utf-8"))
    rows = raw.get("annotations", raw.get("predictions", raw.get("detections", []))) if isinstance(raw, dict) else raw
    cat_values = []
    for row in rows:
        if "category_id" in row:
            try:
                cat_values.append(int(row["category_id"]))
            except Exception:
                pass
    if category_id_base == "auto":
        shift = 1 if cat_values and min(cat_values) == 0 else 0
    else:
        shift = 1 if int(category_id_base) == 0 else 0
    out: list[dict[str, Any]] = []
    for row in rows:
        try:
            score = float(row.get("score", row.get("confidence", 1.0)))
            if score < score_threshold:
                continue
            cat = int(row["category_id"]) + shift
            if cat not in final_category_ids:
                continue
            bbox = [float(v) for v in row.get("bbox_xywh", row.get("bbox", []))]
            if len(bbox) != 4:
                box_xyxy = [float(v) for v in row.get("bbox_xyxy", [])]
                if len(box_xyxy) == 4:
                    bbox = [box_xyxy[0], box_xyxy[1], box_xyxy[2] - box_xyxy[0], box_xyxy[3] - box_xyxy[1]]
                else:
                    continue
            if row.get("bbox_format") == "xyxy":
                bbox = [bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]]
            raw_image_id = str(row.get("image_id") or Path(str(row.get("image_path", row.get("file_name", "")))).stem)
            mapped_image_id: str | int = raw_image_id
            if image_id_map is not None:
                stem = Path(str(row.get("file_name", raw_image_id))).stem
                if raw_image_id in image_id_map:
                    mapped_image_id = image_id_map[raw_image_id]
                elif stem in image_id_map:
                    mapped_image_id = image_id_map[stem]
                else:
                    continue
            out.append({
                "image_id": mapped_image_id,
                "category_id": cat,
                "bbox": [round(float(bbox[0]), 6), round(float(bbox[1]), 6), round(max(0.0, float(bbox[2])), 6), round(max(0.0, float(bbox[3])), 6)],
                "score": score,
            })
        except Exception:
            continue
    return out


def xywh_to_xyxy(box: list[float]) -> list[float]:
    return [float(box[0]), float(box[1]), float(box[0]) + float(box[2]), float(box[1]) + float(box[3])]


def evaluate_coco(gt_json: Path, pred_json: Path, cat_ids: list[int]) -> dict[str, Any]:
    method = None
    try:
        from contextlib import redirect_stdout
        from io import StringIO
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        method = "pycocotools"
        stream = StringIO()
        with redirect_stdout(stream):
            coco_gt = COCO(str(gt_json))
            coco_dt = coco_gt.loadRes(str(pred_json))
            ev = COCOeval(coco_gt, coco_dt, "bbox")
            ev.params.catIds = cat_ids
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
    except Exception as pycoco_exc:
        try:
            from contextlib import redirect_stdout
            from io import StringIO
            from faster_coco_eval import COCO, COCOeval_faster

            method = "faster-coco-eval"
            stream = StringIO()
            with redirect_stdout(stream):
                coco_gt = COCO(str(gt_json))
                coco_dt = coco_gt.loadRes(str(pred_json))
                ev = COCOeval_faster(coco_gt, coco_dt, "bbox")
                ev.params.catIds = cat_ids
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
        except Exception as fast_exc:
            return {
                "status": "failed",
                "pycocotools_error": str(pycoco_exc),
                "faster_coco_eval_error": str(fast_exc),
            }
    stats = [float(x) for x in list(getattr(ev, "stats", []))]
    metric = {
        "status": "completed",
        "method": method,
        "mAP50-95": stats[0] if len(stats) > 0 else None,
        "mAP50": stats[1] if len(stats) > 1 else None,
        "mAP75": stats[2] if len(stats) > 2 else None,
        "AP_small": stats[3] if len(stats) > 3 else None,
        "AP_medium": stats[4] if len(stats) > 4 else None,
        "AP_large": stats[5] if len(stats) > 5 else None,
        "AR100": stats[8] if len(stats) > 8 else None,
        "stdout": stream.getvalue(),
    }
    try:
        precision = ev.eval["precision"]  # T, R, K, A, M
        recall = ev.eval["recall"]  # T, K, A, M
        per_class: list[dict[str, Any]] = []
        for idx, cat_id in enumerate(cat_ids):
            p = precision[:, :, idx, 0, -1]
            p = p[p > -1]
            r = recall[:, idx, 0, -1]
            r = r[r > -1]
            p50 = precision[0, :, idx, 0, -1]
            p50 = p50[p50 > -1]
            per_class.append({
                "category_id": cat_id,
                "AP50-95": float(p.mean()) if p.size else None,
                "AP50": float(p50.mean()) if p50.size else None,
                "AR50-95": float(r.mean()) if r.size else None,
            })
        metric["per_class"] = per_class
    except Exception:
        metric["per_class"] = []
    return metric


def make_oracle_predictions(gt_json: Path, out_json: Path) -> dict[str, Any]:
    gt = json.loads(gt_json.read_text(encoding="utf-8"))
    preds = []
    for ann in gt.get("annotations", []):
        preds.append({
            "image_id": ann["image_id"],
            "category_id": ann["category_id"],
            "bbox": ann["bbox"],
            "score": 1.0,
        })
    write_json(out_json, preds)
    return {"predictions": len(preds), "path": str(out_json)}


def greedy_match(
    gt_by_image: dict[str, list[dict[str, Any]]],
    preds: list[dict[str, Any]],
    iou_thr: float = 0.5,
    class_aware: bool = True,
) -> dict[str, Any]:
    matched_gt: set[tuple[str, int]] = set()
    tp = fp = 0
    matches: list[dict[str, Any]] = []
    preds_sorted = sorted(preds, key=lambda r: float(r.get("score", 0.0)), reverse=True)
    for pi, pred in enumerate(preds_sorted):
        iid = str(pred["image_id"])
        pcat = int(pred["category_id"])
        pbox = xywh_to_xyxy([float(v) for v in pred["bbox"]])
        best = (0.0, -1, None)
        for gi, gt in enumerate(gt_by_image.get(iid, [])):
            if (iid, gi) in matched_gt:
                continue
            if class_aware and int(gt["category_id"]) != pcat:
                continue
            score_iou = iou_xyxy(pbox, gt["bbox_xyxy"])
            if score_iou > best[0]:
                best = (score_iou, gi, gt)
        if best[0] >= iou_thr and best[1] >= 0:
            tp += 1
            matched_gt.add((iid, best[1]))
            matches.append({"pred_index": pi, "image_id": iid, "category_id": pcat, "iou": best[0], "score": float(pred.get("score", 0.0))})
        else:
            fp += 1
    total_gt = sum(len(v) for v in gt_by_image.values())
    fn = max(0, total_gt - tp)
    return {"tp": tp, "fp": fp, "fn": fn, "total_gt": total_gt, "recall": tp / total_gt if total_gt else None, "precision": tp / (tp + fp) if tp + fp else None, "matches": matches}


def pr_curve_by_class(gt_by_image: dict[str, list[dict[str, Any]]], preds: list[dict[str, Any]], cat_ids: list[int], iou_thr: float = 0.5) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for cat in cat_ids:
        cat_gt = {iid: [g for g in rows if int(g["category_id"]) == cat] for iid, rows in gt_by_image.items()}
        cat_preds = [p for p in preds if int(p["category_id"]) == cat]
        total = sum(len(v) for v in cat_gt.values())
        matched: set[tuple[str, int]] = set()
        tp = fp = 0
        points = []
        for pred in sorted(cat_preds, key=lambda r: float(r.get("score", 0.0)), reverse=True):
            iid = str(pred["image_id"])
            pbox = xywh_to_xyxy([float(v) for v in pred["bbox"]])
            best = (0.0, -1)
            for gi, gt in enumerate(cat_gt.get(iid, [])):
                if (iid, gi) in matched:
                    continue
                score_iou = iou_xyxy(pbox, gt["bbox_xyxy"])
                if score_iou > best[0]:
                    best = (score_iou, gi)
            if best[0] >= iou_thr and best[1] >= 0:
                tp += 1
                matched.add((iid, best[1]))
            else:
                fp += 1
            precision = tp / max(1, tp + fp)
            recall = tp / total if total else 0.0
            points.append({"score": float(pred.get("score", 0.0)), "precision": precision, "recall": recall, "tp": tp, "fp": fp})
        r_at_p90 = max([p["recall"] for p in points if p["precision"] >= 0.90] or [0.0])
        out[cat] = {"gt": total, "pred": len(cat_preds), "R@P90": r_at_p90, "curve": points}
    return out


def read_metrics_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def coco_category_ids(cfg: dict[str, Any]) -> list[int]:
    return [cid + 1 for cid in sorted(configured_final_classes(cfg))]


def class_name_for_coco_id(cfg: dict[str, Any], cat_id: int) -> str:
    return configured_final_classes(cfg).get(cat_id - 1, f"cat_{cat_id}")


def hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def dhash(path: Path, hash_size: int = 8) -> int | None:
    try:
        with Image.open(path) as img:
            img = img.convert("L").resize((hash_size + 1, hash_size))
            pixels = list(img.getdata())
        bits = 0
        for row in range(hash_size):
            for col in range(hash_size):
                bits <<= 1
                left = pixels[row * (hash_size + 1) + col]
                right = pixels[row * (hash_size + 1) + col + 1]
                bits |= 1 if left > right else 0
        return bits
    except Exception:
        return None


def report_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    return md_table(headers, rows)
