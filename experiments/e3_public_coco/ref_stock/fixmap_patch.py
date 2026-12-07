"""Corrected evidence-box mapping for the KAIS v4 mapping ablation.

Does NOT modify tools/ccad/ccad_dataset_adapter.py. It replaces, in memory only, the adapter's
xyxy_to_xywh_norm with a version that follows the resize arithmetic of Ultralytics 8.4.24:
BaseDataset.load_image resizes the long side to imgsz with math.ceil on each axis (so the two axes get
slightly different scales), and LetterBox then pads with int(round(d/2 - 0.1)).
The stock adapter assumes one uniform scale and round().
"""
import math


def xyxy_to_xywh_norm_fixmap(box, ori_shape, out_shape, flip_lr=False):
    h0, w0 = int(ori_shape[0]), int(ori_shape[1])
    h, w = float(out_shape[0]), float(out_shape[1])
    imgsz = int(max(out_shape[0], out_shape[1]))
    r = imgsz / max(h0, w0)  # same expression as BaseDataset.load_image
    if r != 1:
        new_w, new_h = min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz)
    else:
        new_w, new_h = w0, h0
    sx, sy = new_w / max(w0, 1), new_h / max(h0, 1)
    pad_x = float(int(round((w - new_w) / 2.0 - 0.1)))
    pad_y = float(int(round((h - new_h) / 2.0 - 0.1)))
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = x1 * sx + pad_x
    x2 = x2 * sx + pad_x
    y1 = y1 * sy + pad_y
    y2 = y2 * sy + pad_y
    if flip_lr:
        x1, x2 = w - x2, w - x1
    cx, cy = (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h
    bw, bh = (x2 - x1) / w, (y2 - y1) / h
    return [cx, cy, bw, bh]


def apply():
    import ccad_dataset_adapter as A
    A._xyxy_to_xywh_norm_stock = A.xyxy_to_xywh_norm
    A.xyxy_to_xywh_norm = xyxy_to_xywh_norm_fixmap
    print("[fixmap] ccad_dataset_adapter.xyxy_to_xywh_norm replaced by ceil/per-axis mapping (in memory only)", flush=True)
