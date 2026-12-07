#!/usr/bin/env python3
"""E3 shared constants, GPU guard, and the three evidence-box mappings.

The stock modules copied into this directory (see STOCK_COPIES.sha256) are never edited; every variant is an
in-memory replacement of a module attribute, in the same style as kais_v4/ablation_fixmap/{fixmap,mech}_patch.py.
"""
import math, os, subprocess, sys

E3 = "/deepet/police_ai_video/experiments/kais_rev_20261207/e3_public_coco"
CODE = os.path.join(E3, "code")
DATA_YAML = os.path.join(E3, "dataset/dataset.yaml")
BANK = "/deepet/police_ai_video/experiments/ccad_yolo26n_public_coco/evidence/coco_lpccad_handheld_v1/evidence_bank.jsonl"
BANK_SHA = "7b1fbabf669aeb7c6e633f9ec1f50c36ee21db626e716d6d28de118823f12cde"
MODEL = "/deepet/police_ai_video/yolo26n.pt"
# public_kd_hyperparameters_v1.yaml (gradient-ratio calibrated on the public bank; shared by all KD arms)
LAMBDA_BOX = 0.3614944055546806
LAMBDA_CLS = 0.3169531733254437
TEMPERATURE = 1.0
SEEDS = (42, 1337, 20260703)
IMGSZ = 960


GPU2_NAME = "NVIDIA A100 80GB PCIe"
ULTRA_DEVICE = "2"  # Ultralytics select_device() OVERWRITES CUDA_VISIBLE_DEVICES with its device argument.
#                     Passing 0 there re-points the process at physical GPU 0. Always pass ULTRA_DEVICE.


def gpu_guard():
    """Refuse to run unless this process is bound to physical GPU 2 (the 80 GB A100) and nothing else.

    1. CUDA_VISIBLE_DEVICES must be exactly "2" and nvidia-smi -i 2 must report the 80 GB A100.
    2. CUDA is initialised HERE, before Ultralytics is imported, so the visible-device set is frozen for the
       life of the process; a later change of the environment variable cannot move it to another card.
    3. The UUID of torch cuda:0 must equal the UUID nvidia-smi reports for index 2.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        sys.exit(f"REFUSED: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, must be exactly '2'")
    q = subprocess.run(["nvidia-smi", "-i", "2", "--query-gpu=name,uuid", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    name, uuid = [x.strip() for x in q.split(",")]
    if name != GPU2_NAME:
        sys.exit(f"REFUSED: nvidia-smi -i 2 reports {name!r}")
    os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(E3, "ultra_cfg"))
    import torch
    torch.cuda.init()
    torch.zeros(1, device="cuda:0")
    if torch.cuda.device_count() != 1:
        sys.exit(f"REFUSED: {torch.cuda.device_count()} CUDA devices visible")
    got = "GPU-" + str(torch.cuda.get_device_properties(0).uuid)
    if got != uuid:
        sys.exit(f"REFUSED: torch cuda:0 is {got}, physical GPU 2 is {uuid}")
    print(f"[gpu_guard] bound to physical GPU 2 ({name}, {uuid})", flush=True)


def assert_gpu2():
    import torch
    q = subprocess.run(["nvidia-smi", "-i", "2", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    assert torch.cuda.device_count() == 1 and "GPU-" + str(torch.cuda.get_device_properties(0).uuid) == q, "not on physical GPU 2"


def _finish(box, sx, sy, pad_x, pad_y, w, h, flip_lr):
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = x1 * sx + pad_x, x2 * sx + pad_x
    y1, y2 = y1 * sy + pad_y, y2 * sy + pad_y
    if flip_lr:
        x1, x2 = w - x2, w - x1
    return [(x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h, (x2 - x1) / w, (y2 - y1) / h]


def map_stock(box, ori_shape, out_shape, flip_lr=False):
    """Adapter Round + IntPad. Same arithmetic as the pinned stock adapter (sha caea921e...)."""
    h0, w0 = float(ori_shape[0]), float(ori_shape[1])
    h, w = float(out_shape[0]), float(out_shape[1])
    r = min(w / max(w0, 1.0), h / max(h0, 1.0))
    new_w, new_h = round(w0 * r), round(h0 * r)
    pad_x = float(int(round((w - new_w) / 2.0 - 0.1)))
    pad_y = float(int(round((h - new_h) / 2.0 - 0.1)))
    return _finish(box, r, r, pad_x, pad_y, w, h, flip_lr)


def map_legacy(box, ori_shape, out_shape, flip_lr=False):
    """Adapter Round + FloatPad. Same arithmetic as ccad_dataset_adapter.py.prefix_float_pad_bak."""
    h0, w0 = float(ori_shape[0]), float(ori_shape[1])
    h, w = float(out_shape[0]), float(out_shape[1])
    r = min(w / max(w0, 1.0), h / max(h0, 1.0))
    new_w, new_h = round(w0 * r), round(h0 * r)
    pad_x, pad_y = (w - new_w) / 2.0, (h - new_h) / 2.0
    return _finish(box, r, r, pad_x, pad_y, w, h, flip_lr)


def ultra_geometry(ori_shape, out_shape):
    """Resize + letterbox arithmetic of Ultralytics 8.4.24 (BaseDataset.load_image ceil per axis, LetterBox int pad)."""
    h0, w0 = int(ori_shape[0]), int(ori_shape[1])
    h, w = float(out_shape[0]), float(out_shape[1])
    imgsz = int(max(out_shape[0], out_shape[1]))
    r = imgsz / max(h0, w0)
    if r != 1:
        new_w, new_h = min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz)
    else:
        new_w, new_h = w0, h0
    pad_x = float(int(round((w - new_w) / 2.0 - 0.1)))
    pad_y = float(int(round((h - new_h) / 2.0 - 0.1)))
    return new_w, new_h, pad_x, pad_y


def map_fix(box, ori_shape, out_shape, flip_lr=False):
    """Corrected mapping. Same arithmetic as kais_v4/ablation_fixmap/fixmap_patch.py."""
    h0, w0 = int(ori_shape[0]), int(ori_shape[1])
    h, w = float(out_shape[0]), float(out_shape[1])
    new_w, new_h, pad_x, pad_y = ultra_geometry(ori_shape, out_shape)
    return _finish(box, new_w / max(w0, 1), new_h / max(h0, 1), pad_x, pad_y, w, h, flip_lr)


MAPS = {"stock": map_stock, "legacy": map_legacy, "fix": map_fix}


def stock_geometry_differs(w0, h0, imgsz=IMGSZ):
    """Image-level predicate: does the stock adapter's (scale, size, pad) differ from what Ultralytics does?"""
    r = min(imgsz / w0, imgsz / h0)
    s_w, s_h = round(w0 * r), round(h0 * r)
    u_w, u_h, _, _ = ultra_geometry((h0, w0), (imgsz, imgsz))
    return (s_w, s_h) != (u_w, u_h)


def key_of(row):
    return (str(row.get("image_id")), int(row.get("query_id")))
