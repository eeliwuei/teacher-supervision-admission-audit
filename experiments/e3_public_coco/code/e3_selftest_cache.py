#!/usr/bin/env python3
"""E3 self-test (CPU): the per-image teacher-target cache must return exactly what the stock
build_batch_teacher_targets returns, for all three mappings, on shuffled batches, including cache reuse."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as K
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(K.E3, "ultra_cfg"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
import ccad_dataset_adapter as A
import ccad_detection_trainer as T

NB = int(sys.argv[1]) if len(sys.argv) > 1 else 80
AUG = dict(mosaic=0, close_mosaic=0, mixup=0, copy_paste=0, cutmix=0, degrees=0, translate=0, scale=0, shear=0, perspective=0,
           fliplr=0, flipud=0, erasing=0, multi_scale=0)
cfg = get_cfg(overrides=dict(imgsz=K.IMGSZ, batch=32, workers=12, task="detect", mode="train", **AUG))
data = check_det_dataset(K.DATA_YAML)
ds = build_yolo_dataset(cfg, data["train"], 32, data, mode="train", rect=False, stride=32)
ev = A.CCADEvidenceIndex(K.BANK)
STOCK = A.build_batch_teacher_targets
src = open(os.path.join(K.CODE, "e3_train.py")).read()
ns = {"A": A, "T": T, "torch": torch}
exec(src[src.index("def install_teacher_target_cache"):src.index("class E3Trainer")], ns)
res = {}
cpu = torch.device("cpu")
for m, fn in K.MAPS.items():
    A.xyxy_to_xywh_norm = fn
    A.build_batch_teacher_targets = STOCK
    stock, cached = ns["install_teacher_target_cache"]()
    assert stock is STOCK
    r = {"batches": 0, "labels": 0, "has_box": 0, "mismatch": 0, "reused_images": 0}
    seen = set()
    for rep in range(2):
        dl = build_dataloader(ds, 32, 12, shuffle=True, rank=-1)
        for i, batch in enumerate(dl):
            if i >= NB:
                break
            a = stock(batch, ev, cpu, 0.999)
            b = cached(batch, ev, cpu, 0.999)
            same = all(torch.equal(a[k], b[k]) for k in ("has_box", "has_cls", "teacher_box_xyxy_abs", "teacher_logits", "teacher_probs")) and a["gt_uid"] == b["gt_uid"]
            r["batches"] += 1; r["labels"] += len(a["gt_uid"]); r["has_box"] += int(a["has_box"].sum()); r["mismatch"] += int(not same)
            r["reused_images"] += sum(f in seen for f in batch["im_file"]); seen.update(batch["im_file"])
    res[m] = r
A.build_batch_teacher_targets = STOCK
json.dump(res, open(os.path.join(K.E3, "audit", "selftest_cache.json"), "w"), indent=1)
print(json.dumps(res))
