#!/usr/bin/env python3
"""E1 step 1: real Ultralytics dataloader + real CCAD gate pass (CPU only, read-only).

Adapted from kais_v4/audit_out/runtime_gate/runtime_gate_audit.py (not modified).
Builds the real training dataloader via CCADDetectionTrainer.get_dataloader,
iterates every batch, calls trainer.preprocess_batch (which calls the stock
ccad_dataset_adapter.build_batch_teacher_targets gate, iou_match_thr=0.999),
and dumps, per image, the exact batch label tensors (cls, normalized xywh at
960x960), ori/resized shapes, the observed LetterBox (left, top) padding and
LetterBox input size, plus the gate's admission decision per label.
All baselines are then computed offline on these dumped real-batch tensors.
Dataset label caches are never written (save_dataset_cache_file raises).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "4"
import argparse, hashlib, json, pickle, sys, time

ROOT = "/deepet/police_ai_video"
OUT = ROOT + "/experiments/kais_rev_20261207/e1_baselines"
CFG = {
    "weapon": dict(bank=ROOT + "/experiments/ccad_yolo26n/label_banks/evidence/selected_best_stg1_v2/evidence_bank.jsonl",
                   data=ROOT + "/00_data/weapon_detection_ccad_v2/dataset.yaml"),
    "public": dict(bank=ROOT + "/experiments/ccad_yolo26n_public_coco/evidence/coco_lpccad_handheld_v1/evidence_bank.jsonl",
                   data=ROOT + "/experiments/ccad_yolo26n_public_coco/yolo_dataset_v1/dataset.yaml"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=list(CFG), required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--max-batches", type=int, default=0)
a = ap.parse_args()
tag = "%s_seed%d" % (a.dataset, a.seed)
BANK, DATA = CFG[a.dataset]["bank"], CFG[a.dataset]["data"]

os.chdir(OUT)
sys.path.insert(0, ROOT + "/tools/ccad")
import torch
torch.set_num_threads(4)
assert not torch.cuda.is_available()
import ultralytics
import ultralytics.data.dataset as uds
from ultralytics.data.augment import LetterBox

def _no_cache_write(*args, **kw):
    raise RuntimeError("audit: refusing to write dataset label cache")
uds.save_dataset_cache_file = _no_cache_write

_orig_update = LetterBox._update_labels
def _update_labels(labels, ratio, padw, padh):
    out = _orig_update(labels, ratio, padw, padh)
    out["audit_pad_lt"] = (int(padw), int(padh))
    out["audit_lb_in_hw"] = tuple(int(v) for v in labels["img"].shape[:2])
    out["audit_lb_ratio"] = (float(ratio[0]), float(ratio[1]))
    return out
LetterBox._update_labels = staticmethod(_update_labels)

import ccad_dataset_adapter as ada
from ccad_detection_trainer import CCADDetectionTrainer

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

meta = {"tag": tag, "dataset": a.dataset, "bank": BANK, "bank_sha256": sha256_file(BANK), "data": DATA,
        "adapter_sha256": sha256_file(ROOT + "/tools/ccad/ccad_dataset_adapter.py"),
        "trainer_sha256": sha256_file(ROOT + "/tools/ccad/ccad_detection_trainer.py"),
        "ultralytics": ultralytics.__version__, "torch": torch.__version__,
        "iou_match_thr_default": ada.build_batch_teacher_targets.__defaults__}
overrides = {
    "model": "yolo26n.pt", "data": DATA, "epochs": 150, "imgsz": 960, "batch": 16,
    "device": "cpu", "workers": a.workers, "project": OUT + "/scratch", "name": "trainer_scratch_" + tag,
    "exist_ok": True, "amp": False, "seed": a.seed, "deterministic": True,
    "mosaic": 0, "close_mosaic": 0, "mixup": 0, "copy_paste": 0, "cutmix": 0,
    "degrees": 0, "translate": 0, "scale": 0, "shear": 0, "perspective": 0,
    "fliplr": 0, "flipud": 0, "erasing": 0, "multi_scale": 0,
    "save": True, "save_period": 5, "val": True, "plots": False, "verbose": False, "fraction": 1.0,
}
trainer = CCADDetectionTrainer(overrides=overrides, evidence_bank=BANK, schedule="full",
                               lambda_box=0.05, lambda_cls=0.05, ccad_enabled=True)
assert trainer.device.type == "cpu"
class _StrideStub(torch.nn.Module):
    stride = torch.tensor([8.0, 16.0, 32.0])
trainer.model = _StrideStub()
loader = trainer.get_dataloader(trainer.data["train"], batch_size=trainer.batch_size, rank=-1, mode="train")
ds = loader.dataset
meta.update(n_images=len(ds), n_batches=len(loader), e1_box_rows_indexed=trainer.evidence.e1_box,
            e1_cls_rows_indexed=trainer.evidence.e1_cls, imgsz=ds.imgsz, rect=bool(ds.rect), augment=bool(ds.augment),
            workers_effective=loader.num_workers, transforms=repr(ds.transforms)[:2000])
images = []
t0 = time.time(); n_adm = 0; kinds = {"no_teacher": 0, "unmatched": 0, "matched": 0}
for bi_, batch in enumerate(loader):
    if a.max_batches and bi_ >= a.max_batches:
        break
    batch = trainer.preprocess_batch(batch)          # real stock gate call
    tt = batch["ccad_teacher_targets"]
    assert tuple(batch["img"].shape[-2:]) == (960, 960)
    bidx = batch["batch_idx"].long().tolist()
    cls = batch["cls"].view(-1).long().tolist()
    bb = batch["bboxes"].double().tolist()
    nb = int(batch["img"].shape[0])
    per_im = [dict(im_file=batch["im_file"][i], ori_hw=tuple(int(v) for v in batch["ori_shape"][i]),
                   resized_hw=tuple(int(v) for v in batch["resized_shape"][i]),
                   pad_lt=tuple(batch["audit_pad_lt"][i]), lb_in_hw=tuple(batch["audit_lb_in_hw"][i]),
                   lb_ratio=tuple(batch["audit_lb_ratio"][i]), batch_i=bi_, labels=[], gate={}) for i in range(nb)]
    for li, uid in enumerate(tt["gt_uid"]):
        im = per_im[bidx[li]]
        local = len(im["labels"])
        im["labels"].append((cls[li],) + tuple(bb[li]))
        stem, x, y = uid.rsplit(":", 2)
        if y in ("no_teacher", "unmatched"):
            kinds[y] += 1
            continue
        kinds["matched"] += 1; n_adm += 1
        im["gate"][local] = dict(matched_gt_id=int(x), query_id=int(y), has_box=bool(tt["has_box"][li]),
                                 has_cls=bool(tt["has_cls"][li]))
    images.extend(per_im)
    if bi_ % 100 == 0:
        print("batch %d/%d admitted %d elapsed %.0fs" % (bi_, len(loader), n_adm, time.time() - t0), flush=True)
meta.update(images_iterated=len(images), labels_iterated=sum(len(i["labels"]) for i in images),
            gate_admitted=n_adm, gt_uid_kinds=kinds, elapsed_s=round(time.time() - t0, 1))
with open("%s/runtime_dump_%s.pkl" % (OUT, tag), "wb") as f:
    pickle.dump({"meta": meta, "images": images}, f, protocol=4)
json.dump(meta, open("%s/runtime_dump_meta_%s.json" % (OUT, tag), "w"), indent=2, default=str)
print(json.dumps({k: v for k, v in meta.items() if k != "transforms"}, indent=2, default=str))
print("DONE")
