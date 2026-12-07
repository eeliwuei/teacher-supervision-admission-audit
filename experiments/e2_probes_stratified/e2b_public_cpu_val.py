#!/usr/bin/env python3
"""E2b: CPU YOLO.val (save_json) of one public-COCO student last.pt on the public val_holdout (3,863 imgs).
Read-only w.r.t. existing assets: label-cache writes are blocked; outputs go to kais_rev_20261207/e2_probes_stratified/public_eval/<arm>."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
nt = os.environ.get("NT", "8")
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = nt
import hashlib, json, time
import torch
torch.set_num_threads(int(nt))
assert not torch.cuda.is_available()
import ultralytics.data.dataset as uds
def _no(*a, **k): raise RuntimeError("refusing to write dataset label cache")
uds.save_dataset_cache_file = _no
from ultralytics import YOLO
ROOT = "/deepet/police_ai_video/experiments/ccad_yolo26n_public_coco"
OUT = "/deepet/police_ai_video/experiments/kais_rev_20261207/e2_probes_stratified/public_eval"
arm = sys.argv[1]
ck = f"{ROOT}/models/students/{arm}_seed42_public/weights/last.pt"
h = hashlib.sha256(open(ck, "rb").read()).hexdigest()
t0 = time.time()
m = YOLO(ck).val(data=f"{ROOT}/yolo_dataset_v1/dataset.yaml", split="val", imgsz=960, batch=16, device="cpu",
                 project=OUT, name=arm, exist_ok=True, plots=False, save_json=True, verbose=False, workers=4)
rec = {"arm": arm, "checkpoint": ck, "checkpoint_sha256": h, "ultra_map50_95": float(m.box.map),
       "ultra_map50": float(m.box.map50), "ultra_map75": float(m.box.map75), "elapsed_s": round(time.time() - t0, 1)}
json.dump(rec, open(f"{OUT}/{arm}/ultra_val_summary.json", "w"), indent=1)
print(json.dumps(rec)); print("DONE")
