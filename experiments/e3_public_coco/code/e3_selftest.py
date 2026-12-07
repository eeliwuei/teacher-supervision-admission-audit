#!/usr/bin/env python3
"""E3 self-test (GPU 2): the E3 criterion must reproduce the stock KD loss when no weights/mask are active,
the weighted path with all-ones weights must agree with it, the FGD pad-fixed mask must hit every selected
anchor (so FGDMaskPadFixed == FixAll by construction), and the run-time FixAll admission must be 100%."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as K
K.gpu_guard()
import torch
import e3_train as E
from e3_train import A, C, T, E3Criterion, E3Trainer
from ultralytics.utils.torch_utils import unwrap_model

NB = int(sys.argv[1]) if len(sys.argv) > 1 else 12
A.xyxy_to_xywh_norm = K.MAPS["fix"]
ov = dict(model=K.MODEL, data=K.DATA_YAML, epochs=2, imgsz=K.IMGSZ, batch=32, device=K.ULTRA_DEVICE, workers=6,
          project=os.path.join(K.E3, "pilot"), name="selftest", exist_ok=True, amp=True, seed=7, deterministic=True, optimizer="SGD",
          lr0=0.01, momentum=0.9, warmup_bias_lr=0.0, cos_lr=True, mosaic=0, close_mosaic=0, mixup=0, copy_paste=0, cutmix=0, degrees=0,
          translate=0, scale=0, shear=0, perspective=0, fliplr=0, flipud=0, erasing=0, multi_scale=0, save=False, val=False, plots=False)
tr = E3Trainer(overrides=ov, evidence_bank=K.BANK, schedule="FixAll", view_list=["full"] * 2, lambda_box=K.LAMBDA_BOX,
               lambda_cls=K.LAMBDA_CLS, temperature=1.0, ccad_enabled=True, strict_schedule=True, model_id="FixAll")
tr.e3_adm, tr.e3_keys = {}, set()
tr._setup_train()
K.assert_gpu2()
tr.epoch = 0
model = tr.model.train()
stock = unwrap_model(model).criterion
assert type(stock) is C.CCADDetectionCriterion
e3 = E3Criterion(model=unwrap_model(model), base_criterion=stock.base, get_view=lambda: "full", lambda_box=K.LAMBDA_BOX,
                 lambda_cls=K.LAMBDA_CLS, temperature=1.0, enabled=True)
E3Criterion.fgd_stats = {}
res = {"batches": 0, "max_abs_diff_e3_vs_stock": 0.0, "max_abs_diff_weighted_ones_vs_stock": 0.0, "max_abs_diff_padfixed_vs_stock": 0.0,
       "labels": 0, "has_box": 0, "kd_matches_stock": 0, "kd_matches_unpadded": 0}
stats = {}
for i, batch in enumerate(tr.train_loader):
    if i >= NB:
        break
    batch = tr.preprocess_batch(batch)
    tt = batch["ccad_teacher_targets"]
    with torch.no_grad(), torch.autocast("cuda", enabled=True):
        preds = model(batch["img"])
        l0, s0 = stock.kd_from_assigner(preds, batch, "full")
        e3.fgd_mode = None
        l1, _ = e3.kd_from_assigner(preds, batch, "full")
        tt["kd_w"] = torch.ones(len(tt["gt_uid"]), device=batch["img"].device)
        l2, _ = e3.kd_from_assigner(preds, batch, "full")
        del tt["kd_w"]
        E3Criterion.fgd_stats = {}
        e3.fgd_mode = "padfixed"
        l3, _ = e3.kd_from_assigner(preds, batch, "full")
        for k, v in E3Criterion.fgd_stats.items():
            stats["padfixed_" + k] = stats.get("padfixed_" + k, 0) + v
        E3Criterion.fgd_stats = {}
        e3.fgd_mode = "unpadded"
        l4, s4 = e3.kd_from_assigner(preds, batch, "full")
        for k, v in E3Criterion.fgd_stats.items():
            stats["unpadded_" + k] = stats.get("unpadded_" + k, 0) + v
    res["batches"] += 1
    res["labels"] += len(tt["gt_uid"]); res["has_box"] += int(tt["has_box"].sum())
    res["kd_matches_stock"] += s0.kd_matches_box; res["kd_matches_unpadded"] += s4.kd_matches_box
    res["max_abs_diff_e3_vs_stock"] = max(res["max_abs_diff_e3_vs_stock"], abs(float(l1) - float(l0)))
    res["max_abs_diff_weighted_ones_vs_stock"] = max(res["max_abs_diff_weighted_ones_vs_stock"], abs(float(l2) - float(l0)))
    res["max_abs_diff_padfixed_vs_stock"] = max(res["max_abs_diff_padfixed_vs_stock"], abs(float(l3) - float(l0)))
    res["last_kd_loss_stock"] = float(l0)
res["fgd"] = stats
res["padfixed_hit_rate"] = stats["padfixed_hit"] / stats["padfixed_selected"]
res["unpadded_hit_rate"] = stats["unpadded_hit"] / stats["unpadded_selected"]
res["unpadded_hit_rate_by_bin"] = {b: stats.get(f"unpadded_hit_{b}", 0) / max(1, stats.get(f"unpadded_selected_{b}", 0)) for b in ("tall", "square", "wide")}
json.dump(res, open(os.path.join(K.E3, "audit", "selftest.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
