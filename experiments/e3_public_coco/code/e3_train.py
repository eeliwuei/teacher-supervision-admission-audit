#!/usr/bin/env python3
"""E3 arm trainer. Stock CCAD stock-loop trainer + in-memory arm variants. GPU 2 only.

Usage: CUDA_VISIBLE_DEVICES=2 python e3_train.py --arm <ARM> --seed <S> --epochs <E> [--batch 32] [--name ...]

Everything not listed in ARMS is identical across arms: student yolo26n.pt, imgsz 960, AMP, MuSGD lr0 0.01
momentum 0.9 (what optimizer=auto resolved to in the stock public runs), no geometric augmentation, the public
evidence bank, calibrated lambdas, final-epoch EMA weights (last.pt).
"""
import argparse, json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as K

K.gpu_guard()

import torch
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
import ccad_dataset_adapter as A
import ccad_detection_criterion as C
import ccad_detection_trainer as T
from ccad_projection_loss import canonicalize_xyxy, _box_scale_tensor, giou_loss_xyxy, common_box_kd, projected_class_kd

# arm -> mapping used by the gate and for the teacher box, loss weights, optional keep-set / weights / FGD mask
ARMS = {
    "NoKD":            dict(kd=False),
    "RespKD":          dict(map="fix", lb=0.0),
    "BoxKD":           dict(map="fix", lc=0.0),
    "FGDMaskUnpadded": dict(map="fix", fgd="unpadded"),
    "FGDMaskPadFixed": dict(map="fix", fgd="padfixed"),
    "ConfSel":         dict(map="fix", keep="confsel"),
    "SoftIoU":         dict(map="fix", weights="softiou"),
    "StockGate":       dict(map="stock"),
    "LegacyFloatPad":  dict(map="legacy"),
    "FixAll":          dict(map="fix"),
    "U70":             dict(map="fix", keep="uniform70_seed{seed}"),
    "U50":             dict(map="fix", keep="uniform50_seed{seed}"),
    "U25":             dict(map="fix", keep="uniform25_seed{seed}"),
    "U10":             dict(map="fix", keep="uniform10_seed{seed}"),
    "TallStarved50":   dict(map="fix", keep="tallstarved50_seed{seed}"),
}
MASK_DIR = os.path.join(K.E3, "masks")


class E3Criterion(C.CCADDetectionCriterion):
    """Stock criterion + (a) per-row KD weights, (b) FGD-style foreground-mask gating of the selected anchor.

    Weighted losses are self-normalised (sum w*l / sum w), so 0/1 weights reproduce exactly what the stock hard
    gate does (a mean over admitted rows). With all weights == 1 and no FGD mask the stock functions are called.
    """
    fgd_mode = None  # None | "unpadded" | "padfixed"
    fgd_stats = {}

    def kd_from_assigner(self, preds, batch, view):
        raw = self.parse_preds(preds)
        one2one = raw["one2one"]
        zero = one2one["scores"].sum() * 0.0
        tt = batch.get("ccad_teacher_targets")
        if not tt:
            return zero, C.CCADLossStats(view=view)
        criterion = self.base.one2one if hasattr(self.base, "one2one") else self.base
        assignment, _, _ = criterion.get_assigned_targets_and_loss(one2one, batch)
        fg_mask, target_gt_idx, _, anchor_points, stride_tensor = assignment
        pred_distri = one2one["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = one2one["scores"].permute(0, 2, 1).contiguous()
        pred_bboxes = criterion.bbox_decode(anchor_points, pred_distri) * stride_tensor
        per_image = C.label_index_by_image(batch)
        na = pred_scores.shape[1]
        # Same selection rule as the stock loop (per label: the assigned anchor with the highest student score for
        # the GT class, first one on ties), but with one GPU->CPU transfer instead of three per assigned anchor.
        selected, assigned_counts = {}, {}
        nz = fg_mask.nonzero(as_tuple=False)
        if nz.numel():
            bs_, an_ = nz[:, 0], nz[:, 1]
            local = target_gt_idx[bs_, an_].long()
            cls_all = batch["cls"].detach().long().view(-1)
            starts = torch.zeros(fg_mask.shape[0] + 1, dtype=torch.long, device=nz.device)
            cnt = torch.zeros(fg_mask.shape[0], dtype=torch.long)
            for b, rows in per_image.items():
                cnt[b] = len(rows)
            starts[1:] = torch.cumsum(cnt, 0).to(nz.device)
            ok = (local >= 0) & (local < cnt.to(nz.device)[bs_])
            row_all = (starts[bs_] + local).clamp(max=max(int(cls_all.numel()) - 1, 0))
            gcls = cls_all[row_all] if cls_all.numel() else row_all
            in_rng = (gcls >= 0) & (gcls < pred_scores.shape[-1])
            sc_cls = pred_scores[bs_, an_, gcls.clamp(0, pred_scores.shape[-1] - 1)]
            sc_max = pred_scores[bs_, an_, :3].max(dim=1).values
            sc = torch.where(in_rng, sc_cls, sc_max).detach().float()
            has = (tt["has_box"] | tt["has_cls"])[row_all] if cls_all.numel() else ok
            pack = torch.stack([bs_.float(), an_.float(), row_all.float(), (ok & has).float(), sc.double().float()], 1).cpu().tolist()
            sc_list = sc.double().cpu().tolist()
            for (b, anchor_i, row_i, good, _), score in zip(pack, sc_list):
                if not good:
                    continue
                b, anchor_i, row_i = int(b), int(anchor_i), int(row_i)
                assigned_counts[row_i] = assigned_counts.get(row_i, 0) + 1
                if row_i not in selected or score > selected[row_i][1]:
                    selected[row_i] = (anchor_i + b * na, score)
        n_selected = len(selected)
        if self.fgd_mode:
            selected = self._fgd_filter(selected, batch, per_image, anchor_points, stride_tensor, na)
        kd_w = tt.get("kd_w")
        s_boxes, t_boxes, w_box, s_logits, t_logits, t_probs, w_cls = [], [], [], [], [], [], []
        for row_i, (flat, _) in selected.items():
            b, anchor_i = flat // na, flat % na
            w = float(kd_w[row_i]) if kd_w is not None else 1.0
            if bool(tt["has_box"][row_i]):
                s_boxes.append(pred_bboxes[b, anchor_i]); t_boxes.append(tt["teacher_box_xyxy_abs"][row_i]); w_box.append(w)
            if bool(tt["has_cls"][row_i]):
                s_logits.append(pred_scores[b, anchor_i, :3]); t_logits.append(tt["teacher_logits"][row_i])
                t_probs.append(tt["teacher_probs"][row_i]); w_cls.append(w)
        image_shape = tuple(int(x) for x in batch["img"].shape[-2:])
        weighted = kd_w is not None
        if s_boxes:
            sb = torch.stack(s_boxes); tb = torch.stack(t_boxes).to(sb.device).detach()
            if weighted:
                box_loss = self._weighted_box(sb, tb, torch.tensor(w_box, device=sb.device), image_shape)
            else:
                box_loss = common_box_kd(sb, tb, torch.ones(sb.shape[0], dtype=torch.bool, device=sb.device), image_shape=image_shape)
        else:
            box_loss = zero
        cls_n = 0
        if self.lambda_cls != 0.0 and s_logits:
            sl = torch.stack(s_logits); tl = torch.stack(t_logits).to(sl.device).detach(); tp = torch.stack(t_probs).to(sl.device).detach()
            if weighted:
                assert view == "full" and self.temperature == 1.0
                w = torch.tensor(w_cls, device=sl.device)
                per = F.binary_cross_entropy_with_logits(sl, tp, reduction="none").mean(dim=1)
                cls_loss = (w * per).sum() / w.sum().clamp(min=1e-9)
            else:
                cls_loss = projected_class_kd(sl, tl, tp, torch.ones(sl.shape[0], dtype=torch.bool, device=sl.device), view, temperature=self.temperature)
            cls_n = len(s_logits)
        else:
            cls_loss = zero
        total = self.lambda_box * box_loss + self.lambda_cls * cls_loss
        return total, C.CCADLossStats(
            kd_box=float(box_loss.detach().cpu()), kd_cls=float(cls_loss.detach().cpu()), kd_weighted_raw=float(total.detach().cpu()),
            kd_total=float(total.detach().cpu()), kd_matches_box=len(s_boxes), kd_matches_cls=cls_n,
            assigned_positive_count=sum(assigned_counts.values()), selected_positive_count=n_selected,
            max_student_positives_per_gt=max(assigned_counts.values()) if assigned_counts else 0, view=view)

    @staticmethod
    def _weighted_box(sb, tb, w, image_shape):
        s = canonicalize_xyxy(sb.float(), image_shape=image_shape)
        t = canonicalize_xyxy(tb.detach().float(), image_shape=image_shape)
        valid = (torch.isfinite(s).all(1) & torch.isfinite(t).all(1) & ((s[:, 2] - s[:, 0]) > 1e-6) & ((s[:, 3] - s[:, 1]) > 1e-6)
                 & ((t[:, 2] - t[:, 0]) > 1e-6) & ((t[:, 3] - t[:, 1]) > 1e-6))
        if not bool(valid.any()):
            return sb.sum() * 0.0
        s, t, w = s[valid], t[valid], w[valid]
        scale = _box_scale_tensor(torch.cat([s.detach(), t.detach()], 0), image_shape)
        per = F.smooth_l1_loss(s / scale, t / scale, reduction="none").mean(dim=1) + giou_loss_xyxy(s, t)
        return torch.nan_to_num((w * per).sum() / w.sum().clamp(min=1e-9), nan=0.0, posinf=0.0, neginf=0.0)

    def _fgd_filter(self, selected, batch, per_image, anchor_points, stride_tensor, na):
        """Keep a selected (label, anchor) pair only if the anchor's cell lies in the FGD foreground mask.

        Mask extents follow yzd-v/FGD mmdet/distillation/losses/fgd.py: box / shape * feature size, floor on the
        min corner, ceil on the max corner, inclusive write [min : max + 1], union over the image's GT boxes.
        unpadded: shape = the resized image before padding (FGD's img_metas['img_shape']) and box coordinates
                  relative to that image, applied to the feature map of the padded 960x960 input.
        padfixed: shape = the padded input and box coordinates in the padded frame.
        """
        H, W = (int(x) for x in batch["img"].shape[-2:])
        bb = batch["bboxes"].detach().float().cpu()
        ap, st = anchor_points.detach().float().cpu(), stride_tensor.detach().float().cpu().view(-1)
        out = {}
        for row_i, (flat, score) in selected.items():
            b, a = flat // na, flat % na
            s = float(st[a]); Wf, Hf = W / s, H / s
            ix, iy = math.floor(float(ap[a, 0])), math.floor(float(ap[a, 1]))
            if self.fgd_mode == "unpadded":
                nw, nh, px, py = K.ultra_geometry(batch["ori_shape"][b], (H, W))
            else:
                nw, nh, px, py = W, H, 0.0, 0.0
            hit = False
            for j in per_image[b]:
                cx, cy, bw, bh = (float(v) for v in bb[j])
                x1, x2, y1, y2 = (cx - bw / 2) * W - px, (cx + bw / 2) * W - px, (cy - bh / 2) * H - py, (cy + bh / 2) * H - py
                if math.floor(x1 / nw * Wf) <= ix <= math.ceil(x2 / nw * Wf) and math.floor(y1 / nh * Hf) <= iy <= math.ceil(y2 / nh * Hf):
                    hit = True
                    break
            h0, w0 = (int(v) for v in batch["ori_shape"][b][:2])
            ab = "tall" if w0 / h0 < 0.9 else ("wide" if w0 / h0 > 1.1 else "square")
            for k, v in (("selected", 1), ("hit", int(hit)), (f"selected_{ab}", 1), (f"hit_{ab}", int(hit))):
                self.fgd_stats[k] = self.fgd_stats.get(k, 0) + v
            if hit:
                out[row_i] = (flat, score)
        return out


def install_teacher_target_cache():
    """Per-image memo of the stock build_batch_teacher_targets.

    The stock function is called on a one-image sub-batch the first time an image is seen and its rows are
    reused afterwards. This is exact because (i) the stock matching never crosses images (used queries are
    keyed by image id), (ii) labels are processed in ascending order within an image, and (iii) no geometric
    augmentation is enabled, so an image's letterboxed labels are the same in every epoch. (iii) is asserted
    on every reuse; a mismatch falls back to recomputing. e3_selftest_cache.py checks equality with the
    stock function batch by batch.
    """
    stock_build = A.build_batch_teacher_targets
    cache = {}
    cpu = torch.device("cpu")

    def build(batch, evidence, device, iou_match_thr=0.999):
        n = int(batch["cls"].shape[0])
        if n == 0:
            return stock_build(batch, evidence, device, iou_match_thr)
        bidx = batch["batch_idx"].detach().cpu().long()
        cls = batch["cls"].detach().cpu().view(-1).long()
        bboxes = batch["bboxes"].detach().cpu().float()
        groups = {}
        for i, b in enumerate(bidx.tolist()):
            groups.setdefault(b, []).append(i)
        has_box = torch.zeros(n, dtype=torch.bool); has_cls = torch.zeros(n, dtype=torch.bool)
        tbox = torch.zeros(n, 4); tlog = torch.zeros(n, 3); tprob = torch.zeros(n, 3)
        uid = [None] * n
        for b, idxs in groups.items():
            assert idxs == list(range(idxs[0], idxs[0] + len(idxs))), "labels of one image are not contiguous"
            im = batch["im_file"][b]
            c, bb = cls[idxs], bboxes[idxs]
            hit = cache.get(im)
            if hit is None or not (torch.equal(hit["cls"], c) and torch.equal(hit["bb"], bb)):
                sub = {"cls": c.view(-1, 1).float(), "bboxes": bb, "batch_idx": torch.zeros(len(idxs)), "im_file": [im],
                       "ori_shape": [batch["ori_shape"][b]], "resized_shape": [batch["resized_shape"][b]]}
                out = stock_build(sub, evidence, cpu, iou_match_thr)
                hit = {"cls": c.clone(), "bb": bb.clone(), "out": out}
                cache[im] = hit
            o = hit["out"]
            has_box[idxs] = o["has_box"]; has_cls[idxs] = o["has_cls"]
            tbox[idxs] = o["teacher_box_xyxy_abs"]; tlog[idxs] = o["teacher_logits"]; tprob[idxs] = o["teacher_probs"]
            for j, u in zip(idxs, o["gt_uid"]):
                if u.endswith((":unmatched", ":no_teacher")):
                    st, _, tag = u.rsplit(":", 2)
                    u = f"{st}:{j}:{tag}"
                uid[j] = u
        return {"has_box": has_box.to(device), "has_cls": has_cls.to(device), "teacher_box_xyxy_abs": tbox.to(device),
                "teacher_logits": tlog.to(device), "teacher_probs": tprob.to(device), "gt_uid": uid}

    A.build_batch_teacher_targets = build
    T.build_batch_teacher_targets = build
    return stock_build, build


class E3Trainer(T.CCADDetectionTrainer):
    e3_weights = None      # dict "image_id:query_id" -> weight
    e3_adm = None          # per-epoch admission counters

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        tt = batch.get("ccad_teacher_targets")
        if tt is not None:
            ep = int(getattr(self, "epoch", 0))
            d = self.e3_adm.setdefault(ep, {"labels": 0, "has_box": 0, "has_cls": 0, "unmatched": 0, "no_teacher": 0, "weight_sum": 0.0})
            d["labels"] += len(tt["gt_uid"]); d["has_box"] += int(tt["has_box"].sum()); d["has_cls"] += int(tt["has_cls"].sum())
            d["unmatched"] += sum(u.endswith(":unmatched") for u in tt["gt_uid"])
            d["no_teacher"] += sum(u.endswith(":no_teacher") for u in tt["gt_uid"])
            if ep == 0:
                self.e3_keys.update(f"{u.split(':')[0]}:{u.split(':')[2]}" for u in tt["gt_uid"] if not u.endswith((":unmatched", ":no_teacher")))
            if self.e3_weights is not None:
                w = [self.e3_weights.get(f"{u.split(':')[0]}:{u.split(':')[2]}", 0.0) if not u.endswith((":unmatched", ":no_teacher")) else 0.0
                     for u in tt["gt_uid"]]
                tt["kd_w"] = torch.tensor(w, dtype=torch.float32, device=batch["img"].device)
                d["weight_sum"] += float(sum(w))
        return batch

    def save_model(self):
        DetectionTrainer.save_model(self)  # no 30 MB resume sidecar per epoch; E3 runs are never resumed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name")
    ap.add_argument("--project", default=os.path.join(K.E3, "runs"))
    ap.add_argument("--stop-after-batches", type=int, default=0)
    ap.add_argument("--val", action="store_true", help="per-epoch Ultralytics val (pilot only)")
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--cache", default="")
    ap.add_argument("--optimizer", default="MuSGD")
    ap.add_argument("--nondeterministic", action="store_true")
    ap.add_argument("--nbs", type=int, default=64)
    ap.add_argument("--lambda-scale", type=float, default=1.0, help="multiplies both calibrated KD weights")
    a = ap.parse_args()
    arm = ARMS[a.arm]
    name = a.name or f"{a.arm}_seed{a.seed}_e3"
    save_dir = os.path.join(a.project, name)
    if os.path.exists(save_dir):
        sys.exit(f"REFUSED: {save_dir} exists")
    kd = arm.get("kd", True)
    info = {"arm": a.arm, "seed": a.seed, "epochs": a.epochs, "batch": a.batch, "arm_spec": arm, "name": name}

    if kd:
        A.xyxy_to_xywh_norm = K.MAPS[arm["map"]]
        keep = None
        if arm.get("keep"):
            mf = os.path.join(MASK_DIR, arm["keep"].format(seed=a.seed) + ".json")
            keep = set(tuple(k) for k in json.load(open(mf))["keep_keys"])
            info["mask_file"] = mf
        stock_init = A.CCADEvidenceIndex.__init__

        def init(self, evidence_bank):
            stock_init(self, evidence_bank)
            keys = {K.key_of(r) for lst in self.by_stem.values() for r in lst}
            info["eligible_rows"] = len(keys)
            if keep is not None:
                assert keep <= keys, "mask keys missing from evidence index"
                for stem in list(self.by_stem):
                    self.by_stem[stem] = [r for r in self.by_stem[stem] if K.key_of(r) in keep]
            info["available_rows"] = len({K.key_of(r) for lst in self.by_stem.values() for r in lst})

        A.CCADEvidenceIndex.__init__ = init
        if arm.get("weights"):
            wf = os.path.join(MASK_DIR, arm["weights"] + ".json")
            E3Trainer.e3_weights = {f"{k[0]}:{k[1]}": float(w) for k, w in json.load(open(wf))["weights"]}
            info["weights_file"] = wf
        E3Criterion.fgd_mode = arm.get("fgd")
        E3Criterion.fgd_stats = {}
        T.CCADDetectionCriterion = E3Criterion  # verified equal to the stock criterion when no weights/mask are active
        install_teacher_target_cache()

    overrides = dict(
        model=K.MODEL, data=K.DATA_YAML, epochs=a.epochs, imgsz=K.IMGSZ, batch=a.batch, device=K.ULTRA_DEVICE, workers=a.workers,
        project=a.project, name=name, exist_ok=False, amp=True, seed=a.seed, deterministic=not a.nondeterministic, nbs=a.nbs,
        optimizer=a.optimizer, lr0=a.lr0, momentum=0.9, warmup_bias_lr=0.0, warmup_epochs=a.warmup_epochs, cos_lr=True,
        mosaic=0, close_mosaic=0, mixup=0, copy_paste=0, cutmix=0, degrees=0, translate=0, scale=0, shear=0, perspective=0,
        fliplr=0, flipud=0, erasing=0, multi_scale=0, save=True, save_period=-1, val=a.val, plots=False, verbose=False, fraction=1.0)
    if a.cache:
        overrides["cache"] = a.cache
    view = "full" if kd else "human_only"
    trainer = E3Trainer(
        overrides=overrides, evidence_bank=K.BANK, schedule=a.arm, view_list=[view] * a.epochs,
        lambda_box=arm.get("lb", K.LAMBDA_BOX) * a.lambda_scale if kd else 0.0, lambda_cls=arm.get("lc", K.LAMBDA_CLS) * a.lambda_scale if kd else 0.0,
        temperature=K.TEMPERATURE, ccad_enabled=kd, strict_schedule=True, model_id=a.arm, evidence_sha256=K.BANK_SHA)
    trainer.e3_adm, trainer.e3_keys = {}, set()
    if not a.val:
        def _noval():
            fit = -float(trainer.loss.detach().cpu()) if hasattr(trainer, "loss") else 0.0
            return {"fitness": fit}, fit
        trainer.validate = _noval
        trainer.final_eval = lambda: None
    if a.stop_after_batches > 0:
        cnt = {"n": 0}
        def _stop(t):
            cnt["n"] += 1
            if cnt["n"] >= a.stop_after_batches:
                t.stop = True
        trainer.add_callback("on_train_batch_end", _stop)
    ep_t = []
    trainer.add_callback("on_train_epoch_start", lambda t: ep_t.append(time.time()))
    K.assert_gpu2()
    t0 = time.time()
    trainer.train()
    K.assert_gpu2()
    info.update({"wall_seconds": time.time() - t0, "epoch_start_times": ep_t, "ccad_summary": trainer.ccad_summary(),
                 "admission_by_epoch": trainer.e3_adm, "epoch0_admitted_unique_rows": len(trainer.e3_keys),
                 "lambda_box": trainer.lambda_box, "lambda_cls": trainer.lambda_cls,
                 "fgd_stats": dict(E3Criterion.fgd_stats) if kd and arm.get("fgd") else None,
                 "optimizer": a.optimizer, "lambda_scale": a.lambda_scale, "lr0": a.lr0, "warmup_epochs": a.warmup_epochs, "deterministic": not a.nondeterministic,
                 "max_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                 "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"]})
    json.dump(info, open(os.path.join(save_dir, "e3_run_info.json"), "w"), indent=1)
    json.dump(sorted(trainer.e3_keys), open(os.path.join(save_dir, "e3_epoch0_admitted_keys.json"), "w"))
    open(os.path.join(save_dir, "E3_TRAIN_DONE"), "w").write("ok\n")
    print(json.dumps({"status": "ok", "name": name, "wall_seconds": info["wall_seconds"]}))


if __name__ == "__main__":
    main()
