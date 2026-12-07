"""Selection masks and admission logging for the KAIS v4 mechanism experiment (addendum 03).

In memory only; stock files are not edited. Always used together with fixmap_patch (corrected mapping).
Modes:
  fixall   - corrected mapping, every eligible evidence row available (no mask)
  oldmask  - corrected mapping, but only the rows the STOCK gate admitted at run time are available
             (keys from old_gate_admitted_keys.json, built from audit_out/runtime_gate per-row CSV)
  randmask - corrected mapping, a random subset of the eligible rows of the same size as oldmask, drawn once
             per run from random.Random(training seed) and fixed for all epochs
A row that is masked out is removed from the evidence index, so its label receives the human loss only,
exactly as a label whose evidence row fails the gate.
"""
import atexit, hashlib, json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_KEYS = os.path.join(HERE, "old_gate_admitted_keys.json")
OLD_KEYS_SHA256 = "09fe892008316799ee4c7ad88d07fde62ce633a269c294086c85546f23d7bbef"


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _key(row):
    return (str(row.get("image_id")), int(row.get("query_id")))


def apply(mode, seed, log_prefix):
    import ccad_dataset_adapter as A
    assert mode in ("fixall", "oldmask", "randmask"), mode
    assert _sha(OLD_KEYS) == OLD_KEYS_SHA256, "old-gate key file changed"
    assert len(json.load(open(OLD_KEYS))) == 6434
    stock_init = A.CCADEvidenceIndex.__init__

    def init(self, evidence_bank):
        stock_init(self, evidence_bank)
        rows = {}
        for lst in self.by_stem.values():
            for r in lst:
                rows[_key(r)] = r
        all_keys = sorted(rows)
        if mode == "fixall":
            keep = set(all_keys)
        elif mode == "oldmask":
            keep = set(tuple(k) for k in json.load(open(OLD_KEYS)))
            missing = keep - set(all_keys)
            assert not missing, f"{len(missing)} old-gate keys not in evidence index"
        else:
            n_keep = len(json.load(open(OLD_KEYS)))
            keep = set(random.Random(int(seed)).sample(all_keys, n_keep))
        for stem in list(self.by_stem):
            self.by_stem[stem] = [r for r in self.by_stem[stem] if _key(r) in keep]
        kept = [rows[k] for k in sorted(keep)]
        info = {
            "mode": mode, "seed": int(seed), "eligible_rows": len(all_keys), "kept_rows": len(keep),
            "kept_class_kd_allowed": sum(bool(r.get("class_kd_allowed", r.get("e1_cls_eligible", False))) for r in kept),
            "code_sha256": {f: _sha(os.path.join(HERE, f)) for f in ("fixmap_patch.py", "mech_patch.py", "train_mech.py", "old_gate_admitted_keys.json")},
            "kept_by_class_id": {str(c): sum(int(r.get("matched_gt_class_id", -1)) == c for r in kept) for c in (0, 1, 2)},
        }
        with open(log_prefix + ".mask.json", "w") as f:
            json.dump({**info, "kept_keys": sorted(keep)}, f)
        print("[mech] " + json.dumps(info), flush=True)

    A.CCADEvidenceIndex.__init__ = init

    stock_build = A.build_batch_teacher_targets
    state = {"pid": os.getpid(), "calls": 0, "labels": 0, "has_box": 0, "has_cls": 0, "unmatched": 0, "no_teacher": 0}

    def flush():
        with open(log_prefix + ".admission.jsonl", "a") as f:
            f.write(json.dumps(state) + "\n")

    def build(batch, evidence, device, iou_match_thr=0.999):
        out = stock_build(batch, evidence, device, iou_match_thr)
        state["calls"] += 1
        state["labels"] += len(out["gt_uid"])
        state["has_box"] += int(out["has_box"].sum())
        state["has_cls"] += int(out["has_cls"].sum())
        state["unmatched"] += sum(u.endswith(":unmatched") for u in out["gt_uid"])
        state["no_teacher"] += sum(u.endswith(":no_teacher") for u in out["gt_uid"])
        if state["calls"] % 938 == 0:
            flush()
        return out

    A.build_batch_teacher_targets = build
    atexit.register(flush)
    print(f"[mech] mode={mode} seed={seed}: evidence index mask and admission logging installed (in memory only)", flush=True)
