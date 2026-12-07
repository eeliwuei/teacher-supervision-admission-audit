#!/usr/bin/env python3
"""E3: build the deterministic COCO-Handheld-Curated benchmark (CPU only, read-only on the source tree).

Source: ccad_yolo26n_public_coco/yolo_dataset_v1 (never modified; only read).
Output (under E3/dataset): images/{train,val} symlinks to the COCO jpgs, labels/{train,val} copies,
splits/{train,val}.txt, dataset.yaml, val_gt_coco.json, image_meta.json, MANIFEST.json (sha256 pins).

Train = 100% of positive train images (non-empty label file)  +  a seed-42 sample of hard-negative
        background images (empty label, >=1 human-annotated confounder object in the evidence bank),
        allocated across aspect bins in proportion to the positive images' bin counts.
Val   = the full untouched 3,863-image val_holdout.
"""
import hashlib, json, os, random, shutil, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

SRC = Path("/deepet/police_ai_video/experiments/ccad_yolo26n_public_coco")
DS = SRC / "yolo_dataset_v1"
BANK = SRC / "evidence/coco_lpccad_handheld_v1/evidence_bank.jsonl"
BANK_SHA = "7b1fbabf669aeb7c6e633f9ec1f50c36ee21db626e716d6d28de118823f12cde"
E3 = Path("/deepet/police_ai_video/experiments/kais_rev_20261207/e3_public_coco")
OUT = E3 / "dataset"
N_HARD_NEG = 1068
SEED = 42
NAMES = {0: "knife", 1: "baseball_bat", 2: "scissors"}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def aspect_bin(w, h):
    """Image aspect bin, fixed before any training: ar = width / height."""
    ar = w / h
    return "tall" if ar < 0.9 else ("wide" if ar > 1.1 else "square")


def size_of(p):
    with Image.open(p) as im:
        return im.size  # (w, h)


def main():
    assert sha_file(BANK) == BANK_SHA, "evidence bank sha mismatch"
    e1_by_img = defaultdict(list)
    conf_imgs = set()
    n_e1_all = 0
    with open(BANK) as f:
        for line in f:
            r = json.loads(line)
            t = r["evidence_type"]
            if t == "E1_matched_refinement":
                n_e1_all += 1
                if r.get("box_kd_allowed", r.get("e1_box_eligible", False)):
                    e1_by_img[str(r["image_id"])].append((int(r["query_id"]), bool(r.get("class_kd_allowed", False))))
            elif t == "E5_human_confounder_negative_region":
                conf_imgs.add(str(r["image_id"]))
    splits = {s: [Path(x.strip()) for x in open(DS / f"splits/{s}.txt") if x.strip()] for s in ("train", "val")}
    assert len(splits["train"]) == 34765 and len(splits["val"]) == 3863
    labels = {}
    for s in splits:
        for p in splits[s]:
            lp = DS / "labels" / s / (p.stem + ".txt")
            labels[(s, p.stem)] = [l.split() for l in lp.read_text().splitlines() if l.strip()]
    allp = [(s, p) for s in splits for p in splits[s]]
    with ThreadPoolExecutor(48) as ex:
        sizes = list(ex.map(lambda sp: size_of(sp[1]), allp))
    size = {(s, p.stem): wh for (s, p), wh in zip(allp, sizes)}

    pos = sorted(p.stem for p in splits["train"] if labels[("train", p.stem)])
    bg = sorted(p.stem for p in splits["train"] if not labels[("train", p.stem)])
    e1_imgs = set(e1_by_img)
    assert e1_imgs <= set(pos), f"{len(e1_imgs - set(pos))} E1 images are not positive train images"
    hard_pool = [s for s in bg if s in conf_imgs]
    pos_bins = Counter(aspect_bin(*size[("train", s)]) for s in pos)
    # proportional allocation (largest remainder) of hard negatives to the positives' aspect-bin distribution
    quota = {b: N_HARD_NEG * pos_bins[b] / len(pos) for b in ("tall", "square", "wide")}
    alloc = {b: int(quota[b]) for b in quota}
    for b in sorted(quota, key=lambda b: quota[b] - alloc[b], reverse=True)[: N_HARD_NEG - sum(alloc.values())]:
        alloc[b] += 1
    rng = random.Random(SEED)
    neg = []
    for b in ("tall", "square", "wide"):
        pool = [s for s in hard_pool if aspect_bin(*size[("train", s)]) == b]
        neg += rng.sample(pool, alloc[b])
    neg = sorted(neg)
    train = sorted(pos + neg)
    val = sorted(p.stem for p in splits["val"])

    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    for s, stems in (("train", train), ("val", val)):
        (OUT / "images" / s).mkdir(parents=True)
        (OUT / "labels" / s).mkdir(parents=True)
        for st in stems:
            os.symlink(os.path.realpath(DS / "images" / s / f"{st}.jpg"), OUT / "images" / s / f"{st}.jpg")
            shutil.copyfile(DS / "labels" / s / f"{st}.txt", OUT / "labels" / s / f"{st}.txt")
    (OUT / "splits").mkdir()
    for s, stems in (("train", train), ("val", val)):
        (OUT / "splits" / f"{s}.txt").write_text("".join(f"{OUT}/images/{s}/{st}.jpg\n" for st in stems))
    (OUT / "dataset.yaml").write_text(
        f"path: {OUT}\ntrain: splits/train.txt\nval: splits/val.txt\nnc: 3\nnames:\n  0: knife\n  1: baseball_bat\n  2: scissors\n")

    # val GT in COCO format (category ids 1..3), images tagged with the aspect bin
    images, anns = [], []
    aid = 0
    for i, st in enumerate(val, 1):
        w, h = size[("val", st)]
        images.append({"id": i, "file_name": f"{st}.jpg", "width": w, "height": h, "aspect_bin": aspect_bin(w, h)})
        for c, cx, cy, bw, bh in labels[("val", st)]:
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            aid += 1
            anns.append({"id": aid, "image_id": i, "category_id": int(c) + 1, "bbox": [cx - bw / 2, cy - bh / 2, bw, bh],
                         "area": bw * bh, "iscrowd": 0})
    gt = {"images": images, "annotations": anns, "categories": [{"id": k + 1, "name": v} for k, v in NAMES.items()]}
    (OUT / "val_gt_coco.json").write_text(json.dumps(gt))
    meta = {"train": {st: {"w": size[("train", st)][0], "h": size[("train", st)][1], "bin": aspect_bin(*size[("train", st)]),
                           "n_gt": len(labels[("train", st)]), "n_e1": len(e1_by_img.get(st, [])), "hard_negative": st in set(neg)}
                      for st in train},
            "val": {st: {"w": size[("val", st)][0], "h": size[("val", st)][1], "bin": aspect_bin(*size[("val", st)]),
                         "n_gt": len(labels[("val", st)])} for st in val}}
    (OUT / "image_meta.json").write_text(json.dumps(meta))

    def bins(split, stems, key=None):
        c = Counter()
        for st in stems:
            c[aspect_bin(*size[(split, st)])] += 1 if key is None else key(st)
        return dict(c)

    man = {
        "name": "COCO-Handheld-Curated (E3)", "seed": SEED, "source_dataset": str(DS), "evidence_bank_sha256": BANK_SHA,
        "aspect_bin_rule": "ar=width/height; tall: ar<0.9; square: 0.9<=ar<=1.1; wide: ar>1.1",
        "source_train_images": len(splits["train"]), "source_train_positive_images": len(pos), "source_train_background_images": len(bg),
        "hard_negative_pool (background with >=1 human confounder object)": len(hard_pool),
        "train_images": len(train), "train_positive_images": len(pos), "train_hard_negative_images": len(neg),
        "train_gt_boxes": sum(len(labels[("train", s)]) for s in pos),
        "train_gt_boxes_by_class": dict(Counter(NAMES[int(l[0])] for s in pos for l in labels[("train", s)])),
        "e1_rows_in_bank": n_e1_all, "e1_box_eligible_rows_preserved": sum(len(v) for v in e1_by_img.values()),
        "e1_cls_eligible_rows_preserved": sum(c for v in e1_by_img.values() for _, c in v),
        "images_with_e1_rows": len(e1_imgs),
        "train_images_by_bin": bins("train", train), "train_positive_images_by_bin": dict(pos_bins),
        "source_train_images_by_bin": bins("train", [p.stem for p in splits["train"]]),
        "hard_negative_by_bin": alloc,
        "e1_rows_by_bin": bins("train", sorted(e1_imgs), key=lambda st: len(e1_by_img[st])),
        "val_images": len(val), "val_gt_boxes": len(anns),
        "val_gt_boxes_by_class": dict(Counter(NAMES[a["category_id"] - 1] for a in anns)),
        "val_images_by_bin": bins("val", val), "val_gt_boxes_by_bin": bins("val", val, key=lambda st: len(labels[("val", st)])),
        "sha256": {f: sha_file(OUT / f) for f in ("splits/train.txt", "splits/val.txt", "dataset.yaml", "val_gt_coco.json", "image_meta.json")},
        "labels_train_concat_sha256": hashlib.sha256("".join(f"{s}\n{(OUT / 'labels/train' / (s + '.txt')).read_text()}" for s in train).encode()).hexdigest(),
        "labels_val_concat_sha256": hashlib.sha256("".join(f"{s}\n{(OUT / 'labels/val' / (s + '.txt')).read_text()}" for s in val).encode()).hexdigest(),
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
