#!/usr/bin/env python3
"""E3: build the frozen keep-sets / weights for the selection arms from audit/gate_audit_rows.csv (CPU only).

All sets are subsets of the 10,476 E1 rows and are fixed for all epochs of a run.
  confsel                 top-K rows by teacher score for the GT class, K = rows the stock gate admits (budget-matched)
  uniform{70,50,25,10}_seed{s}   nested prefixes of one random.Random(s) shuffle of the sorted keys
  tallstarved50_seed{s}   50% of all rows kept, with every row on a tall image (w/h < 0.9) dropped first; the kept rows
                          are the first rows on non-tall images in the SAME shuffle order as uniform*_seed{s}
  softiou                 weight = max(0, stock gate IoU) ** GAMMA for every row (all rows stay available)
  stock_admitted          reference only (the StockGate arm applies the real gate at run time)
"""
import csv, hashlib, json, math, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as K

GAMMA = 50.0
OUT = os.path.join(K.E3, "masks")


def main():
    rows = list(csv.DictReader(open(os.path.join(K.E3, "audit/gate_audit_rows.csv"))))
    assert len(rows) == 10476
    keys = sorted((r["image_id"], int(r["query_id"])) for r in rows)
    by = {(r["image_id"], int(r["query_id"])): r for r in rows}
    n = len(keys)
    os.makedirs(OUT, exist_ok=False)
    man = {"n_rows": n, "gamma_softiou": GAMMA, "files": {}}

    def dump(name, payload, kept=None):
        p = os.path.join(OUT, name + ".json")
        json.dump(payload, open(p, "w"))
        e = {"sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
        if kept is not None:
            e["kept_rows"] = len(kept)
            e["kept_fraction"] = round(len(kept) / n, 4)
            e["kept_cls_allowed"] = sum(int(by[k]["class_kd_allowed"]) for k in kept)
            for b in ("tall", "square", "wide"):
                e[f"kept_{b}"] = sum(by[k]["aspect_bin"] == b for k in kept)
            e["kept_stockgeom_differs"] = sum(int(by[k]["stock_geometry_differs"]) for k in kept)
            e["kept_by_class"] = {c: sum(by[k]["class_id"] == c for k in kept) for c in ("0", "1", "2")}
        man["files"][name] = e

    stock = [k for k in keys if by[k]["admitted_stock"] == "1"]
    dump("stock_admitted", {"keep_keys": stock}, stock)
    legacy = [k for k in keys if by[k]["admitted_legacy"] == "1"]
    dump("legacy_admitted", {"keep_keys": legacy}, legacy)
    dump("all_rows", {"keep_keys": keys}, keys)
    conf = sorted(keys, key=lambda k: (-float(by[k]["teacher_score_for_gt_class"]), k))[: len(stock)]
    dump("confsel", {"keep_keys": sorted(conf), "min_score_kept": min(float(by[k]["teacher_score_for_gt_class"]) for k in conf)}, conf)
    w = [(k, max(0.0, float(by[k]["gate_iou_stock"])) ** GAMMA) for k in keys]
    dump("softiou", {"gamma": GAMMA, "weights": [[list(k), x] for k, x in w]})
    ws = sorted(x for _, x in w)
    man["files"]["softiou"].update({"weight_sum": sum(ws), "effective_fraction": sum(ws) / n, "weight_median": ws[n // 2],
                                    "weight_quantiles": {q: ws[min(n - 1, int(q * n))] for q in (0.05, 0.1, 0.25, 0.32, 0.4, 0.5, 0.75)},
                                    "mean_weight_stock_rejected": sum(x for k, x in w if by[k]["admitted_stock"] == "0") / (n - len(stock)),
                                    "mean_weight_stock_admitted": sum(x for k, x in w if by[k]["admitted_stock"] == "1") / len(stock)})
    for s in K.SEEDS:
        order = list(keys)
        random.Random(s).shuffle(order)
        for p in (70, 50, 25, 10):
            kept = order[: round(n * p / 100)]
            dump(f"uniform{p}_seed{s}", {"keep_keys": sorted(kept)}, kept)
        nontall = [k for k in order if by[k]["aspect_bin"] != "tall"]
        kept = nontall[: round(n * 0.5)]
        dump(f"tallstarved50_seed{s}", {"keep_keys": sorted(kept)}, kept)
    json.dump(man, open(os.path.join(OUT, "MASKS_MANIFEST.json"), "w"), indent=1)
    for k, v in man["files"].items():
        print(k, {a: b for a, b in v.items() if a != "sha256"})


if __name__ == "__main__":
    main()
