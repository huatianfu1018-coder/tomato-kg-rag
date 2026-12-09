# -*- coding: utf-8 -*-
"""按金标准条数切分难度子集（1 条 / 2 条及以上），比较六方法的检索质量。

数据来源：outputs/eval/<dir>/results_<method>.jsonl（逐题已含 retrieved/gold/f1/ecr/trace）。
输出：outputs/eval/<dir>/subset_split.json 与打印表格。

用法（在 scripts 目录下）：
  python -m htf_subset_split --dir htf_all_generate4
"""
import argparse
import json
import os
import statistics

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "eval")
METHODS = ["naive", "ms_graphrag", "lightrag", "hybridrag", "crop_graphrag", "ours"]
LABEL = {"naive": "Naive RAG", "ms_graphrag": "MS GraphRAG", "lightrag": "LightRAG",
         "hybridrag": "HybridRAG", "crop_graphrag": "Crop GraphRAG", "ours": "本文方法"}
KEYS = [("precision", "P@3"), ("recall", "R@3"), ("f1", "F1@3"),
        ("ecr", "ECR"), ("trace", "Trace"), ("mrr", "MRR")]


def load(d):
    out = {}
    for m in METHODS:
        p = os.path.join(d, f"results_{m}.jsonl")
        if not os.path.exists(p):
            continue
        rows = {}
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rows[r["qid"]] = r
        out[m] = rows
    return out


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.mean(vals), 4) if vals else None


def boot_ci(a, b, n=10000, seed=2026):
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    bs = diff[idx].mean(axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_stats(res, ours, base, key, qids):
    a, b = [], []
    for q in qids:
        ra, rb = res[ours].get(q), res[base].get(q)
        if not ra or not rb:
            continue
        va, vb = ra.get(key), rb.get(key)
        if va is None or vb is None:
            continue
        a.append(va)
        b.append(vb)
    if len(a) < 5:
        return None
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    lo, hi = boot_ci(a, b)
    return {"delta": round(float(a.mean() - b.mean()), 4),
            "ci95": [round(lo, 4), round(hi, 4)], "n": len(a)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="htf_all_generate4")
    args = ap.parse_args()
    d = args.dir if os.path.isabs(args.dir) else os.path.join(OUT, args.dir)
    res = load(d)
    if "ours" not in res:
        raise SystemExit("缺少 results_ours.jsonl")

    buckets = {"g1": [], "g2p": []}
    for qid, r in res["ours"].items():
        if not r.get("answerable"):
            continue
        g = len(r.get("gold") or [])
        if g <= 1:
            buckets["g1"].append(qid)
        else:
            buckets["g2p"].append(qid)

    out = {"dir": d, "n_answerable": sum(len(v) for v in buckets.values()),
           "n_g1": len(buckets["g1"]), "n_g2p": len(buckets["g2p"]), "buckets": {}}

    for name, qids in buckets.items():
        blk = {"n": len(qids), "methods": {}}
        print(f"\n=== {name}  n={len(qids)} ===")
        print(f"{'方法':<14}" + "".join(f"{lab:>9}" for _, lab in KEYS))
        for m in METHODS:
            if m not in res:
                continue
            ms = {k: mean([res[m][q].get(k) for q in qids if q in res[m]]) for k, _ in KEYS}
            blk["methods"][m] = ms
            print(f"{LABEL[m]:<14}" + "".join(
                f"{(ms[k]*100 if ms[k] is not None else float('nan')):>9.2f}" for k, _ in KEYS))
        blk["deltas"] = {}
        for base in ("naive", "hybridrag"):
            if base in res:
                blk["deltas"][base] = {k: paired_stats(res, "ours", base, k, qids) for k, _ in KEYS}
        out["buckets"][name] = blk

    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "subset_split.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n--- 差值（百分点，本文方法 − 基线） ---")
    for name, blk in out["buckets"].items():
        for base, dd in blk["deltas"].items():
            row = {k: (round(v["delta"] * 100, 2) if v else None) for k, v in dd.items()}
            print(f"{name} vs {base}: {row}")
    print("saved", os.path.join(d, "subset_split.json"))


if __name__ == "__main__":
    main()
