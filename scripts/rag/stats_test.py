# -*- coding: utf-8 -*-
"""
配对显著性检验：ours vs 各基线（逐题配对）。

对每个指标（F1@3、Precision@3、ESR、Trace）计算：
  - 均值差 Δ = mean(ours) - mean(baseline)
  - 配对 bootstrap 95% 置信区间（10000 次重采样）
  - Wilcoxon 符号秩检验 p 值（scipy）
  - Holm-Bonferroni 多重比较校正后的 p
输出 outputs/eval/<dir>/stats.json，并把显著性标记写回文本。
"""
import argparse, json, os, sys, statistics
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
METRICS = ["f1", "precision", "recall", "esr", "ecr", "trace", "refcov", "refusal_ok"]
NBOOT = 10000
SEED = 2026


def load(d):
    out = {}
    for fn in os.listdir(d):
        if fn.startswith("results_") and fn.endswith(".jsonl"):
            m = fn[len("results_"):-len(".jsonl")]
            out[m] = {json.loads(x)["qid"]: json.loads(x)
                      for x in open(os.path.join(d, fn), encoding="utf-8") if x.strip()}
    return out


def paired(rows_a, rows_b, key):
    qids = sorted(set(rows_a) & set(rows_b))
    a, b = [], []
    for q in qids:
        va, vb = rows_a[q].get(key), rows_b[q].get(key)
        if va is None or vb is None:
            continue
        a.append(float(va)); b.append(float(vb))
    return np.array(a), np.array(b)


def boot_ci(a, b, nboot=NBOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    d = a - b
    n = len(d)
    idx = rng.integers(0, n, size=(nboot, n))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals):
    order = np.argsort(pvals)
    out = [0.0] * len(pvals)
    m = len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        adj = pvals[i] * (m - rank)
        running = max(running, min(1.0, adj))
        out[i] = running
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="结果目录，如 outputs/eval/seed_eval100")
    ap.add_argument("--reference", default="ours")
    args = ap.parse_args()
    d = args.dir if os.path.isabs(args.dir) else os.path.join(ROOT, args.dir)
    res = load(d)
    ref = res[args.reference]
    stats = {"dir": d, "n": len(ref), "reference": args.reference, "comparisons": {}}
    for metric in METRICS:
        ms = {"name": metric, "vs": {}, "p_holm": {}}
        vs = [m for m in res if m != args.reference and any(r.get(metric) is not None for r in res[m].values())]
        raw_p, keys = [], []
        for m in vs:
            a, b = paired(ref, res[m], metric)
            if len(a) < 5:
                continue
            diff = float(a.mean() - b.mean())
            lo, hi = boot_ci(a, b)
            try:
                p = float(wilcoxon(a, b).pvalue) if (a != b).any() else 1.0
            except ValueError:
                p = 1.0
            ms["vs"][m] = {"ours": round(float(a.mean()), 4), "base": round(float(b.mean()), 4),
                           "delta": round(diff, 4), "ci95": [round(lo, 4), round(hi, 4)],
                           "p_raw": round(p, 6), "n_pairs": int(len(a))}
            raw_p.append(p); keys.append(m)
        if keys:
            for m, ph in zip(keys, holm(raw_p)):
                ms["vs"][m]["p_holm"] = round(ph, 6)
                ms["vs"][m]["sig"] = ("显著" if ph < 0.05 else "不显著")
        stats["comparisons"][metric] = ms

    p = os.path.join(d, "stats.json")
    json.dump(stats, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"n={stats['n']}  参照={args.reference}\n")
    for metric, ms in stats["comparisons"].items():
        print(f"--- {metric} ---")
        for m, v in ms["vs"].items():
            print(f"  {m:<14} {v['ours']:.4f} vs {v['base']:.4f}  Δ={v['delta']:+.4f} "
                  f"CI[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] p={v['p_raw']:.4f} "
                  f"p_holm={v['p_holm']:.4f} {v['sig']}")
    print(f"\n写出: {p}")


if __name__ == "__main__":
    main()
