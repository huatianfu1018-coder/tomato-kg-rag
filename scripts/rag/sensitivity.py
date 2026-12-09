# -*- coding: utf-8 -*-
"""4.5 超参数敏感性：μ / λ / k / N 单参数扫描（种子库验证集，无生成）"""
import json, os, sys, statistics, time

ROOT = r"C:\Users\Administrator\Doubao\chats\2026-12-03\new-chat-1\tomato_rag_dataset"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from rag.dataset import load_kg
from rag.retrieve import Retriever

DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs", "eval", "sensitivity")


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def recall_at(cands, gold, k):
    gold = set(gold)
    return len({t for t in cands[:k] if t in gold}) / len(gold) if gold else 0.0


qs = [q for q in load_jsonl(os.path.join(DATA, "split", "qa_val.jsonl")) if not q.get("external")][:16]
print("questions", len(qs), "gold sizes", [len(q["key_triple_ids"]) for q in qs][:5])

kg = load_kg("seed")
rt = Retriever(kg, top_k=3, cache_tag="seed_full")


def run(mu=None, hop=None, lam=None, n=None, label=""):
    if mu is not None:
        rt.mu = mu
    if hop is not None:
        rt.hop = hop
    if lam is not None:
        rt.lam = lam
    if n is not None:
        rt.N = n
    t0 = time.perf_counter()
    r3, r5, r10, f1, hit = [], [], [], [], []
    for q in qs:
        res = rt.search_by_method("ours", q["question"])
        fused = res["fused"]
        gold = q["key_triple_ids"]
        retrieved = [r["tid"] for r in res["results"]]
        h = [t for t in retrieved if t in set(gold)]
        rec = len(h) / len(gold)
        pre = len(h) / len(retrieved) if retrieved else 0.0
        f1.append(2 * rec * pre / (rec + pre) if (rec + pre) else 0.0)
        r3.append(recall_at(fused, gold, 3))
        r5.append(recall_at(fused, gold, 5))
        r10.append(recall_at(fused, gold, 10))
        hit.append(1.0 if h else 0.0)
    dt = (time.perf_counter() - t0) / len(qs) * 1000
    return {"config": label, "mu": rt.mu, "lam": rt.lam, "k": rt.hop, "N": rt.N,
            "R@3": round(statistics.mean(r3), 4), "R@5": round(statistics.mean(r5), 4),
            "R@10": round(statistics.mean(r10), 4), "F1@3": round(statistics.mean(f1), 4),
            "Hit@3": round(statistics.mean(hit), 4), "retrieval_ms": round(dt, 1)}


os.makedirs(OUT, exist_ok=True)
records = []
base = run(mu=0.6, hop=2, lam=1.0, label="baseline μ0.60 λ1.00 k2 N10")
print("baseline", base)
records.append(base)

for v in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
    records.append(run(mu=v, label="μ=%.2f" % v))

for v in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00]:
    records.append(run(lam=v, label="λ=%.2f" % v))

for v in [1, 2, 3]:
    records.append(run(hop=v, label="k=%d" % v))

for v in [5, 10, 15, 20]:
    records.append(run(n=v, label="N=%d" % v))

json.dump(records, open(os.path.join(OUT, "sensitivity.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
for r in records:
    print("%-22s R@3 %.4f  R@5 %.4f  R@10 %.4f  F1 %.4f  Hit %.4f  %sms" % (
        r["config"], r["R@3"], r["R@5"], r["R@10"], r["F1@3"], r["Hit@3"], r["retrieval_ms"]))
