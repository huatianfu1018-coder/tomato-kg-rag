# -*- coding: utf-8 -*-
"""μ=0 下重选重排权重，并复扫 λ / N / hop；结果落盘供论文与最终评测使用。"""
import json
import os
import statistics
import sys

ROOT = r"C:\Users\Administrator\Doubao\chats\2026-12-03\new-chat-1\tomato_rag_dataset"
WORK = r"C:\Users\Administrator\Doubao\chats\2026-12-03\new-chat-1\tomato_rag_work"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from htf_eval import load_kg, seed_names   # noqa: E402
from rag.retrieve import Retriever        # noqa: E402
from rag.evaluate import score            # noqa: E402

MU = 0.0
kg = load_kg("htf")
qs = [json.loads(l) for l in open(os.path.join(ROOT, "data", "split", "htf_val.jsonl"), encoding="utf-8")
      if l.strip()]
qs = [q for q in qs if q.get("answerable")]
SEEDS = [seed_names(kg, q["question"]) for q in qs]


def ev(r):
    f = []
    for q, sd in zip(qs, SEEDS):
        got = [x["tid"] for x in r.search_by_method(
            "ours", q["question"], q_type=q.get("q_type"),
            task_type=q.get("task_type"), seed_names=sd)["results"]]
        f.append(score(got, q["key_triple_ids"])["f1"])
    return round(statistics.mean(f), 4)


CFG = [("baseline", 0.45, 0.00, 0.35, 0.20), ("A", 0.30, 0.25, 0.25, 0.20),
       ("B", 0.25, 0.30, 0.25, 0.20), ("C", 0.20, 0.35, 0.25, 0.20),
       ("D", 0.25, 0.25, 0.30, 0.20), ("E", 0.30, 0.20, 0.30, 0.20),
       ("F0.55/0.00/0.30/0.15", 0.55, 0.00, 0.30, 0.15),
       ("G0.50/0.10/0.25/0.15", 0.50, 0.10, 0.25, 0.15)]

res = {}
for name, wp, wa, wo, wc in CFG:
    Retriever.W_PRIOR, Retriever.W_ANCHOR, Retriever.W_OVERLAP, Retriever.W_CONF = wp, wa, wo, wc
    r = Retriever(kg, top_k=3, cache_tag="htf_full", mu=MU)
    res[name] = ev(r)
    print(f"{name:<24} weights={wp}/{wa}/{wo}/{wc}  F1@3={res[name]:.4f}", flush=True)

best = max(res, key=lambda k: res[k])
wmap = {c[0]: c[1:] for c in CFG}
wp, wa, wo, wc = wmap[best]
Retriever.W_PRIOR, Retriever.W_ANCHOR, Retriever.W_OVERLAP, Retriever.W_CONF = wp, wa, wo, wc
print("BEST weights:", best, (wp, wa, wo, wc), flush=True)
json.dump({"mu": MU, "groups": res, "best": best, "weights": [wp, wa, wo, wc]},
          open(os.path.join(WORK, "tune_weights.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

out = {"mu": MU, "weights": [wp, wa, wo, wc], "lam": {}, "N": {}, "hop": {}}
for lam in [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]:
    out["lam"][str(lam)] = ev(Retriever(kg, top_k=3, cache_tag="htf_full", mu=MU, lam=lam))
    print("lam", lam, out["lam"][str(lam)], flush=True)
lam_best = max(out["lam"], key=lambda k: out["lam"][k])
for n in [5, 10, 15, 20]:
    out["N"][str(n)] = ev(Retriever(kg, top_k=3, cache_tag="htf_full", mu=MU, n_candidate=n, lam=float(lam_best)))
    print("N", n, out["N"][str(n)], flush=True)
n_best = max(out["N"], key=lambda k: out["N"][k])
for hop in [1, 2, 3]:
    out["hop"][str(hop)] = ev(Retriever(kg, top_k=3, cache_tag="htf_full", mu=MU, n_candidate=int(n_best),
                                        lam=float(lam_best), hop=hop))
    print("hop", hop, out["hop"][str(hop)], flush=True)
out["lam_best"], out["N_best"] = lam_best, n_best
json.dump(out, open(os.path.join(WORK, "lock_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("LOCKED:", out, flush=True)
