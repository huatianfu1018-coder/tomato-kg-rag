# -*- coding: utf-8 -*-
"""4.5 节参数敏感性：在验证集（89 题）上对 mu / lam / hop / N 做检索层扫描，只算检索 F1@3。"""
import json
import os
import sys
import statistics

ROOT = r"C:\Users\Administrator\Doubao\chats\2026-12-03\new-chat-1\tomato_rag_dataset"
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from htf_eval import load_kg, seed_names          # noqa: E402
from rag.retrieve import Retriever                # noqa: E402
from rag.evaluate import score                    # noqa: E402

DATA = os.path.join(ROOT, "data")
OUT = os.path.join(r"C:\Users\Administrator\Doubao\chats\2026-12-03\new-chat-1\tomato_rag_work",
                   "sweep_params.json")


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    kg = load_kg("htf")
    qs = [q for q in load_jsonl(os.path.join(DATA, "split", "htf_val.jsonl")) if q.get("answerable")]
    seeds = [seed_names(kg, q["question"]) for q in qs]
    print(f"val answerable = {len(qs)}", flush=True)
    res = {}
    grid = []
    for mu in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        grid.append(("mu", mu, dict(mu=mu)))
    for lam in [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]:
        grid.append(("lam", lam, dict(lam=lam)))
    for hop in [1, 2, 3]:
        grid.append(("hop", hop, dict(hop=hop)))
    for n in [5, 10, 15, 20]:
        grid.append(("N", n, dict(n_candidate=n)))
    for name, val, kw in grid:
        r = Retriever(kg, top_k=3, cache_tag="htf_full", **kw)
        f1s = []
        for q, sd in zip(qs, seeds):
            got = [x["tid"] for x in r.search_by_method(
                "ours", q["question"], q_type=q.get("q_type"),
                task_type=q.get("task_type"), seed_names=sd)["results"]]
            f1s.append(score(got, q["key_triple_ids"])["f1"])
        res.setdefault(name, {})[str(val)] = round(statistics.mean(f1s), 4)
        print(name, val, res[name][str(val)], flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
