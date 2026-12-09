# -*- coding: utf-8 -*-
"""
新版数据包（htf）上的模块消融：六变体 × E100 式端到端口径。

变体开关与 rag.ablation 一致（双通道/重排/路由/溯源），指标与 htf_eval 对齐
（P@3、F1@3、ESR、ECR、Trace、RefCoverage、RefusalAcc）。

用法（在 tomato_rag_dataset/scripts 下）：
  python -m htf_ablation --split test --generate --out htf_ablation_gen
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag.dataset import load_kg                       # noqa: E402
from rag.retrieve import Retriever                    # noqa: E402
from rag.generate import QwenGenerator                # noqa: E402
from rag.grounded import build_entity_dict, extract_mentions, evidence_names  # noqa: E402
from rag.evaluate import score, recall_at, provenance_coverage  # noqa: E402
from htf_eval import (agg, load_jsonl, is_refusal, fabricated_threshold,
                      seed_names, ENT_CACHE)          # noqa: E402

VARIANTS = {
    "full":          {"label": "完整模型",       "use_graph": True,  "use_rerank": True,  "use_routing": True,  "use_provenance": True},
    "wo_graph":      {"label": "w/o 图谱通道",   "use_graph": False, "use_rerank": True,  "use_routing": True,  "use_provenance": True},
    "wo_rerank":     {"label": "w/o 统一重排",   "use_graph": True,  "use_rerank": False, "use_routing": True,  "use_provenance": True},
    "wo_routing":    {"label": "w/o 智能路由",   "use_graph": True,  "use_rerank": True,  "use_routing": False, "use_provenance": True},
    "wo_provenance": {"label": "w/o 溯源绑定",   "use_graph": True,  "use_rerank": True,  "use_routing": True,  "use_provenance": False},
    "wo_all":        {"label": "w/o 全部模块",   "use_graph": False, "use_rerank": False, "use_routing": False, "use_provenance": False},
}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "eval")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--variants", default="")
    ap.add_argument("--out", default="htf_ablation")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    kg = load_kg("htf")
    r = Retriever(kg, top_k=args.top_k, cache_tag="htf_full")
    qs = load_jsonl(os.path.join(ROOT, "data", "split", f"htf_{args.split}.jsonl"))
    if args.limit:
        qs = qs[:args.limit]
    ent_dict = build_entity_dict(kg)
    ent_all = ENT_CACHE(kg)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()] or list(VARIANTS)

    out_dir = os.path.join(OUT, args.out)
    os.makedirs(out_dir, exist_ok=True)
    summary = {"split": args.split, "n": len(qs), "generate": args.generate,
               "kg_triples": len(kg.triples), "variants": {}}

    for vk in variants:
        cfg = VARIANTS[vk]
        gen = QwenGenerator(model=args.model, dry_run=not args.generate,
                            use_routing=cfg["use_routing"], use_provenance=cfg["use_provenance"])
        rows = []
        t0 = time.perf_counter()
        for q in qs:
            sd = seed_names(kg, q["question"])
            tr0 = time.perf_counter()
            res = r.search_ablation(q["question"], use_graph=cfg["use_graph"],
                                    use_rerank=cfg["use_rerank"], q_type=q["q_type"],
                                    task_type=q["task_type"], seed_names=sd,
                                    use_routing=cfg["use_routing"])
            tr1 = time.perf_counter()
            retrieved = [x["tid"] for x in res["results"]]
            gold = q["key_triple_ids"]
            row = {"qid": q["qid"], "variant": vk, "q_type": q["q_type"],
                   "task_type": q["task_type"], "split_origin": q["split_origin"],
                   "answerable": q["answerable"], "question": q["question"],
                   "retrieved": retrieved, "gold": gold, "fused": res["fused"],
                   "provenance_coverage": provenance_coverage(res["results"]),
                   "t_retr": round((tr1 - tr0) * 1000, 1)}
            if q["answerable"]:
                m = score(retrieved, gold)
                row.update({k: m[k] for k in ["recall", "precision", "f1", "hit_at", "mrr"]})
                row["recall@10"] = round(recall_at(res["fused"], gold, 10), 4)
            else:
                row.update({"recall": None, "precision": None, "f1": None,
                            "hit_at": None, "mrr": None, "recall@10": None})
            g = gen.generate(q["question"], q["q_type"], res["results"])
            ans = g["answer"]
            row["answer"] = ans
            row["used_tids"] = g["used_tids"]
            row["answer_len"] = len(ans or "")
            ev_names = evidence_names(res["results"])
            ev_text = " ".join(x["triple"].get("evidence_span", "") for x in res["results"])
            from rag.grounded import entity_groundedness
            row.update(entity_groundedness(ans, res["results"], ent_dict))
            row["refusal"] = is_refusal(ans)
            row["fabricated"] = fabricated_threshold(ans, ev_text)
            row["refusal_ok"] = None if q["answerable"] else float(row["refusal"] == 1.0 and row["fabricated"] == 0.0)
            if q["answerable"]:
                ref = extract_mentions(q.get("answer") or "", ent_all)
                row["ecr"] = round(len(ref & ev_names) / len(ref), 4) if ref else 1.0
                row["refcov"] = round(len({x for x in ref if x in (ans or "")}) / len(ref), 4) if ref else None
                row["trace"] = (round(len(set(g["used_tids"]) & set(gold)) / len(g["used_tids"]), 4)
                                if g["used_tids"] else 0.0)
            else:
                row.update({"ecr": None, "refcov": None, "trace": None})
            rows.append(row)

        with open(os.path.join(out_dir, f"results_{vk}.jsonl"), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        a = agg(rows)
        a["label"] = cfg["label"]
        a["switches"] = {k: cfg[k] for k in ["use_graph", "use_rerank", "use_routing", "use_provenance"]}
        a["wall_s"] = round(time.perf_counter() - t0, 1)
        summary["variants"][vk] = a
        print(f"[{cfg['label']:<14}] F1@3={a['F1@3']} ESR={a['ESR']} ECR={a['ECR']} "
              f"Trace={a['Trace']} RefCov={a['RefCoverage']} Refusal={a['RefusalAcc']} "
              f"Len={a['AnswerLen']}", flush=True)

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("saved", out_dir)


if __name__ == "__main__":
    main()
