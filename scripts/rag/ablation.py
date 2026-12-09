# -*- coding: utf-8 -*-
"""
模块消融实验入口（对齐论文表 11）。

六组变体在同一知识库、同一嵌入与同一基座模型下，仅切换 通道/重排/路由/溯源 四个开关：

| 变体 key        | 双通道召回 | 统一重排序 | 智能路由 | 溯源绑定 |
|-----------------|:---:|:---:|:---:|:---:|
| full            |  √  |  √  |  √  |  √  |
| wo_graph        |  ×  |  √  |  √  |  √  |
| wo_rerank       |  √  |  ×  |  √  |  √  |
| wo_routing      |  √  |  √  |  ×  |  √  |
| wo_provenance   |  √  |  √  |  √  |  ×  |
| wo_all          |  ×  |  ×  |  ×  |  ×  |

指标口径与 rag.evaluate 一致：Recall@3/10、Precision@3、Hit@3、MRR、SourceCoverage；
--generate 时追加规则近似 DiagnosticAcc 与 Trace。结果落 outputs/eval/ablation/。

用法（在 scripts/ 目录下）:
  python -m rag.ablation --split test
  python -m rag.ablation --split test --generate
  python -m rag.ablation --source full --split val --reviewed-only --generate
"""
import argparse, json, os, sys, statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.dataset import load_kg
from rag.retrieve import Retriever
from rag.generate import QwenGenerator
from rag.evaluate import (score, recall_at, provenance_coverage, gold_diseases,
                          diagnostic_correct, trace_hit, load_jsonl)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs", "eval", "ablation")

# 变体开关配置：检索 use_graph/use_rerank；生成 use_routing/use_provenance
VARIANTS = {
    "full":          {"label": "完整模型",        "use_graph": True,  "use_rerank": True,  "use_routing": True,  "use_provenance": True},
    "wo_graph":      {"label": "w/o 图谱通道",    "use_graph": False, "use_rerank": True,  "use_routing": True,  "use_provenance": True},
    "wo_rerank":     {"label": "w/o 统一重排序",  "use_graph": True,  "use_rerank": False, "use_routing": True,  "use_provenance": True},
    "wo_routing":    {"label": "w/o 智能路由",    "use_graph": True,  "use_rerank": True,  "use_routing": False, "use_provenance": True},
    "wo_provenance": {"label": "w/o 溯源绑定",    "use_graph": True,  "use_rerank": True,  "use_routing": True,  "use_provenance": False},
    "wo_all":        {"label": "w/o 全部模块",    "use_graph": False, "use_rerank": False, "use_routing": False, "use_provenance": False},
}


def run_variant(cfg, questions, retriever, generator, top_k):
    kg = retriever.g
    rows = []
    for q in questions:
        res = retriever.search_ablation(
            q["question"],
            use_graph=cfg["use_graph"], use_rerank=cfg["use_rerank"],
            q_type=q.get("q_type"))
        retrieved = [r["tid"] for r in res["results"]]
        m = score(retrieved, q["key_triple_ids"])
        row = {
            "qid": q["qid"], "variant": [k for k, v in VARIANTS.items() if v is cfg][0],
            "q_type": q["q_type"], "difficulty": q["difficulty"],
            "question": q["question"], "retrieved": retrieved, "gold": q["key_triple_ids"],
            "fused": res["fused"],
            "recall@10": round(recall_at(res["fused"], q["key_triple_ids"], 10), 4),
            "provenance_coverage": provenance_coverage(res["results"]),
            **{k: m[k] for k in ["recall", "precision", "f1", "hit_at", "mrr", "min_rank"]},
        }
        if generator is not None:
            gen = generator.generate(q["question"], q["q_type"], res["results"])
            row["answer"] = gen["answer"]
            row["used_tids"] = gen["used_tids"]
            gdis = gold_diseases(kg, q)
            row["gold_diseases"] = gdis
            row["diagnostic_correct"] = diagnostic_correct(gen["answer"], gdis)
            row["trace"] = trace_hit(gen["used_tids"], q["key_triple_ids"])
        rows.append(row)
    return rows


def aggregate(rows):
    def mean(k):
        vals = [r[k] for r in rows if r.get(k) is not None]
        return round(statistics.mean(vals), 4) if vals else None
    diag = [r["diagnostic_correct"] for r in rows if r.get("diagnostic_correct") is not None]
    return {
        "n": len(rows),
        "Recall@3": mean("recall"),
        "Recall@10": mean("recall@10"),
        "Precision@3": mean("precision"),
        "F1@3": mean("f1"),
        "Hit@3": mean("hit_at"),
        "MRR": mean("mrr"),
        "SourceCoverage": mean("provenance_coverage"),
        "DiagnosticAcc": round(statistics.mean(diag), 4) if diag else None,
        "Trace": mean("trace"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["seed", "full"], default="seed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--reviewed-only", action="store_true")
    ap.add_argument("--variants", default="", help="逗号分隔变体 key；默认全部六组")
    args = ap.parse_args()

    qa_p = os.path.join(DATA, "split", f"qa_{args.split}.jsonl")
    kg = load_kg(args.source, reviewed_only=args.reviewed_only)
    cache_tag = f"{args.source}_{'reviewed' if args.reviewed_only else 'full'}"
    retriever = Retriever(kg, top_k=args.top_k, cache_tag=cache_tag)
    questions = load_jsonl(qa_p)
    if args.limit > 0:
        questions = questions[:args.limit]

    variants = [v.strip() for v in args.variants.split(",") if v.strip()] or list(VARIANTS.keys())

    suffix = "_reviewed" if args.reviewed_only else ""
    out_dir = os.path.join(OUT, f"{args.source}_{args.split}{suffix}")
    os.makedirs(out_dir, exist_ok=True)

    summary = {"source": args.source, "split": args.split, "top_k": args.top_k,
               "generate": args.generate, "reviewed_only": args.reviewed_only,
               "kg_triples": len(kg.triples), "kg_entities": len(kg.entities),
               "variants": {}}

    for vk in variants:
        cfg = VARIANTS[vk]
        generator = QwenGenerator(model=args.model, dry_run=not args.generate,
                                  use_routing=cfg["use_routing"],
                                  use_provenance=cfg["use_provenance"])
        rows = run_variant(cfg, questions, retriever, generator, args.top_k)
        with open(os.path.join(out_dir, f"results_{vk}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        agg = aggregate(rows)
        agg["label"] = cfg["label"]
        agg["switches"] = {k: cfg[k] for k in ["use_graph", "use_rerank", "use_routing", "use_provenance"]}
        summary["variants"][vk] = agg

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"数据源={args.source}  split={args.split}  问题数={len(questions)}  "
          f"三元组={len(kg.triples)}  复核={'仅已复核' if args.reviewed_only else '全部'}  "
          f"生成={'是' if args.generate else '否(召回-only)'}")
    print(f"{'变体':<16}{'R@3':>8}{'R@10':>9}{'P@3':>8}{'F1@3':>8}{'Hit@3':>8}{'MRR':>8}"
          f"{'SrcCov':>9}{'DiagAcc':>9}{'Trace':>8}")
    for vk, agg in summary["variants"].items():
        def f(v):
            return "-" if v is None else f"{v}"
        print(f"{agg['label']:<16}{agg['Recall@3']:>8}{agg['Recall@10']:>9}"
              f"{agg['Precision@3']:>8}{agg['F1@3']:>8}{agg['Hit@3']:>8}{agg['MRR']:>8}"
              f"{agg['SourceCoverage']:>9}{f(agg['DiagnosticAcc']):>9}{f(agg['Trace']):>8}")
    print(f"\n逐条结果: {out_dir}")


if __name__ == "__main__":
    main()
