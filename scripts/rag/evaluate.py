# -*- coding: utf-8 -*-
"""
对比实验评测入口。

六类可落地方法（本机内存图谱 + BGE-M3 上的策略近似复刻，口径见 outputs/eval/EXPERIMENT_NOTES）：
  - ours          ：双通道（图谱 + BGE-M3 稠密语义）→ RRF 融合 → 规则重排
  - naive         ：纯语义稠密召回，无图谱邻接（Naive RAG）
  - ms_graphrag   ：实体链接二跳邻接聚簇社区近似
  - lightrag      ：低层一跳邻接 + 高层病害主题聚合双层合并
  - hybridrag     ：向量 + 图谱 RRF 融合，无统一重排、无任务路由
  - crop_graphrag ：实体中心一跳邻接子图检索

召回指标以金标准 key_triple_ids 为准：Recall@K、Hit@K、Precision@K、MRR；
另算来源覆盖率 SourceCoverage。默认 dry_run（不调用生成模型）；加 --generate 才调 Qwen，
并按规则近似计算诊断准确率 DiagnosticAcc 与证据绑定 Trace。
--reviewed-only 仅纳入 confidence>0 的已复核三元组，排除待复核外部条目。

用法（在 scripts/ 目录下）:
  python -m rag.evaluate --split test
  python -m rag.evaluate --split test --generate
  python -m rag.evaluate --source full --split test --reviewed-only
  python -m rag.evaluate --methods ours,naive --split test
"""
import argparse, json, os, sys, statistics, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.dataset import load_kg
from rag.retrieve import Retriever
from rag.generate import QwenGenerator
from rag.grounded import build_entity_dict, entity_groundedness

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs", "eval")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def score(retrieved, gold):
    gold = set(gold)
    hit = [t for t in retrieved if t in gold]
    n_gold = len(gold)
    recall = len(hit) / n_gold if n_gold else 0.0
    prec = len(hit) / len(retrieved) if retrieved else 0.0
    hit_at = 1.0 if hit else 0.0
    min_rank = next((i + 1 for i, t in enumerate(retrieved) if t in gold), None)
    mrr = 1.0 / min_rank if min_rank else 0.0
    f1 = 2 * recall * prec / (recall + prec) if (recall + prec) > 0 else 0.0
    return {"hit": hit, "recall": recall, "precision": prec,
            "f1": f1, "hit_at": hit_at, "mrr": mrr, "min_rank": min_rank}


def recall_at(candidates, gold, k=10):
    gold = set(gold)
    if not gold:
        return 0.0
    return len({t for t in candidates[:k] if t in gold}) / len(gold)


def provenance_coverage(results):
    """来源覆盖率：检索结果中同时携带 source_id 与 evidence_span 的三元组占比。"""
    if not results:
        return 0.0
    ok = sum(1 for r in results
             if r["triple"].get("source_id") and r["triple"].get("evidence_span"))
    return round(ok / len(results), 4)


def gold_diseases(kg, q):
    """标准答案中出现的图谱病害实体名（诊断准确率判定参照）。"""
    ans = q.get("answer", "")
    return [e["name"] for e in kg.entities.values()
            if e["type"] == "病害" and e["name"] and e["name"] in ans]


def diagnostic_correct(answer, gold_disease):
    """病害名包含匹配；答案为空或无参照病害名时返回 None（不可判定）。"""
    if not answer or not gold_disease:
        return None
    return float(any(d in answer for d in gold_disease))


def trace_hit(used_tids, gold):
    """证据绑定命中率（Trace 近似）：答案引用证据落在金标准三元组的比例。"""
    used, gold = set(used_tids or []), set(gold or [])
    if not used:
        return 0.0
    return round(len(used & gold) / len(used), 4)


def run_method(method, questions, retriever, generator, top_k, ent_dict=None):
    kg = retriever.g
    if ent_dict is None:
        ent_dict = build_entity_dict(kg)
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        res = retriever.search_by_method(method, q["question"], q_type=q.get("q_type"))
        t1 = time.perf_counter()
        retrieved = [r["tid"] for r in res["results"]]
        m = score(retrieved, q["key_triple_ids"])
        row = {
            "qid": q["qid"], "method": method, "q_type": q["q_type"],
            "difficulty": q["difficulty"], "question": q["question"],
            "retrieved": retrieved, "gold": q["key_triple_ids"],
            "fused": res["fused"],
            "recall@10": round(recall_at(res["fused"], q["key_triple_ids"], 10), 4),
            "vector_rank": res["vector_rank"], "graph_rank": res["graph_rank"],
            "provenance_coverage": provenance_coverage(res["results"]),
            "t_retr": round((t1 - t0) * 1000, 1),
            **{k: m[k] for k in ["recall", "precision", "f1", "hit_at", "mrr", "min_rank"]},
        }
        if generator is not None:
            t2 = time.perf_counter()
            gen = generator.generate(q["question"], q["q_type"], res["results"])
            t3 = time.perf_counter()
            row["answer"] = gen["answer"]
            row["used_tids"] = gen["used_tids"]
            row["t_gen"] = round((t3 - t2) * 1000, 1)
            row["answer_len"] = len(gen["answer"] or "")
            gdis = gold_diseases(kg, q)
            row["gold_diseases"] = gdis
            row["diagnostic_correct"] = diagnostic_correct(gen["answer"], gdis)
            row["trace"] = trace_hit(gen["used_tids"], q["key_triple_ids"])
            row.update(entity_groundedness(gen["answer"], res["results"], ent_dict))
        rows.append(row)
    return rows


def aggregate(rows):
    def mean(k):
        vals = [r[k] for r in rows if r.get(k) is not None]
        return round(statistics.mean(vals), 4) if vals else None

    def mean_raw(k):
        vals = [r[k] for r in rows if r.get(k) is not None]
        return round(statistics.mean(vals), 1) if vals else None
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
        "ESR": mean("esr"),
        "UER": mean("uer"),
        "UnsupDisease": mean("unsup_disease"),
        "DoseUER": mean("dose_uer"),
        "AnswerLen": mean_raw("answer_len"),
        "Latency_ms": round((statistics.mean([r["t_retr"] + r.get("t_gen", 0.0) for r in rows])), 1)
        if rows else None,
        "LatencyGen_ms": mean_raw("t_gen"),
        "LatencyRetr_ms": mean_raw("t_retr"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["seed", "full", "leafref"], default="seed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--reviewed-only", action="store_true",
                    help="仅纳入 confidence>0 的已复核三元组，排除待复核外部条目(S004/XT)")
    ap.add_argument("--exclude-external", action="store_true",
                    help="排除 external=True 的外部 QA；种子已复核口径评测时开启，避免金标准三元组在种子图谱缺失")
    ap.add_argument("--qa-scope", choices=["all", "leaf-external"], default="all",
                    help="all=全部题；leaf-external=仅叶部候选外部题（参考口径评测用）")
    ap.add_argument("--methods", default="",
                    help="逗号分隔的方法名；默认跑全部：naive,ms_graphrag,lightrag,"
                         "hybridrag,crop_graphrag,ours")
    args = ap.parse_args()

    qa_p = os.path.join(DATA, "split", f"qa_{args.split}.jsonl")

    kg = load_kg(args.source, reviewed_only=args.reviewed_only)
    cache_tag = f"{args.source}_{'reviewed' if args.reviewed_only else 'full'}"
    retriever = Retriever(kg, top_k=args.top_k, cache_tag=cache_tag)
    questions = load_jsonl(qa_p)
    n_total_qa = len(questions)
    if args.exclude_external:
        questions = [q for q in questions if not q.get("external")]
    if args.qa_scope == "leaf-external":
        scope_p = os.path.join(DATA, "external", "scope_leaf.json")
        leaf_qids = {q["qid"] for q in json.load(open(scope_p, encoding="utf-8"))["qa"]}
        questions = [q for q in questions if q["qid"] in leaf_qids]
    n_excluded_ext = n_total_qa - len(questions)
    if args.limit > 0:
        questions = questions[:args.limit]
    generator = QwenGenerator(model=args.model, dry_run=not args.generate)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()] or retriever.METHODS

    os.makedirs(OUT, exist_ok=True)
    suffix = "_reviewed" if args.reviewed_only else ""
    out_dir = os.path.join(OUT, f"{args.source}_{args.split}{suffix}")
    os.makedirs(out_dir, exist_ok=True)
    summary = {"source": args.source, "split": args.split, "top_k": args.top_k,
               "generate": args.generate, "reviewed_only": args.reviewed_only,
               "exclude_external": args.exclude_external, "qa_scope": args.qa_scope,
               "qa_total": n_total_qa, "qa_n": len(questions),
               "qa_excluded_external": n_excluded_ext,
               "kg_triples": len(kg.triples), "kg_entities": len(kg.entities),
               "methods": {}}

    for method in methods:
        rows = run_method(method, questions, retriever, generator, args.top_k)
        with open(os.path.join(out_dir, f"results_{method}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary["methods"][method] = aggregate(rows)
        a = summary["methods"][method]
        print(f"[done] {method:<14} F1={a['F1@3']} P@3={a['Precision@3']} "
              f"ESR={a['ESR']} Diag={a['DiagnosticAcc']} Trace={a['Trace']} "
              f"Lat={a['Latency_ms']}", flush=True)

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"数据源={args.source}  split={args.split}  问题数={len(questions)}(过滤 {n_excluded_ext}, scope={args.qa_scope})  "
          f"三元组={len(kg.triples)}  复核={'仅已复核' if args.reviewed_only else '全部'}  "
          f"生成={'是' if args.generate else '否(召回-only)'}")
    print(f"{'方法':<14}{'R@3':>8}{'R@10':>9}{'P@3':>8}{'F1@3':>8}{'Hit@3':>8}{'MRR':>8}"
          f"{'SrcCov':>9}{'DiagAcc':>9}{'Trace':>8}")
    for method, agg in summary["methods"].items():
        def f(v):
            return "-" if v is None else f"{v}"
        print(f"{method:<14}{agg['Recall@3']:>8}{agg['Recall@10']:>9}"
              f"{agg['Precision@3']:>8}{agg['F1@3']:>8}{agg['Hit@3']:>8}{agg['MRR']:>8}"
              f"{agg['SourceCoverage']:>9}{f(agg['DiagnosticAcc']):>9}{f(agg['Trace']):>8}")
    print(f"\n逐条结果: {out_dir}")


if __name__ == "__main__":
    main()
