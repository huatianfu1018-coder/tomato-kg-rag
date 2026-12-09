# -*- coding: utf-8 -*-
"""
表10 平均延迟实测计时。

口径（对齐表13 注：端到端平均耗时，不含模型加载）：
  - Retriever 初始化（含全量文档嵌入缓存命中）与 Generator 构造均在计时外完成；
  - 每条问题分别计时检索段 search_by_method 与生成段 generator.generate；
  - e2e_ms = 检索 + 生成；生成失败条目剔除其生成延迟，但 e2e 仍计入；
  - 正式统计前先用 ours 跑 1 条预热 Ollama，预热条不计入。

落盘：outputs/eval/<source>_<split>/timing_summary.json 与 timing_rows_<method>.jsonl。
"""
import argparse, json, os, statistics, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.dataset import load_kg
from rag.retrieve import Retriever
from rag.generate import QwenGenerator

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs", "eval")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def mean(vs):
    return round(statistics.mean(vs), 1) if vs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["seed", "full"], default="seed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--methods", default="")
    args = ap.parse_args()

    qa_p = os.path.join(DATA, "split", f"qa_{args.split}.jsonl")
    kg = load_kg(args.source, reviewed_only=False)
    cache_tag = f"{args.source}_full"
    retriever = Retriever(kg, top_k=args.top_k, cache_tag=cache_tag)
    questions = load_jsonl(qa_p)
    generator = QwenGenerator(model=args.model, dry_run=False)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()] or retriever.METHODS

    # 预热 Ollama（不计入统计）
    w = questions[0]
    wr = retriever.search_by_method("ours", w["question"])
    generator.generate(w["question"], w["q_type"], wr["results"])

    out_dir = os.path.join(OUT, f"{args.source}_{args.split}")
    os.makedirs(out_dir, exist_ok=True)
    summary = {"source": args.source, "split": args.split, "model": args.model,
               "top_k": args.top_k, "kg_triples": len(kg.triples),
               "note": "端到端平均耗时不含模型加载；预热1条不计入；生成失败条目剔除生成延迟",
               "methods": {}}

    for method in methods:
        rows = []
        for q in questions:
            t0 = time.perf_counter()
            res = retriever.search_by_method(method, q["question"])
            t1 = time.perf_counter()
            gen = generator.generate(q["question"], q["q_type"], res["results"])
            t2 = time.perf_counter()
            failed = bool(gen.get("error")) or gen["answer"].startswith("[生成失败]")
            rows.append({
                "qid": q["qid"], "method": method,
                "retrieve_ms": round((t1 - t0) * 1000, 1),
                "generate_ms": None if failed else round((t2 - t1) * 1000, 1),
                "e2e_ms": round((t2 - t0) * 1000, 1),
                "failed": failed,
            })
        retr = [r["retrieve_ms"] for r in rows]
        gen = [r["generate_ms"] for r in rows if r["generate_ms"] is not None]
        e2e = [r["e2e_ms"] for r in rows]
        summary["methods"][method] = {
            "n": len(rows), "n_failed": sum(1 for r in rows if r["failed"]),
            "retrieve_ms": mean(retr), "generate_ms": mean(gen), "e2e_ms": mean(e2e),
        }
        with open(os.path.join(out_dir, f"timing_rows_{method}.jsonl"),
                  "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(os.path.join(out_dir, "timing_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"数据源={args.source} split={args.split} 问题数={len(questions)}")
    print(f"{'方法':<14}{'检索/ms':>10}{'生成/ms':>10}{'端到端/ms':>12}{'失败':>6}")
    for m, a in summary["methods"].items():
        print(f"{m:<14}{a['retrieve_ms']:>10}{str(a['generate_ms']):>10}"
              f"{a['e2e_ms']:>12}{a['n_failed']:>6}")
    print(f"\n结果: {out_dir}")


if __name__ == "__main__":
    main()
