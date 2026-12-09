# -*- coding: utf-8 -*-
"""
新版标注数据包（htf）上的六方法端到端评测。

与 rag.evaluate 的差异：
  1) 支持 htf_test.jsonl（test_internal + test_external + test_unanswerable 合并，209 题）；
  2) 可答/不可答分开统计：可答题算检索与证据类指标，不可答题算拒答正确率；
  3) 追加 RefCoverage（参考答案实体覆盖率）与 Fabricated（编造温度阈值）；
  4) 逐条结果保留 split_origin / task_type，便于分来源、分题型汇总。

用法（在 tomato_rag_dataset/scripts 下）：
  python -m htf_eval --split test --methods naive,ours
  python -m htf_eval --split test --generate --out htf_test
"""
import argparse
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag.dataset import load_kg                     # noqa: E402
from rag.retrieve import Retriever                  # noqa: E402
from rag.generate import QwenGenerator              # noqa: E402
from rag.grounded import (build_entity_dict, extract_mentions,  # noqa: E402
                          evidence_names, entity_groundedness)
from rag.evaluate import score, recall_at, provenance_coverage  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs", "eval")

REFUSAL_MARKERS = ["证据不足", "不足", "无法确定", "无法判断", "无法得知", "无法回答", "无法给出",
                   "无法提供", "无法获取", "缺少", "缺失", "未提供", "未给出", "未包含",
                   "未涵盖", "未涉及", "未收录", "没有相关", "无相关", "不能确定", "不确定",
                   "需查阅", "建议咨询"]
TEMP_RE = re.compile(r"\d+\s*(?:℃|°C|摄氏度|度以上|度以下)")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def ref_mentions(answer, ent_all):
    return extract_mentions(answer or "", ent_all)


def is_refusal(text):
    if not text:
        return 0.0
    return 1.0 if any(m in text for m in REFUSAL_MARKERS) else 0.0


def fabricated_threshold(text, evidence_text_all):
    """答案给出的温度阈值是否在证据里找不到（编造）。"""
    if not text:
        return 0.0
    hits = [m.group(0).replace(" ", "") for m in TEMP_RE.finditer(text)]
    if not hits:
        return 0.0
    ev = (evidence_text_all or "").replace(" ", "")
    return 0.0 if any(h in ev for h in hits) else 1.0


def ENT_CACHE(kg):
    """全部实体名 -> 类型（用于参考答案实体抽取）。"""
    d = {}
    for e in kg.entities.values():
        if e.get("name") and len(e["name"]) >= 2:
            d.setdefault(e["name"], e.get("type"))
    return d


def seed_names(kg, question):
    """问题中链接到的诊断类实体名（作为重排的主语锚定集合，与图谱通道种子口径一致）。"""
    links = kg.link(question, topk=8)
    seeds = [(eid, sc) for eid, sc, _ in links if kg.entity_type(eid) in Retriever.DIAG_TYPES]
    if not seeds:
        seeds = [(eid, sc) for eid, sc, _ in links]
    return {kg.entity_name(eid) for eid, _ in seeds}


def run(method, questions, retriever, generator, ent_dict, ent_all):
    kg = retriever.g
    rows = []
    for q in questions:
        seeds = seed_names(kg, q["question"])
        t0 = time.perf_counter()
        res = retriever.search_by_method(method, q["question"], q_type=q.get("q_type"),
                                         task_type=q.get("task_type"), seed_names=seeds)
        t1 = time.perf_counter()
        retrieved = [r["tid"] for r in res["results"]]
        gold = q["key_triple_ids"]
        row = {
            "qid": q["qid"], "method": method, "q_type": q["q_type"],
            "task_type": q["task_type"], "split_origin": q["split_origin"],
            "answerable": q["answerable"], "question": q["question"],
            "retrieved": retrieved, "gold": gold, "fused": res["fused"],
            "provenance_coverage": provenance_coverage(res["results"]),
            "t_retr": round((t1 - t0) * 1000, 1),
        }
        if q["answerable"]:
            m = score(retrieved, gold)
            row.update({k: m[k] for k in ["recall", "precision", "f1", "hit_at", "mrr"]})
            row["recall@10"] = round(recall_at(res["fused"], gold, 10), 4)
        else:
            row.update({"recall": None, "precision": None, "f1": None,
                        "hit_at": None, "mrr": None, "recall@10": None})

        if generator is not None:
            t2 = time.perf_counter()
            gen = generator.generate(q["question"], q["q_type"], res["results"])
            t3 = time.perf_counter()
            ans = gen["answer"]
            row["answer"] = ans
            row["used_tids"] = gen["used_tids"]
            row["t_gen"] = round((t3 - t2) * 1000, 1)
            row["answer_len"] = len(ans or "")
            ev_names = evidence_names(res["results"])
            ev_text = " ".join(r["triple"].get("evidence_span", "") for r in res["results"])
            row.update(entity_groundedness(ans, res["results"], ent_dict))
            row["refusal"] = is_refusal(ans)
            row["fabricated"] = fabricated_threshold(ans, ev_text)
            row["refusal_ok"] = (None if q["answerable"]
                                 else float(row["refusal"] == 1.0 and row["fabricated"] == 0.0))
            if q["answerable"]:
                ref = ref_mentions(q.get("answer"), ent_all)
                hit = {x for x in ref if x in (ans or "")}
                row["ecr"] = round(len(ref & ev_names) / len(ref), 4) if ref else 1.0
                row["refcov"] = round(len(hit) / len(ref), 4) if ref else None
                row["trace"] = (round(len(set(gen["used_tids"]) & set(gold)) / len(gen["used_tids"]), 4)
                                if gen["used_tids"] else 0.0)
            else:
                row["ecr"] = None
                row["refcov"] = None
                row["trace"] = None
        rows.append(row)
    return rows


def agg(rows):
    def mean(k, sub=None):
        pool = sub if sub is not None else rows
        vals = [r.get(k) for r in pool if r.get(k) is not None]
        return round(statistics.mean(vals), 4) if vals else None

    ansr = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    out = {
        "n": len(rows), "n_answerable": len(ansr), "n_unanswerable": len(unans),
        "Precision@3": mean("precision"), "Recall@3": mean("recall"),
        "Recall@10": mean("recall@10"), "F1@3": mean("f1"), "Hit@3": mean("hit_at"),
        "MRR": mean("mrr"), "SourceCoverage": mean("provenance_coverage"),
        "Trace": mean("trace"), "ESR": mean("esr"), "UER": mean("uer"),
        "ECR": mean("ecr"), "RefCoverage": mean("refcov"),
        "RefusalAcc": mean("refusal_ok"), "Fabricated": mean("fabricated", unans),
        "AnswerLen": round(statistics.mean([r["answer_len"] for r in rows if r.get("answer_len") is not None]), 1)
        if any(r.get("answer_len") is not None for r in rows) else None,
        "LatencyRetr_ms": round(statistics.mean([r["t_retr"] for r in rows]), 1),
    }
    gens = [r["t_gen"] for r in rows if r.get("t_gen") is not None]
    out["LatencyGen_ms"] = round(statistics.mean(gens), 1) if gens else None
    out["Latency_ms"] = round(statistics.mean([r["t_retr"] + r.get("t_gen", 0.0) for r in rows]), 1)
    # 分来源
    out["by_split"] = {sp: {
        "n": len([r for r in rows if r["split_origin"] == sp]),
        "F1@3": mean("f1", [r for r in rows if r["split_origin"] == sp]),
        "ESR": mean("esr", [r for r in rows if r["split_origin"] == sp]),
        "ECR": mean("ecr", [r for r in rows if r["split_origin"] == sp]),
        "RefusalAcc": mean("refusal_ok", [r for r in rows if r["split_origin"] == sp]),
    } for sp in sorted({r["split_origin"] for r in rows})}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="htf")
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", default="naive,ms_graphrag,lightrag,hybridrag,crop_graphrag,ours")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    kg = load_kg(args.source)
    retriever = Retriever(kg, top_k=args.top_k, cache_tag=f"{args.source}_full")
    qs = load_jsonl(os.path.join(DATA, "split", f"htf_{args.split}.jsonl"))
    if args.limit:
        qs = qs[:args.limit]
    generator = QwenGenerator(model=args.model, dry_run=not args.generate)
    ent_dict = build_entity_dict(kg)
    ent_all = ENT_CACHE(kg)

    out_dir = os.path.join(OUT, args.out or f"htf_{args.split}")
    os.makedirs(out_dir, exist_ok=True)
    summary = {"source": args.source, "split": args.split, "n": len(qs),
               "generate": args.generate, "kg_entities": len(kg.entities),
               "kg_triples": len(kg.triples), "methods": {}}

    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        t0 = time.perf_counter()
        rows = run(method, qs, retriever, generator, ent_dict, ent_all)
        with open(os.path.join(out_dir, f"results_{method}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        a = agg(rows)
        a["wall_s"] = round(time.perf_counter() - t0, 1)
        summary["methods"][method] = a
        print(f"[{method:<14}] n={a['n']} F1@3={a['F1@3']} P@3={a['Precision@3']} "
              f"ESR={a['ESR']} ECR={a['ECR']} Trace={a['Trace']} "
              f"RefCov={a['RefCoverage']} Refusal={a['RefusalAcc']} "
              f"Lat={a['Latency_ms']} ({a['wall_s']}s)", flush=True)

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("saved", out_dir)


if __name__ == "__main__":
    main()
