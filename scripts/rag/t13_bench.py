# -*- coding: utf-8 -*-
"""
表13 效率与可扩展性压测。

三档合成子图（10K/50K/100K，synthetic=true，仅作规模压测，不进质量评测）下，
对比 MS GraphRAG（二跳邻接聚簇）、Crop GraphRAG（一跳邻接子图）、本文方法
（二跳图谱候选 + 规则重排）的索引构建时间、查询延迟与索引体积。

口径：
  - 不调用生成模型；查询延迟为单条检索段平均耗时，不含模型加载；
  - BGE-M3 稠密通道在本压测中禁用（100K 全量编码在 CPU 不可行），
    本文方法走图谱通道 + 规则重排，与论文双通道实测口径不同，表注须注明；
  - 索引体积为图谱索引落盘序列化字节（三元组表 + 派生实体表），单位 MB；
  - 三方法共享同一内存图谱，故建图时间与索引体积同值，差异体现在查询策略。

落盘：outputs/eval/scalability/summary.json
"""
import json, os, sys, time, statistics
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag import retrieve as R
from rag.kg import KnowledgeGraph, _norm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs", "eval", "scalability")

TAGS = ["10K", "50K", "100K"]
METHODS = ["ms_graphrag", "crop_graphrag", "ours"]


def build_kg(synth_path):
    kg = KnowledgeGraph()
    tri_bytes = 0
    ent_bytes = 0
    with open(synth_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            t = json.loads(line)
            kg.triples[t["triple_id"]] = t
            tri_bytes += len(json.dumps(t, ensure_ascii=False).encode("utf-8"))
            for name, typ in [(t["head"], t["head_type"]),
                              (t["tail"], t["tail_type"])]:
                nid = f"{typ}:{name}"
                if nid not in kg.entities:
                    e = {"entity_id": nid, "name": name, "type": typ,
                         "aliases": [], "source_id": "SYN", "confidence": 0.0}
                    kg.entities[nid] = e
                    kg.name2eid[_norm(name)] = nid
                    ent_bytes += len(json.dumps(e, ensure_ascii=False).encode("utf-8"))
            h = kg._eid_by_name(t["head"], t["head_type"])
            k = kg._eid_by_name(t["tail"], t["tail_type"])
            if h:
                kg.adj.setdefault(h, []).append((t["relation"], k, t["triple_id"]))
                kg.triples_of_eid.setdefault(h, []).append(t["triple_id"])
            if k:
                kg.adj.setdefault(k, []).append((t["relation"], h, t["triple_id"]))
                kg.triples_of_eid.setdefault(k, []).append(t["triple_id"])
    return kg, tri_bytes, ent_bytes


def make_fake(kg):
    texts = {tid: R.triple_text(t) for tid, t in kg.triples.items()}
    bm25 = R.BM25(texts)
    fake = SimpleNamespace(g=kg, N=10, K=3, texts=texts, bm25=bm25,
                           embedder=SimpleNamespace(available=False), doc_emb=None)
    fake._endpoint_eids = lambda t: R.Retriever._endpoint_eids(fake, t)
    return fake


def query_ms(fake, method, question):
    t0 = time.perf_counter()
    if method == "ms_graphrag":
        R.Retriever.graph_channel(fake, question, hop=2)
    elif method == "crop_graphrag":
        R.Retriever.graph_channel(fake, question, hop=1)
    else:  # ours：二跳图谱候选 + 规则重排（稠密通道禁用）
        fused = R.Retriever.graph_channel(fake, question, hop=2)
        R.Retriever.rerank(fake, question, fused)
    return (time.perf_counter() - t0) * 1000


def main():
    qa = [json.loads(x) for x in open(
        os.path.join(DATA, "split", "qa_test.jsonl"), encoding="utf-8") if x.strip()]
    questions = [q["question"] for q in qa]

    summary = {"query_set": "qa_test", "n": len(questions),
               "note": "合成子图仅作规模压测；查询延迟为检索段平均、不含模型加载；"
                       "本文方法禁用 BGE-M3 稠密通道（CPU 100K 编码不可行）；"
                       "索引体积为三元组表+派生实体表落盘序列化字节",
               "scales": {}}

    for tag in TAGS:
        p = os.path.join(DATA, "expansion", f"synth_{tag}.jsonl")
        t0 = time.perf_counter()
        kg, tri_bytes, ent_bytes = build_kg(p)
        build_s = time.perf_counter() - t0
        fake = make_fake(kg)
        volume_mb = round((tri_bytes + ent_bytes) / 1024 / 1024, 2)

        per = {}
        for method in METHODS:
            lats = [query_ms(fake, method, q) for q in questions]
            per[method] = {"query_ms": round(statistics.mean(lats), 1),
                           "query_ms_max": round(max(lats), 1)}
        summary["scales"][tag] = {
            "entities": len(kg.entities), "triples": len(kg.triples),
            "build_s": round(build_s, 2), "volume_mb": volume_mb,
            "methods": per,
        }
        print(f"{tag}: 实体={len(kg.entities)} 三元组={len(kg.triples)} "
              f"建图={build_s:.2f}s 体积={volume_mb:.2f}MB")
        for m, v in per.items():
            print(f"    {m:<14} 查询={v['query_ms']:.1f}ms")

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n结果: {OUT}")


if __name__ == "__main__":
    main()
