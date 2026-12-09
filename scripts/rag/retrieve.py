# -*- coding: utf-8 -*-
"""
双通道检索 + RRF 融合 + 规则重排。

通道：
  - 图谱通道：实体链接 → 邻接一跳 / 关联病害二跳遍历。
  - 语义通道：BGE-M3 稠密余弦（ONNX 后端）；稠密不可用时回退 BM25 字符 n-gram。

参数对齐论文：每通道召回 N=10，最终返回 K=3；RRF 常数 k=60。
"""
import os
import json
import math
import hashlib
from collections import defaultdict

import numpy as np

from . import kg as kgmod
from . import embedder as embmod

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CACHE_DIR = os.path.join(_ROOT, "outputs", "emb_cache")


def _tokens(text):
    text = (text or "").lower()
    chars = [c for c in text if not c.isspace()]
    bigrams = [text[i:i + 2] for i in range(len(text) - 1)] if len(text) > 1 else []
    return chars + bigrams


def triple_text(t):
    return (f"{t['head']}（{t['head_type']}）{t['relation']}"
            f"{t['tail']}（{t['tail_type']}）。{t.get('evidence_span', '')}")


class BM25:
    def __init__(self, texts):
        self.texts = texts  # dict[tid -> 序列化文本]
        self.docs = list(texts.keys())
        self.tok = {tid: _tokens(texts[tid]) for tid in self.docs}
        self.df = defaultdict(int)
        self.dl = {}
        for tid, toks in self.tok.items():
            self.dl[tid] = len(toks)
            for w in set(toks):
                self.df[w] += 1
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in self.df.items()}
        self.avgdl = sum(self.dl.values()) / max(1, n)
        self.k1, self.b = 1.5, 0.75

    def score(self, query, topn=10):
        qt = _tokens(query)
        qfreq = defaultdict(int)
        for w in qt:
            qfreq[w] += 1
        scored = []
        for tid, toks in self.tok.items():
            freq = defaultdict(int)
            for w in toks:
                freq[w] += 1
            s = 0.0
            dl = self.dl[tid]
            for w, qf in qfreq.items():
                if w not in freq:
                    continue
                f = freq[w]
                idf = self.idf.get(w, 0.0)
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += idf * (f * (self.k1 + 1)) / denom
            if s > 0:
                scored.append((tid, round(s, 4)))
        scored.sort(key=lambda x: -x[1])
        return scored[:topn]


class Retriever:
    def __init__(self, graph, n_candidate=10, top_k=3, rrf_k=60, cache_tag=None,
                 mu=0.0, hop=2, lam=0.8):
        self.g = graph
        self.N = n_candidate
        self.K = top_k
        self.rrf_k = rrf_k
        # 可调参数（4.5 节敏感性分析）：mu=融合权重，hop=图遍历跳数，lam=MMR 相关性权重
        self.mu = mu
        self.hop = hop
        self.lam = lam
        # 三元组文本库（供 BM25 与重排重叠度）
        self.texts = {tid: triple_text(t) for tid, t in graph.triples.items()}
        self.bm25 = BM25(self.texts)
        # BGE-M3 稠密向量；不可用时回退 BM25
        self.embedder = embmod.BgeM3Embedder()
        self.doc_emb = None
        if self.embedder.available:
            self.doc_emb = self._encode_docs(cache_tag)

    def _encode_docs(self, cache_tag):
        """编码文档向量；按文本内容哈希落盘缓存，避免每次启动重复编码全量库。"""
        docs_texts = [self.texts[tid] for tid in self.bm25.docs]
        if not cache_tag:
            return self.embedder.encode(docs_texts)
        h = hashlib.md5("\u0001".join(docs_texts).encode("utf-8")).hexdigest()
        npy = os.path.join(_CACHE_DIR, f"{cache_tag}_{h}.npy")
        meta = os.path.join(_CACHE_DIR, f"{cache_tag}_{h}.json")
        if os.path.exists(npy) and os.path.exists(meta):
            try:
                arr = np.load(npy)
                with open(meta, encoding="utf-8") as f:
                    m = json.load(f)
                if m["n"] == len(docs_texts) and m["dim"] == arr.shape[1]:
                    return arr
            except Exception:
                pass  # 缓存损坏则重新编码
        arr = self.embedder.encode(docs_texts)
        os.makedirs(_CACHE_DIR, exist_ok=True)
        np.save(npy, arr)
        with open(meta, "w", encoding="utf-8") as f:
            json.dump({"n": len(docs_texts), "dim": int(arr.shape[1])}, f)
        return arr

    # ---- 语义通道：BGE-M3 稠密余弦，回退 BM25 ----
    def vector_channel(self, query):
        if self.embedder.available and self.doc_emb is not None:
            q = self.embedder.encode_one(query)
            if q is not None:
                sims = self.doc_emb @ q
                pool = min(len(sims), max(self.N * 3, self.N))
                order = np.argsort(-sims)[:pool]
                if self.lam >= 1.0:
                    sel = order[:self.N]
                else:
                    sel = self._mmr(order, sims)
                return [(self.bm25.docs[int(i)], round(float(sims[i]), 4)) for i in sel]
        return self.bm25.score(query, topn=self.N)

    def _mmr(self, pool, sims):
        """MMR 选择：lam 大偏相关性，lam 小偏多样性。"""
        cand = [int(i) for i in pool]
        picked = []
        while cand and len(picked) < self.N:
            best, best_sc = None, -1e9
            for i in cand:
                rel = float(sims[i])
                red = max((float(self.doc_emb[i] @ self.doc_emb[j]) for j in picked), default=0.0)
                sc = self.lam * rel - (1.0 - self.lam) * red
                if sc > best_sc:
                    best, best_sc = i, sc
            picked.append(best)
            cand.remove(best)
        return picked

    # ---- 图谱通道 ----
    DIAG_TYPES = {"病害", "害虫", "病原", "症状", "防治措施", "农药", "环境条件", "传播途径"}
    TYPE_W = {"病害": 1.0, "害虫": 1.0, "病原": 1.0, "症状": 0.8, "防治措施": 0.7,
              "农药": 0.6, "环境条件": 0.6, "传播途径": 0.6}

    # 2026-12-07 适配新版数据包：题型蕴含的“答案实体类型”先验。
    # 例如“影响哪些部位”→ 期望尾实体为害部位；“哪些药剂”→ 期望尾实体农药。
    # 用于在同一种子的众多邻接边中，把与题型答案类型一致的边排到通道候选前部，
    # 避免 N=10 截断把金标准边切掉（此前图谱通道候选里 gold 极少）。
    ANSWER_TYPE_BY_TASK = {
        "affected_part": {"为害部位"},
        "host": {"寄主作物"},
        "alias": {"别名"},
        "control": {"防治措施"},
        "chemical_control": {"农药"},
        "occurrence": {"环境条件"},
        "causal_factor": {"环境条件"},
        "vector": {"传播途径"},
        "pathogen": {"病原"},
        "symptom": {"症状"},
        "symptom_to_disease": {"病害"},
    }

    def graph_channel(self, query, hop=2, task_type=None):
        links = self.g.link(query, topk=8)
        # 寄主作物/为害部位过于泛化，不作为图谱遍历种子；仅保留诊断相关类型
        seeds = [(eid, sc) for eid, sc, _ in links
                 if self.g.entity_type(eid) in self.DIAG_TYPES]
        if not seeds:
            seeds = [(eid, sc) for eid, sc, _ in links]
        seed_eids = [eid for eid, _ in seeds]
        hops = self.g.graph_triples(seed_eids, hop=hop)
        link_score = {eid: sc * self.TYPE_W.get(self.g.entity_type(eid), 0.5)
                      for eid, sc in seeds}

        # 一跳邻接（种子直接关联边），用于分组保底
        hop1 = {}
        for eid in seed_eids:
            for _, _, tid in self.g.adj.get(eid, []):
                hop1[tid] = hop1.get(tid, 0) + 1

        want_tail_types = self.ANSWER_TYPE_BY_TASK.get(task_type or "", set())
        scored = []
        for tid, cnt in hops.items():
            t = self.g.triples[tid]
            seed_max = max((link_score.get(e, 0) for e in self._endpoint_eids(t)), default=0.0)
            # 一跳优先：种子直接相邻的边高于二跳（二跳引入病害带来的并发边噪声大）
            dist1 = 1.0 if tid in hop1 else 0.0
            # 答案类型先验：尾实体类型与题型期望答案类型一致
            type_hit = 1.0 if (want_tail_types and t.get("tail_type") in want_tail_types) else 0.0
            sc = 0.45 * seed_max + 0.25 * type_hit + 0.20 * dist1 + 0.10 * cnt
            scored.append((tid, round(sc, 4)))

        # 多病害/病原种子时分组保底，避免单一病害占满候选（鉴别型问题）
        anchor_seeds = [eid for eid, _ in seeds
                        if self.g.entity_type(eid) in {"病害", "病原"}]
        guarded = []
        if len(anchor_seeds) > 1:
            per = max(3, self.N // len(anchor_seeds))
            for eid in anchor_seeds:
                own = [tid for tid in hop1
                       if eid in self._endpoint_eids(self.g.triples[tid])]
                own.sort(key=lambda t: -dict(scored).get(t, 0.0))
                guarded.extend(own[:per])
        guarded = list(dict.fromkeys(guarded))[:self.N]

        rest = [(tid, sc) for tid, sc in scored if tid not in guarded]
        rest.sort(key=lambda x: -x[1])
        final = [(tid, dict(scored).get(tid, 0.0)) for tid in guarded] + rest
        return final[:self.N]

    # ---- 高层主题通道（LightRAG 近似：按病害/病原主题聚合其全部关联三元组）----
    def topic_channel(self, query):
        links = self.g.link(query, topk=8)
        seeds = [eid for eid, sc, _ in links
                 if self.g.entity_type(eid) in {"病害", "病原"}]
        out = {}
        for eid in seeds:
            for tid in self.g.triples_of_eid.get(eid, []):
                out[tid] = out.get(tid, 0) + 1
        scored = sorted(out.items(), key=lambda x: -x[1])
        return [(tid, round(float(cnt), 4)) for tid, cnt in scored[:self.N]]

    def _endpoint_eids(self, t):
        return [x for x in [self.g._eid_by_name(t["head"], t["head_type"]),
                            self.g._eid_by_name(t["tail"], t["tail_type"])] if x]

    # ---- RRF 融合 ----
    @staticmethod
    def rrf(channels, rrf_k=60):
        rank_score = defaultdict(float)
        for ranked in channels:
            for rank, (tid, _) in enumerate(ranked, start=1):
                rank_score[tid] += 1.0 / (rrf_k + rank)
        return sorted(rank_score.items(), key=lambda x: -x[1])

    # ---- 规则重排 ----
    # 修正点（2026-12-07）：
    #   1) RRF 分数为 1/(k+rank) 量级（约 0.015），与 overlap/confidence 的 [0,1] 不同尺度，
    #      直接加权会让融合名次失效；改为按候选集内最大值归一后再融合。
    #   2) 方法对比路径此前传入空查询，overlap 恒为 0，与消融路径口径不一致；统一传入真实查询。
    #   3) 增加“知识类型先验”：按问题类型判断该题型需要的边类型，避免只看字面重合。
    REL_PRIOR = {
        "诊断判别型": {"表现为", "引发", "相似于", "并发于"},
        "症状鉴别区分型": {"表现为", "相似于"},
        "防治方案型": {"防治", "施用"},
        "发病条件型": {"适宜于", "发生于", "传播"},
    }

    # 2026-12-07 适配新版数据包：按细分题型给定关系先验（粒度到具体关系，不再用
    # “描述/寄主为”这类通用边凑数），并配合主语锚定项，避免通用边挤掉金标准边。
    REL_PRIOR_BY_TASK = {
        "affected_part": {"发生于"},
        "host": {"寄主为"},
        "alias": {"别名为"},
        "control": {"防治"},
        "chemical_control": {"施用"},
        "occurrence": {"适宜于"},
        "causal_factor": {"适宜于"},
        "vector": {"传播"},
        "pathogen": {"引发"},
        "symptom": {"表现为"},
        "symptom_to_disease": {"表现为"},
    }

    # 重排分量权重（mu 为融合名次权重，其余四项和为 1-mu）
    # 2026-12-08：μ 在验证集（89 题）上扫描后取 0（重排完全接管候选池内排序），
    # 再在该设定下重选四项权重，最优为 先验 0.50 / 锚定 0.10 / 字面重合 0.25 / 置信度 0.15。
    W_PRIOR, W_ANCHOR, W_OVERLAP, W_CONF = 0.50, 0.10, 0.25, 0.15

    def _qtype(self, q_type, query):
        if q_type:
            return q_type
        if any(k in query for k in ("防治", "药剂", "用药")):
            return "防治方案型"
        if any(k in query for k in ("传播", "条件", "温湿度", "流行")):
            return "发病条件型"
        if "区分" in query or "鉴别" in query:
            return "症状鉴别区分型"
        return "诊断判别型"

    def rerank(self, query, candidates, q_type=None, task_type=None, seed_names=None):
        qbg = set(_tokens(query))
        qt = self._qtype(q_type, query)
        prior_rel = self.REL_PRIOR_BY_TASK.get(task_type) if task_type else None
        if not prior_rel:
            prior_rel = self.REL_PRIOR.get(qt, set())
        seeds = set(seed_names or [])
        max_fuse = max((f for _, f in candidates), default=1.0) or 1.0
        out = []
        for tid, fuse in candidates:
            t = self.g.triples[tid]
            text = self.texts[tid]
            tbg = set(_tokens(text))
            overlap = len(qbg & tbg) / max(1, len(qbg | tbg))
            conf = float(t.get("confidence", 0.5))
            prior = 1.0 if t.get("relation") in prior_rel else 0.0
            anchor = 1.0 if t.get("head") in seeds else 0.0
            rest = 1.0 - self.mu
            final = (self.mu * (fuse / max_fuse)
                     + rest * (self.W_PRIOR * prior + self.W_ANCHOR * anchor
                               + self.W_OVERLAP * overlap + self.W_CONF * conf))
            out.append({"tid": tid, "score": round(final, 4),
                        "fuse": round(fuse, 4), "overlap": round(overlap, 3),
                        "prior": prior, "anchor": anchor, "confidence": conf,
                        "text": text, "triple": t})
        out.sort(key=lambda x: -x["score"])
        return out[:self.K]

    def _assemble(self, query, fused, rerank, q_type=None, task_type=None, seed_names=None):
        """按融合名次组装 Top-K；rerank=True 走规则重排，否则保持融合名次。"""
        if rerank:
            return self.rerank(query, fused, q_type, task_type, seed_names)
        out = []
        for tid, sc in fused[:self.K]:
            t = self.g.triples[tid]
            out.append({"tid": tid, "score": round(sc, 4), "fuse": round(sc, 4),
                        "text": self.texts[tid], "triple": t})
        return out

    # 各基线在轻量内存图谱 + BGE-M3 上的策略级近似复刻（详见 EXPERIMENT_NOTES）。
    METHODS = ["naive", "ms_graphrag", "lightrag", "hybridrag",
               "crop_graphrag", "ours"]

    def search_by_method(self, method, query, q_type=None, task_type=None, seed_names=None):
        vec = self.vector_channel(query)
        graph = self.graph_channel(query, hop=2)
        if method == "naive":  # 纯向量召回，无图谱、无重排
            fused = [(tid, sc) for tid, sc in vec]
            return self._pack(query, vec, [], fused)
        if method == "crop_graphrag":  # 实体中心邻接子图（一跳），无向量语义
            g1 = self.graph_channel(query, hop=1)
            return self._pack(query, [], g1, g1)
        if method == "ms_graphrag":  # 邻接聚簇社区近似（二跳），无向量语义
            graph = self.graph_channel(query, hop=2)
            return self._pack(query, [], graph, graph)
        if method == "lightrag":  # 低层一跳邻接 + 高层病害主题聚合，双层合并
            low = self.graph_channel(query, hop=1)
            high = self.topic_channel(query)
            fused = self.rrf([low, high], self.rrf_k)
            return self._pack(query, high, low, fused)
        if method == "hybridrag":  # 向量+图谱 RRF 融合，但无统一重排、无任务路由
            fused = self.rrf([vec, graph], self.rrf_k)
            return self._pack(query, vec, graph, fused, rerank=False)
        # ours：双通道 RRF 融合 + 统一规则重排（图遍历跳数由 hop 控制）
        graph = self.graph_channel(query, hop=self.hop, task_type=task_type)
        fused = self.rrf([vec, graph], self.rrf_k)
        return self._pack(query, vec, graph, fused, rerank=True, q_type=q_type,
                          task_type=task_type, seed_names=seed_names)

    def _pack(self, query, vec_rank, graph_rank, fused, rerank=False, q_type=None,
              task_type=None, seed_names=None):
        results = self._assemble(query, fused, rerank, q_type, task_type, seed_names)
        return {
            "results": results,
            "fused": [tid for tid, _ in fused],
            "vector_rank": [tid for tid, _ in vec_rank],
            "graph_rank": [tid for tid, _ in graph_rank],
        }

    def search(self, query, use_graph=True):
        method = "ours" if use_graph else "naive"
        return self.search_by_method(method, query)

    # ---- 消融实验：按 通道/重排 开关组合检索 ----
    def search_ablation(self, query, use_graph=True, use_rerank=True, q_type=None,
                        task_type=None, seed_names=None, use_routing=True):
        if not use_routing:
            # 关闭智能路由：不做题型识别，因此既无题型-关系先验，也无答案类型先验/主语锚定
            task_type, seed_names = None, None
        vec = self.vector_channel(query)
        graph = self.graph_channel(query, hop=2, task_type=task_type) if use_graph else []
        channels = [vec] + ([graph] if use_graph else [])
        if len(channels) > 1:
            fused = self.rrf(channels, self.rrf_k)
        else:
            fused = [(tid, sc) for tid, sc in channels[0]]
        results = self._assemble(query, fused, use_rerank, q_type, task_type, seed_names)
        return {
            "results": results,
            "fused": [tid for tid, _ in fused],
            "vector_rank": [tid for tid, _ in vec],
            "graph_rank": [tid for tid, _ in graph],
        }
