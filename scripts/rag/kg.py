# -*- coding: utf-8 -*-
"""
内存知识图谱：加载实体/三元组 JSONL，构建名称-别名索引与邻接表，
提供四级实体链接（精确名 / 别名 / 子串包含 / 字符 bigram 相似度）与邻接遍历。

仅依赖标准库，离线可跑；不连 Neo4j，图数据直接来自数据集 JSONL。
"""
import json, os, difflib


def _norm(s):
    return (s or "").strip().lower()


def _bigrams(s):
    s = _norm(s)
    if len(s) <= 1:
        return {s} if s else set()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class KnowledgeGraph:
    def __init__(self):
        self.entities = {}
        self.triples = {}
        self.name2eid = {}
        self.alias2eid = {}
        self.adj = {}
        self.triples_of_eid = {}

    # ---------- 加载 ----------
    @classmethod
    def from_paths(cls, entities_path, triples_path, triple_filter=None):
        kg = cls()
        with open(entities_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    kg.entities[e["entity_id"]] = e
                    kg.name2eid[_norm(e["name"])] = e["entity_id"]
                    for al in e.get("aliases", []):
                        if al.strip():
                            kg.alias2eid[_norm(al)] = e["entity_id"]
        with open(triples_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    t = json.loads(line)
                    if triple_filter is not None and not triple_filter(t):
                        continue
                    kg.triples[t["triple_id"]] = t
                    h = kg._eid_by_name(t["head"], t["head_type"])
                    k = kg._eid_by_name(t["tail"], t["tail_type"])
                    if h:
                        self_adj = kg.adj.setdefault(h, [])
                        self_adj.append((t["relation"], k, t["triple_id"]))
                        kg.triples_of_eid.setdefault(h, []).append(t["triple_id"])
                    if k:
                        self_adj = kg.adj.setdefault(k, [])
                        self_adj.append((t["relation"], h, t["triple_id"]))
                        kg.triples_of_eid.setdefault(k, []).append(t["triple_id"])
        return kg

    def _eid_by_name(self, name, _type=None):
        n = _norm(name)
        if n in self.name2eid:
            return self.name2eid[n]
        if n in self.alias2eid:
            return self.alias2eid[n]
        return None

    # ---------- 实体链接 ----------
    def link(self, query, topk=6, sim_threshold=0.35):
        """返回 [(eid, score, method)]，按分数降序。"""
        q = _norm(query)
        hits = {}

        # 1) 标准名 / 别名在问句中出现（子串包含）
        for n, eid in self.name2eid.items():
            if len(n) >= 2 and n in q:
                hits[eid] = max(hits.get(eid, 0), 1.0)
        for n, eid in self.alias2eid.items():
            if len(n) >= 2 and n in q:
                hits[eid] = max(hits.get(eid, 0), 0.9)

        # 2) 字符 bigram 相似度兜底（仅对病害/病原/症状/措施等诊断相关实体）
        related = {"病害", "害虫", "病原", "症状", "防治措施", "农药", "环境条件"}
        qbg = _bigrams(query)
        for eid, e in self.entities.items():
            if e["type"] not in related:
                continue
            sim = _jaccard(qbg, _bigrams(e["name"]))
            if sim >= sim_threshold:
                hits[eid] = max(hits.get(eid, 0), round(sim, 3))

        scored = [(eid, sc, "exact" if sc >= 0.9 else "similar")
                  for eid, sc in hits.items()]
        scored.sort(key=lambda x: -x[1])
        return scored[:topk]

    # ---------- 图谱遍历 ----------
    def graph_triples(self, seed_eids, hop=2):
        """从种子实体出发，邻接一跳（+关联病害二跳）召回三元组编号。"""
        out = {}
        seen = set(seed_eids)
        frontier = list(seed_eids)
        for _ in range(hop):
            nxt = []
            for eid in frontier:
                for rel, other, tid in self.adj.get(eid, []):
                    out[tid] = out.get(tid, 0) + 1
                    if other and other not in seen:
                        seen.add(other)
                        nxt.append(other)
            frontier = nxt
        return out

    def entity_name(self, eid):
        e = self.entities.get(eid)
        return e["name"] if e else eid

    def entity_type(self, eid):
        e = self.entities.get(eid)
        return e["type"] if e else ""
