# -*- coding: utf-8 -*-
"""
数据集知识库加载入口。

统一 seed / full 两套库的文件路径与复核过滤口径，供评测脚本与原型问答共用，
避免路径与过滤条件散落在各处脚本中。

口径说明：
  - seed：人工构建的种子库（已复核）。
  - full：种子库 + 外部导入合并的全量库；其中 S004 外部条目 confidence=0.0，
    属待专家复核条目。质量检索/评测应传 reviewed_only=True 排除；
    规模与可扩展性实验可放开为全量池。
"""
import os

from .kg import KnowledgeGraph

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")

_PATHS = {
    "seed": (
        os.path.join(DATA, "entities.jsonl"),
        os.path.join(DATA, "triples.jsonl"),
    ),
    "full": (
        os.path.join(DATA, "full", "entities_full.jsonl"),
        os.path.join(DATA, "full", "triples_full.jsonl"),
    ),
    # 参考口径池：种子已复核 + 叶部候选外部边（外部条目未经专家复核，仅作参考评测）。
    "leafref": (
        os.path.join(DATA, "leafref", "entities_leafref.jsonl"),
        os.path.join(DATA, "leafref", "triples_leafref.jsonl"),
    ),
    # 2026-12-07 新版标注数据包（92 主体 / 1434 实体 / 1874 三元组），由
    # tomato_rag_work/adapter_htf.py 从 G:/htf/lunwen 转换而来。
    "htf": (
        os.path.join(DATA, "htf", "entities.jsonl"),
        os.path.join(DATA, "htf", "triples.jsonl"),
    ),
}


def is_reviewed(triple):
    """已复核判定：置信度大于 0。待复核外部条目 confidence=0.0 返回 False。"""
    return float(triple.get("confidence", 0) or 0) > 0


def available_sources():
    return list(_PATHS.keys())


def load_kg(source="seed", reviewed_only=False):
    """加载知识图谱。

    :param source: "seed" 或 "full"
    :param reviewed_only: True 时仅纳入 confidence>0 的已复核三元组
    :return: KnowledgeGraph
    """
    if source not in _PATHS:
        raise ValueError(f"未知数据源: {source}，可选 {available_sources()}")
    ent_p, tri_p = _PATHS[source]
    triple_filter = is_reviewed if reviewed_only else None
    return KnowledgeGraph.from_paths(ent_p, tri_p, triple_filter=triple_filter)
