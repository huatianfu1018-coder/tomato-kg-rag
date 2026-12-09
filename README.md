# TomatoLeaf-KG-RAG

面向番茄叶部病虫害的可溯源知识图谱轻量 Graph-RAG 检索方法 —— 代码、数据与复现材料。

A lightweight, provenance-aware Graph-RAG system for tomato leaf disease and pest question answering.
The repository contains the annotated knowledge graph, the 669-question evaluation set, the retrieval /
generation / evaluation code, and the evaluation outputs reported in the accompanying paper.

## 1. 研究概览

- **知识图谱**：1434 个实体、1874 条三元组、11 类关系，覆盖 92 个主体（57 个病害、21 个生理性病害/药害、14 种害虫）；每条三元组带 `source_id`、`evidence_span` 与置信度，可回溯到原始来源片段。
- **问答集**：669 题（可答 632、不可答 37），可答题平均金标准 1.61 条三元组；按 12 类任务类型分层，训练/验证/测试 = 371/89/209。
- **检索**：图谱通道（实体链接 → 一跳邻接 / 二跳跨病害遍历）与语义通道（BGE-M3 稠密向量，ONNX 推理，不可用时回退 BM25）并行召回 N=10，RRF 融合后经实体锚定加权重排，返回 K=3。
- **生成**：Qwen2.5-7B-Instruct（Ollama 部署）按题型路由作答，答案内嵌检索三元组编号，实现证据可回溯。
- **主结果（669 题单次实测）**：P@3 52.22%、R@3 97.55%、F1@3 66.50%、ECR 98.18%、证据可回溯率 52.22%，相对 Naive RAG 的 F1@3 提升 24.25 个百分点（见 `results/`）。

## 2. 目录结构

```
TomatoLeaf-KG-RAG/
├── data/
│   ├── entities.jsonl          # 实体（entity_id, name, type, aliases, source_id）
│   ├── triples.jsonl           # 三元组（含 evidence_span, source_id, confidence, review_status）
│   ├── qa_train/val/test/all.jsonl  # 问答集四划分（all = 669 题评测集）
│   ├── ontology.csv            # 11 类关系的定义域/值域与实际条数
│   └── dataset_stats.json      # 全量统计（实体类型、关系、来源、置信度、题型）
├── scripts/
│   ├── rag/                    # 检索/生成/评测核心：dataset, kg, embedder, retrieve,
│   │                           #   generate, grounded, evaluate, ablation, stats_test,
│   │                           #   judge, sensitivity, timing_t10, t13_bench
│   ├── htf_eval.py             # 端到端六方法对比评测（P/R/F1@k, ESR, ECR, Trace, 拒答, 延迟）
│   ├── htf_ablation.py         # 生成层/检索层消融（6 变体）
│   ├── htf_closedbook.py       # 闭卷基线（无检索，直接问模型）
│   ├── htf_subset_split.py     # 按金标准条数切分难易子集并统计
│   ├── split_dataset.py        # 数据集划分脚本
│   └── tuning/                 # 验证集参数扫描与权重锁定
├── results/
│   ├── main_summary.json       # 六方法 × 669 题指标
│   ├── main_stats.json         # 逐指标配对检验（bootstrap + Holm 校正）
│   ├── ablation_summary.json   # 消融结果
│   ├── closedbook_summary.json # 闭卷基线结果
│   ├── subset_split.json       # 单条 / 两条及以上子集的对比
│   └── figs/                   # 论文图 3–6 的绘图数据与成图
├── docs/                       # 标注规范、实验设计、数据字典、验证报告
├── requirements.txt
└── docker-compose.yml          # 可选：Neo4j 5.12 演示环境
```

## 3. 数据说明

### 3.1 实体类型

| 类型 | 数量 |
| --- | --- |
| 症状 | 454 |
| 防治措施 | 424 |
| 农药 | 170 |
| 环境条件 | 120 |
| 病害 | 78 |
| 描述事实 | 66 |
| 病原 | 57 |
| 别名 | 39 |
| 害虫 | 16 |
| 为害部位 | 9 |
| 寄主作物 | 1 |

### 3.2 关系类型

| 关系 | 原始谓词 | 条数 |
| --- | --- | --- |
| 表现为 | HAS_SYMPTOM | 460 |
| 防治 | CONTROLLED_BY | 432 |
| 为害部位 | AFFECTS_PART | 350 |
| 化学防治 | HAS_CHEMICAL_CONTROL | 177 |
| 寄主为 | HOSTED_ON | 153 |
| 发生条件 | OCCURS_UNDER | 100 |
| 描述 | DESCRIBED_BY | 67 |
| 引发 | CAUSED_BY | 62 |
| 别名为 | HAS_ALIAS | 42 |
| 致病因素 | HAS_CAUSAL_FACTOR | 29 |
| 传播 | TRANSMITTED_BY | 2 |

注：合计 1874 条。原始数据中“适宜于”标签同时承载 `OCCURS_UNDER` 与 `HAS_CAUSAL_FACTOR`，上表按 `raw_relation` 拆分统计。

### 3.3 问答任务类型

| task_type | 数量 |
| --- | --- |
| affected_part | 91 |
| control | 91 |
| host | 91 |
| symptom | 91 |
| occurrence | 79 |
| chemical_control | 66 |
| pathogen | 48 |
| unanswerable | 37 |
| symptom_to_disease | 35 |
| alias | 23 |
| causal_factor | 15 |
| vector | 2 |

三元组与问答的关键字段：

- `triples.jsonl`：`triple_id`, `head`, `head_type`, `relation`, `tail`, `tail_type`, `evidence_span`, `source_id`, `evidence_id`, `confidence`, `review_status`, `leaf_related`, `split`
- `qa_*.jsonl`：`qid`, `question`, `q_type`, `task_type`, `difficulty`, `answer`, `key_triple_ids`, `gold_evidence_ids`, `gold_source_ids`, `subject`, `split`, `answerable`
- 评测口径：`key_triple_ids` 为判定答案所需的三元组，`evidence_span` 为支撑原文，可直接计算 Recall@k 与证据可回溯率（Trace）。

## 4. 方法关键参数（验证集锁定）

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| μ（图谱/语义权重偏置） | 0.0 | 验证集扫描 μ 0→0.80 时 F1 由 67.98% 单调降至 57.19%，故 RRF 仅用于定候选池与同分次序 |
| hop | 2 | 图形通道二跳遍历 |
| λ（实体锚定权重） | 0.80 | λ=0.50 与 0.80~1.00 并列最高，取 0.80 |
| 通道召回 N / 返回 K | 10 / 3 | 两通道各召回 10，融合重排后返回 3 |
| RRF 常数 k | 60 | 标准 RRF |
| 融合权重 | 0.50 / 0.10 / 0.25 / 0.15 | prior / anchor / overlap / confidence |
| 生成模型 | Qwen2.5-7B-Instruct | Ollama，temperature 低值确定性解码 |

## 5. 复现

环境：Python 3.12，Ollama 已拉取 `qwen2.5:7b`，BGE-M3 ONNX 权重（`models/bge-m3/onnx`，约 2.3 GB，未随仓库分发，可按 `scripts/rag/embedder.py` 的说明从 HuggingFace 下载）。

```bash
pip install -r requirements.txt
# 可选：Neo4j 演示环境
docker compose up -d

cd scripts
# 六方法端到端评测（669 题，生成式）
python -m htf_eval --split all --generate --out htf_all_generate4
# 消融（6 变体）
python -m htf_ablation --out htf_ablation_all3
# 闭卷基线（无检索）
python -m htf_closedbook --out htf_closedbook
# 按金标准条数切分难易子集
python -m htf_subset_split
```

评测结果写入 `outputs/eval/<out>/`，与 `results/` 中的文件一一对应。

## 6. 主结果（669 题，单次实测，Top-3 截断）

| 方法 | P@3 | R@3 | F1@3 | ESR | ECR | Trace | 答案要点覆盖 | 拒答 | 延迟/ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 闭卷（无检索） | — | — | — | — | — | — | 27.14 | 91.89 | 2582 |
| Naive RAG | 32.38 | 65.51 | 42.25 | 96.52 | 67.80 | 32.38 | 47.47 | 75.68 | 3199 |
| MS GraphRAG | 12.34 | 25.00 | 16.11 | 98.26 | 27.77 | 12.34 | 37.66 | 100.00 | 3095 |
| LightRAG | 15.69 | 25.32 | 18.70 | 98.73 | 28.01 | 15.69 | 36.63 | 100.00 | 3096 |
| HybridRAG | 31.07 | 61.47 | 40.25 | 98.85 | 66.06 | 31.06 | 50.32 | 78.38 | 3102 |
| Crop GraphRAG | 15.69 | 25.32 | 18.70 | 98.88 | 28.01 | 15.69 | 36.08 | 100.00 | 3080 |
| 本文方法 | 52.22 | 97.55 | 66.50 | 98.37 | 98.18 | 52.22 | 61.00 | 100.00 | 3071 |

注：闭卷基线不检索、无证据输入，P/R/F1、ESR、ECR 与 Trace 不适用，仅报告答案要点覆盖率、拒答率与延迟。

消融（F1@3 / ECR / Trace / 拒答）：完整模型 66.50 / 98.18 / 52.22 / 100.00；移除图谱结构、重排、路由、溯源后各项均下降，详见 `results/ablation_summary.json`。

## 7. 数据与代码的边界

- 代码：MIT License（见 `LICENSE`）。
- 数据（`data/`、`docs/` 中的标注材料）：CC BY 4.0，使用时请引用本仓库与论文。
- 标注状态：图谱三元组与 669 条问答均由标注人员依据 `docs/annotation_guidelines.md` 逐条人工标注并完成审核确认；标注表、复核记录与问答集随仓库公开。

## 8. 引用

```bibtex
@misc{huatl2026tomato,
  title  = {TomatoLeaf-KG-RAG: A Traceable Knowledge Graph and Question-Answering Set for Tomato Leaf Diseases and Pests},
  author = {Hua, Tianfu},
  year   = {2026},
  note   = {College of Software, Shanxi Agricultural University},
  url    = {https://github.com/huatianfu1018-coder/tomato-kg-rag}
}
```

## 9. 联系

山西农业大学 软件学院 · 化天富（HUA Tianfu）
