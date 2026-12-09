# 番茄叶部病虫害可溯源知识图谱数据包

构建日期：2026-12-07

本数据包用于重建可溯源 Graph-RAG 的知识图谱、标注集和实验候选问答集。核心数据来自 Science Data Bank 的设施番茄病虫害知识图谱数据集（CC BY 4.0），独立补充来自 CropDP-KG（数据集 CC0 1.0）。

## 规模

- 知识主体：92 个
- 病害：57 个
- 生理性病害或障碍：21 个
- 害虫或螨类：14 个
- 实体：1434 个
- 三元组：1874 条
- 证据单元：1874 条
- 候选问答：669 条
- 待人工复核项：306 条
- 上游书目与数据库索引：20 条

## 重要质量说明

S001 的“发生规律”关系表被检测到病名与正文错配，例如番茄黄化曲叶病毒病关联到了番茄灰斑病的发生规律。本数据包将全部 S001 发生规律记录放入 `excluded_evidence.csv`，主图谱只使用 CropDP-KG 的发生条件文本。S001 的别名、为害部位、症状、病原、防治方法和药剂关系保留，但仍列入复核队列。

`qa_candidates.csv` 是自动生成的候选集。除同行评议摘要中的两条传播关系外，尚未声称完成植保专家双人复核。正式论文的主测试集必须由领域专家审阅、修订并签署。

药剂和剂量字段不能直接作为安全用药建议。所有化学防治证据均标记 `safety_review_required=1`，回答时应要求依据当地登记标签和植保部门规定复核。

## 文件

- `TomatoLeaf_GraphRAG_Annotation_Workbook_2026-12-07.xlsx`：人工审校用工作簿。
- `source_registry.csv`：数据源、DOI、许可、访问日期和校验信息。
- `upstream_sources.csv`：两个数据集内部列出的原始书目、网站和数据库索引。
- `entity_types.csv`、`relation_types.csv`：模式层。
- `entities.csv`：规范化实体和来源成员关系。
- `raw_records.csv`：S001 结构化记录和 CropDP-KG 番茄相关原始记录。
- `evidence_units.csv`：三元组级证据和定位信息。
- `kg_triples.csv`：知识图谱三元组。
- `annotation_spans.csv`：可用于实体关系抽取训练的字符级span。
- `qa_candidates.csv`：按主体和任务类型生成的候选问答。
- `review_queue.csv`：按P0/P1/P2排序的专家复核队列。
- `excluded_evidence.csv`：被排除的错配证据及原因。
- `subject_source_membership.csv`：主体与来源的对应关系。
- `data_dictionary.csv`：字段说明。
- `dataset_stats.json`：机器可读统计。

## 推荐实验用法

1. 用 `kg_triples.csv` 建图，`evidence_units.csv` 作为可追溯证据索引。
2. 用 `annotation_spans.csv` 训练或评测实体关系抽取模型。
3. 用 `qa_candidates.csv` 的 train/validation 调试检索参数。
4. 将 `test_external` 作为来源留出测试；将 `test_unanswerable` 用于拒答和证据边界测试。
5. 在论文中不要直接宣称这些候选问答为专家金标准，除非完成 `review_queue.csv` 中的签署流程。
