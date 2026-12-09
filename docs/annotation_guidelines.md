# 知识图谱标注规范

## 1. 标注目标

每条关系必须能沿“答案断言—三元组—证据文本—来源记录—数据源”的链路回溯。标注单元是来源文本中的一个可核查事实，不把整段病害介绍笼统绑定到多个关系。

## 2. 实体类型

- `Crop`：寄主作物。本项目固定为“番茄”。
- `Disease`：有明确病原或传染机制的病害。
- `Disorder`：低温、高温、缺素、药害、裂果、脐腐等非侵染性障碍。
- `Pest`：害虫、螨类或传播媒介。
- `Pathogen`：真菌、细菌、病毒、线虫等病原。
- `AbioticFactor`：温度、湿度、营养、水分和农事操作等非生物诱因。
- `SymptomEvidence`、`OccurrenceEvidence`、`ControlEvidence`、`ChemicalControlEvidence`、`DescriptionEvidence`：证据节点，保留原文语义。
- `PlantPart`、`Alias`：植物部位和别名。

## 3. 关系类型

- `HOSTED_ON`：病害、障碍或害虫发生于寄主作物。
- `HAS_ALIAS`：病害或障碍的常用异名。
- `AFFECTS_PART`：为害或发病部位。
- `HAS_SYMPTOM`：症状证据。
- `CAUSED_BY`：侵染性病害的病原。
- `HAS_CAUSAL_FACTOR`：生理性障碍的非生物诱因。
- `OCCURS_UNDER`：发病条件或流行规律。
- `CONTROLLED_BY`：农业、物理、生物或综合防治措施。
- `HAS_CHEMICAL_CONTROL`：化学防治信息，必须复核登记、限用和剂量。
- `DESCRIBED_BY`：一般介绍性事实。
- `TRANSMITTED_BY`：病毒或病原的传播媒介。

## 4. 判定规则

1. 先判定主体是疾病、生理障碍还是害虫，再选择关系。
2. 症状保留原句，不把多个不同病害的症状合并为一条。
3. 药剂名、剂型和剂量必须保持原文，不得根据常识补写。
4. 证据中的其他作物应保留；不能把提到番茄的烟草、辣椒或黄瓜记录直接当番茄知识。
5. 同一文本支持多个关系时，分别建立证据行。
6. 来源冲突时保留双方证据，降低规则评分并在复核队列中标记 P0/P1。
7. `rule_score` 只是规则置信评分，不是经校准的概率。

## 5. 复核流程

1. 植保专业人员核对 `review_queue.csv`，优先处理 P0 农药安全项。
2. 第二标注者对至少 20% 记录独立复核。
3. 计算实体边界、关系类型和证据片段的一致性；建议报告 Cohen's kappa 或 Krippendorff's alpha。
4. 分歧由第三名专业人员裁决。
5. 只有复核签署后的问答才能标记为 `gold_expert`。

## 6. 来源留出

仅在 CropDP-KG 中出现的番茄主体作为 `test_external`。训练、参数搜索和提示词选择不得读取 `test_external` 的问答答案与证据编号。
