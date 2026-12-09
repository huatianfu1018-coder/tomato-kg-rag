# -*- coding: utf-8 -*-
"""
数据集划分：
  三元组 8:1:1 随机划分 train/val/test；
  问答按 q_type 分层 8:1:1，保证各题型在三个集合中均有样本。
输出: data/split/{triples,qa}_{train,val,test}.jsonl
运行: python split_dataset.py
"""
import json, os, random, collections

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
SPLIT = os.path.join(DATA, "split")
os.makedirs(SPLIT, exist_ok=True)
random.seed(42)

RATIO = {"train": 0.8, "val": 0.1, "test": 0.1}

def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def dump(name, records):
    with open(os.path.join(SPLIT, name), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# 三元组：整体随机 8:1:1
triples = load("triples.jsonl")
random.shuffle(triples)
n = len(triples)
n_val = max(1, round(n * RATIO["val"]))
n_test = max(1, round(n * RATIO["test"]))
t_train = triples[: n - n_val - n_test]
t_val = triples[n - n_val - n_test : n - n_test]
t_test = triples[n - n_test :]
dump("triples_train.jsonl", t_train)
dump("triples_val.jsonl", t_val)
dump("triples_test.jsonl", t_test)

# 问答：按 q_type 分层
qa = load("qa.jsonl")
groups = collections.defaultdict(list)
for q in qa:
    groups[q["q_type"]].append(q)

splits = {"train": [], "val": [], "test": []}
for qtype, items in groups.items():
    random.shuffle(items)
    m = len(items)
    n_val = max(1, round(m * RATIO["val"]))
    n_test = max(1, round(m * RATIO["test"]))
    # 防止小样本下 val+test 超过总数
    n_val = min(n_val, m - 1)
    n_test = min(n_test, m - n_val)
    splits["train"] += items[n_val + n_test:]
    splits["val"] += items[:n_val]
    splits["test"] += items[n_val:n_val + n_test]

for q in qa:
    for k, recs in splits.items():
        if q in recs:
            q["split"] = k
            break

dump("qa_train.jsonl", splits["train"])
dump("qa_val.jsonl", splits["val"])
dump("qa_test.jsonl", splits["test"])

# 回填带 split 标记的全量 qa
with open(os.path.join(DATA, "qa.jsonl"), "w", encoding="utf-8") as f:
    for q in qa:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")

print(f"triples: train={len(t_train)} val={len(t_val)} test={len(t_test)}")
for k in ("train", "val", "test"):
    print(f"qa {k}: {len(splits[k])}")
print("qa by type:", {k: len(v) for k, v in groups.items()})
