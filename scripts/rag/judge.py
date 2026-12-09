# -*- coding: utf-8 -*-
"""
本地 7B 裁判评测：对照标准答案，评判六方法生成答案的综合质量。

口径（综合质量·六方法，seed_test / seed_val 已有生成答案）：
  - 裁判模型：Ollama qwen2.5:7b（与生成同模型，属 LLM 自评，存在偏好偏差）；
  - 判分：correctness 正确=2 / 部分正确=1 / 错误=0；coverage 要点覆盖；
    hallucinated 是否引入标准答案未提及的病名/病原/拉丁名/药剂/用量；
  - 仅依据标准答案与证据要点判定，不引入外部植保知识。

合规提示：本结果为 LLM 自评辅助指标，**不替代两名植保专家双人判定**，
正式论文诊断准确率不得用本脚本分值冒充专家值。

输入：outputs/eval/{seed_test,seed_val}/results_<method>.jsonl
标准答案：data/split/qa_{test,val}.jsonl（按 qid 对齐）
输出：同目录 judged_<method>.jsonl + judge_summary.json
"""
import argparse, json, os, re, statistics, sys, urllib.request, urllib.error

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs", "eval")
METHODS = ["naive", "ms_graphrag", "lightrag", "hybridrag", "crop_graphrag", "ours"]

JUDGE_SYSTEM = (
    "你是严谨的番茄植保答案评审。下面给出问题、标准答案、证据要点和待评答案。"
    "你只能依据标准答案与证据要点评判，不得引入标准答案之外的植保知识。"
    "按三档判定待评答案：\n"
    "2=正确：病害/病原/结论与标准答案一致，要点基本覆盖，无关键错误；\n"
    "1=部分正确：结论方向正确但要点不全、表述有瑕疵，或含次要不准确；\n"
    "0=错误：病害/病原/结论错误，或出现关键幻觉。\n"
    "hallucinated 为 true 当且仅当答案出现标准答案未提及的具体病名、病原、拉丁学名、药剂或用量。\n"
    "只输出一个 JSON 对象，不要输出多余文字，格式："
    "{\"score\": 0或1或2, \"correctness\": \"正确|部分正确|错误\", "
    "\"coverage\": \"完整|部分|缺失\", \"hallucinated\": true或false, \"reason\": \"一句话依据\"}"
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def judge_call(question, gold, evidence, answer, model, host):
    user = (f"题型：{''}\n问题：{question}\n\n标准答案：{gold}\n"
            f"证据要点：{evidence}\n\n待评答案：{answer}\n\n请按要求输出评判 JSON。")
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                     {"role": "user", "content": user}],
        "stream": False,
        "options": {"num_predict": 256, "temperature": 0.1},
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{host}/api/chat", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    return out.get("message", {}).get("content", "").strip()


def parse_judge(text):
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    score = obj.get("score")
    if score not in (0, 1, 2):
        return None
    return {
        "score": int(score),
        "correctness": obj.get("correctness", ""),
        "coverage": obj.get("coverage", ""),
        "hallucinated": bool(obj.get("hallucinated", False)),
        "reason": str(obj.get("reason", ""))[:200],
    }


def evaluate_split(split_dir, qa_by_qid, model, host):
    results = {}
    files = [f for f in os.listdir(split_dir) if re.match(r"results_.+\.jsonl$", f)]
    for fn in sorted(files):
        method = fn[len("results_"):-len(".jsonl")]
        rows = load_jsonl(os.path.join(split_dir, fn))
        judged = []
        for r in rows:
            q = qa_by_qid.get(r["qid"], {})
            gold = q.get("answer", "")
            evidence = "；".join(q.get("evidence_spans", []) or [])
            answer = r.get("answer", "") or ""
            if answer.startswith("[生成失败]") or not answer:
                row = dict(r, judge={"score": 0, "correctness": "错误",
                                     "coverage": "缺失", "hallucinated": False,
                                     "reason": "生成失败或答案为空", "error": "empty"})
                judged.append(row)
                continue
            try:
                raw = judge_call(r["question"], gold, evidence, answer, model, host)
                parsed = parse_judge(raw)
                if parsed is None:
                    row = dict(r, judge={"score": None, "correctness": "未解析",
                                         "coverage": "", "hallucinated": None,
                                         "reason": "裁判输出无法解析", "raw": raw[:200]})
                else:
                    row = dict(r, judge=parsed)
                judged.append(row)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                judged.append(dict(r, judge={"score": None, "correctness": "裁判失败",
                                             "coverage": "", "hallucinated": None,
                                             "reason": str(e)[:200]}))
        results[method] = judged
        with open(os.path.join(split_dir, f"judged_{method}.jsonl"), "w", encoding="utf-8") as f:
            for row in judged:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return results


def aggregate(judged):
    n = len(judged)
    valid = [x["judge"]["score"] for x in judged if x["judge"].get("score") is not None]
    if not valid:
        return {"n": n, "parsed": 0}
    acc = sum(1 for s in valid if s == 2) / len(valid)
    usable = sum(1 for s in valid if s >= 1) / len(valid)
    hall = sum(1 for x in judged if x["judge"].get("hallucinated") is True) / len(valid)
    return {
        "n": n, "parsed": len(valid),
        "Acc(正确=2)": round(acc, 4),
        "Usable(≥1)": round(usable, 4),
        "Err(=0)": round(sum(1 for s in valid if s == 0) / len(valid), 4),
        "MeanScore": round(statistics.mean(valid), 3),
        "HallucRate": round(hall, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    ap.add_argument("--splits", default="test,val")
    args = ap.parse_args()

    summary = {"model": args.model, "note":
               "LLM 自评辅助指标（裁判与生成同为 qwen2.5:7b，存在偏好偏差）；"
               "不替代两名植保专家双人判定，正式诊断准确率不得用本分值冒充专家值。",
               "splits": {}}

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        qa = load_jsonl(os.path.join(DATA, "split", f"qa_{split}.jsonl"))
        qa_by_qid = {q["qid"]: q for q in qa}
        split_dir = os.path.join(OUT, f"seed_{split}")
        if not os.path.isdir(split_dir):
            continue
        judged = evaluate_split(split_dir, qa_by_qid, args.model, args.host)
        summary["splits"][split] = {m: aggregate(rows) for m, rows in judged.items()}
        print(f"=== seed_{split}")
        for m, agg in summary["splits"][split].items():
            print(f"  {m:<14} {agg}")

    with open(os.path.join(OUT, "judge_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n汇总: {os.path.join(OUT, 'judge_summary.json')}")


if __name__ == "__main__":
    main()
