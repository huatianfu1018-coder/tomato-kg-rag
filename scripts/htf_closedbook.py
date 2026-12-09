# -*- coding: utf-8 -*-
"""闭卷基线：不使用任何检索证据，仅凭 Qwen 参数知识回答 669 题。

与 htf_eval 的口径对齐：可答题统计答案要点覆盖率（RefCoverage），不可答题统计
拒答正确率（refusal_ok，含温度阈值编造判定）；另记录答案长度与端到端延迟。

用法（在 scripts 目录下）：
  python -m htf_closedbook --out htf_closedbook
"""
import argparse
import json
import os
import statistics
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag.dataset import load_kg                                  # noqa: E402
from rag.grounded import extract_mentions                        # noqa: E402
from rag.generate import QwenGenerator                           # noqa: E402
from htf_eval import load_jsonl, is_refusal, fabricated_threshold, ENT_CACHE  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "eval")

SYSTEM = ("你是一名番茄叶部病虫害植保专家。请仅凭你已有的知识直接回答种植户的问题；"
          "不要引用证据编号，不要说明“根据提供的证据”。若你确实不确定，回答“无法得知”。")
TAIL = "请直接作答，控制在 120 字以内。"


def ask(gen, question):
    user = f"问题：{question}\n\n{TAIL}"
    payload = {
        "model": gen.model,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": user}],
        "stream": False,
        "options": {"num_predict": gen.num_predict, "temperature": gen.temperature},
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{gen.host}/api/chat", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=gen.timeout) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    return out.get("message", {}).get("content", "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--out", default="htf_closedbook")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    kg = load_kg("htf")
    ent_all = ENT_CACHE(kg)
    gen = QwenGenerator(model=args.model)
    qs = load_jsonl(os.path.join(ROOT, "data", "split", f"htf_{args.split}.jsonl"))
    if args.limit:
        qs = qs[:args.limit]

    rows = []
    for i, q in enumerate(qs, 1):
        t0 = time.perf_counter()
        try:
            ans = ask(gen, q["question"])
        except Exception as e:                                    # noqa: BLE001
            ans = ""
            print(f"[{q['qid']}] 调用失败: {e}")
        dt = (time.perf_counter() - t0) * 1000
        row = {
            "qid": q["qid"], "method": "closed_book", "q_type": q["q_type"],
            "task_type": q["task_type"], "split_origin": q["split_origin"],
            "answerable": q["answerable"], "question": q["question"],
            "answer": ans, "answer_len": len(ans or ""), "latency": round(dt, 1),
            "refusal": is_refusal(ans), "fabricated": fabricated_threshold(ans, ""),
        }
        if q["answerable"]:
            ref = [x for x in extract_mentions(q.get("answer") or "", ent_all)]
            hit = [x for x in ref if x in (ans or "")]
            row["refcov"] = round(len(hit) / len(ref), 4) if ref else None
            row["refusal_ok"] = None
        else:
            row["refcov"] = None
            row["refusal_ok"] = float(row["refusal"] == 1.0 and row["fabricated"] == 0.0)
        rows.append(row)
        if i % 30 == 0:
            print(f"  {i}/{len(qs)}", flush=True)

    ansr = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    refc = [r["refcov"] for r in ansr if r["refcov"] is not None]
    summary = {
        "method": "closed_book", "split": args.split, "n": len(rows),
        "n_answerable": len(ansr), "n_unanswerable": len(unans),
        "RefCoverage": round(statistics.mean(refc), 4) if refc else None,
        "RefusalAcc": round(statistics.mean([r["refusal_ok"] for r in unans]), 4) if unans else None,
        "Fabricated": round(statistics.mean([r["fabricated"] for r in unans]), 4) if unans else None,
        "AnswerLen": round(statistics.mean([r["answer_len"] for r in rows]), 1),
        "Latency_ms": round(statistics.mean([r["latency"] for r in rows]), 1),
        "by_task": {},
    }
    for tt in sorted({r["task_type"] for r in ansr}):
        sub = [r["refcov"] for r in ansr if r["task_type"] == tt and r["refcov"] is not None]
        summary["by_task"][tt] = {"n": len(sub),
                                 "RefCoverage": round(statistics.mean(sub), 4) if sub else None}

    d = os.path.join(OUT, args.out)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "results_closed_book.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(d, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_task"},
                     ensure_ascii=False, indent=2))
    print("saved", d)


if __name__ == "__main__":
    main()
