# -*- coding: utf-8 -*-
"""
实体级幻觉抑制度量（本机规则版，不依赖断言抽取器）。

思路：论文中“幻觉”最难落地的是断言级抽取，但农业问答里真正误导用户的是
“无据病名 / 无据药剂 / 无据剂量”。本模块用知识库实体词典做最长匹配，
统计答案中出现的实体中，有多少能在**本次实际给出的证据**里找到落点。

指标：
  ESR  Evidence Support Rate   证据支撑率 = 1 - UER
  UER  Unsupported Entity Rate 无据实体率
  UnsupDisease 答案是否含证据外的病名（0/1）
  DoseUER 答案中的数值型剂量（%、倍液、g/L、ml 等）未在证据中出现占比
"""
import re

RISK_TYPES = {"病害", "害虫", "病原", "农药", "防治措施"}
DOSE_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|％|倍|g/L|g／L|克/升|毫升|mL|ml|mg|毫克|千克|kg|升|L)")


def build_entity_dict(kg):
    """name -> type，仅保留高风险类型；同名取首见。"""
    d = {}
    for eid, e in kg.entities.items():
        t = e.get("type")
        if t in RISK_TYPES and e.get("name") and len(e["name"]) >= 2:
            d.setdefault(e["name"], t)
    return d


def extract_mentions(text, ent_dict):
    """最长匹配抽取实体提及（避免“番茄早疫病”被误切成“早疫病”之外的片段）。"""
    if not text:
        return set()
    names = sorted(ent_dict, key=len, reverse=True)
    hit = set()
    i, n = 0, len(text)
    while i < n:
        for nm in names:
            if text.startswith(nm, i):
                hit.add(nm)
                i += len(nm)
                break
        else:
            i += 1
    return hit


def evidence_names(results):
    s = set()
    for r in results:
        t = r["triple"]
        s.add(t["head"])
        s.add(t["tail"])
    return s


def evidence_text(results):
    return " ".join(f"{r['triple']['head']}{r['triple']['relation']}{r['triple']['tail']}"
                    f"{r['triple'].get('evidence_span', '')}" for r in results)


def entity_groundedness(answer, results, ent_dict):
    """返回 ESR / UER / 无据病名标志 / 剂量无据率。"""
    if not answer:
        return {"esr": None, "uer": None, "unsup_disease": None, "dose_uer": None}
    ment = extract_mentions(answer, ent_dict)
    ev = evidence_names(results)
    uns = {m for m in ment if m not in ev}
    uer = len(uns) / len(ment) if ment else 0.0
    unsup_dis = None
    if ment:
        unsup_dis = 1.0 if any(ent_dict[m] == "病害" for m in uns) else 0.0
    # 剂量级
    doses = set(DOSE_RE.findall(answer))
    ev_text = evidence_text(results)
    bad = [d for d in doses if d.replace(" ", "") not in ev_text.replace(" ", "")]
    dose_uer = len(bad) / len(doses) if doses else None
    return {"esr": round(1.0 - uer, 4), "uer": round(uer, 4),
            "unsup_disease": unsup_dis, "dose_uer": None if dose_uer is None else round(dose_uer, 4)}
