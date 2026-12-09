# -*- coding: utf-8 -*-
"""
Qwen 路由生成器：经 Ollama 原生 HTTP API 调用 qwen2.5:7b。

- 按 q_type 选择专用提示词模板（四类路由）。
- 证据来自检索返回的三元组，逐条附带溯源编号。
- 硬约束：只依据给定证据作答；证据不足时明确说明缺失，不得补写无依据内容。
- dry_run=True 时不调用模型，仅组装上下文与提示词（用于纯召回评测）。
"""
import json, os, urllib.request, urllib.error

ROUTE_TEMPLATE = {
    "诊断判别型": "你是番茄植保诊断助手。依据下面证据判断最可能的病害，给出病原（含拉丁学名，若证据有）；"
                  "若证据不足以确诊，明确列出缺失信息，不要猜测。",
    "防治方案型": "你是番茄植保防治助手。依据证据给出农业/栽培措施与可选药剂；药剂用量、安全间隔期证据未给出时，"
                  "标注“需查阅当地植保部门规定”，不得编造剂量。",
    "发病条件型": "依据证据说明该病害易发的温湿度/环境条件与主要传播途径；证据未覆盖的条件不要补写。",
    "症状鉴别区分型": "依据证据对比相关病害在症状、霉层颜色、发生条件或传播介体上的区分点；证据不足处说明。",
}
DEFAULT_TEMPLATE = "依据下面证据回答问题；只使用证据中的信息，证据不足时说明缺失。"

SYSTEM_CONSTRAINT = (
    "回答必须可回溯到所给证据三元组；每条诊断结论、药剂、病原都应能对应到证据编号。"
    "禁止引入证据之外的病名、药剂或用量。"
)


class QwenGenerator:
    def __init__(self, model="qwen2.5:7b", host=None, temperature=0.2,
                 num_predict=256, dry_run=False, timeout=300,
                 use_routing=True, use_provenance=True):
        self.model = model
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.temperature = temperature
        self.num_predict = num_predict
        self.dry_run = dry_run
        self.timeout = timeout
        self.use_routing = use_routing
        self.use_provenance = use_provenance

    def _evidence_block(self, results):
        lines = []
        for r in results:
            t = r["triple"]
            if self.use_provenance:
                lines.append(f"[{r['tid']}] {t['head']} —{t['relation']}→ {t['tail']}；"
                             f"证据：{t.get('evidence_span', '')}")
            else:
                lines.append(f"{t['head']} —{t['relation']}→ {t['tail']}；"
                             f"证据：{t.get('evidence_span', '')}")
        return "\n".join(lines)

    def build_prompt(self, question, q_type, results):
        if self.use_routing:
            template = ROUTE_TEMPLATE.get(q_type, DEFAULT_TEMPLATE)
        else:
            template = DEFAULT_TEMPLATE
        evidence = self._evidence_block(results)
        if self.use_provenance:
            tail = "请按上述要求作答，并在结论后括注依据的证据编号。"
            system_constraint = SYSTEM_CONSTRAINT
        else:
            tail = "请依据下面证据作答。"
            system_constraint = "只使用证据中的信息，证据不足时说明缺失。"
        user = (f"问题：{question}\n\n证据三元组：\n{evidence}\n\n{tail}")
        system = f"{template}\n{system_constraint}"
        return system, user

    def generate(self, question, q_type, results):
        system, user = self.build_prompt(question, q_type, results)
        used_tids = [r["tid"] for r in results] if self.use_provenance else []
        if self.dry_run:
            return {"answer": "", "used_tids": used_tids, "dry_run": True,
                    "system": system, "user": user}
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            "options": {"num_predict": self.num_predict, "temperature": self.temperature},
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(f"{self.host}/api/chat", data=data,
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            return {"answer": out.get("message", {}).get("content", "").strip(),
                    "used_tids": used_tids, "dry_run": False,
                    "eval_count": out.get("eval_count"), "done_reason": out.get("done_reason")}
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return {"answer": f"[生成失败] {e}", "used_tids": used_tids,
                    "dry_run": False, "error": str(e)}
