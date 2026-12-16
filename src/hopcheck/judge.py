"""Optional LLM judge. Any OpenAI-compatible endpoint: OpenAI, Azure, vLLM, Ollama."""
from __future__ import annotations
import json, os, re, urllib.request
from .core import GoldCase, SystemOutput

FAITH_SYS = (
    "You are a strict grounding auditor. Given evidence triples (subject, predicate, object) "
    "and an answer, identify every factual claim in the answer and decide whether it is supported "
    "by the triples, including by chaining them. Respond ONLY with JSON: "
    '{"score": <float 0-1, supported claims / total claims>, "unsupported_claims": [<string>...]}. '
    "If the answer makes no factual claims, score 1.0."
)
CORRECT_SYS = (
    "You grade answer correctness against a reference answer. Ignore style and wording. "
    'Respond ONLY with JSON: {"score": <float 0-1>, "reason": <short string>}. '
    "1.0 = semantically equivalent, 0.0 = wrong or contradictory."
)

class Judge:
    def __init__(self, model: str, base_url: str, api_key_env: str = "OPENAI_API_KEY", timeout: int = 60):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = os.environ.get(api_key_env, "")
        self.timeout = timeout

    def _chat(self, system: str, user: str) -> dict:
        body = json.dumps({"model": self.model, "temperature": 0,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(self.url, data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            content = json.loads(r.read())["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", content, re.S)
        return json.loads(m.group(0)) if m else {}

    def score(self, case: GoldCase, out: SystemOutput):
        scores, details = {}, {}
        triples = out.cited_triples or out.retrieved_triples[:60]
        try:
            if triples:
                ev = "\n".join(f"({s}, {p}, {o})" for s, p, o in triples[:80])
                r = self._chat(FAITH_SYS, f"EVIDENCE:\n{ev}\n\nANSWER:\n{out.answer}")
                scores["faithfulness"] = float(r.get("score", 0.0))
                details["unsupported_claims"] = r.get("unsupported_claims", [])
            if case.gold_answer:
                r = self._chat(CORRECT_SYS, f"REFERENCE:\n{case.gold_answer}\n\nANSWER:\n{out.answer}")
                scores["answer_correctness"] = float(r.get("score", 0.0))
                details["correctness_reason"] = r.get("reason", "")
        except Exception as e:  # judge outage must not crash CI; deterministic metrics still gate
            details["judge_error"] = f"{type(e).__name__}: {e}"
        return scores, details