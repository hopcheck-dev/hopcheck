"""Optional LLM judge. Any OpenAI-compatible endpoint: OpenAI, Azure, vLLM, Ollama."""
from __future__ import annotations
import json, os, re, urllib.request
from .core import GoldCase, SystemOutput

FAITH_SYS = (
    "You are a strict grounding auditor. You receive a question, evidence triples "
    "(subject, predicate, object), and an answer. The answer claims to satisfy the question; "
    "a short-phrase answer claims that it is the entity the question asks for. Identify every "
    "factual claim the answer makes and decide whether each is supported by the triples, "
    "including by chaining them. Respond ONLY with JSON: "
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
        if not m:
            raise ValueError(f"no JSON in judge response: {content[:200]!r}")
        return json.loads(m.group(0))

    @staticmethod
    def _clamp(x) -> float:
        return max(0.0, min(1.0, float(x)))

    def score(self, case: GoldCase, out: SystemOutput):
        scores, details = {}, {}
        triples = out.cited_triples or out.retrieved_triples[:60]
        if triples:
            try:
                ev = "\n".join(f"({s}, {p}, {o})" for s, p, o in triples[:80])
                r = self._chat(FAITH_SYS,
                               f"QUESTION:\n{case.question}\n\nEVIDENCE:\n{ev}\n\nANSWER:\n{out.answer}")
                if "score" not in r:
                    raise ValueError(f"judge JSON missing 'score': {r}")
                scores["faithfulness"] = self._clamp(r["score"])
                details["unsupported_claims"] = r.get("unsupported_claims", [])
            except Exception as e:
                details["faithfulness_error"] = f"{type(e).__name__}: {e}"
        if case.gold_answer:
            try:
                r = self._chat(CORRECT_SYS, f"REFERENCE:\n{case.gold_answer}\n\nANSWER:\n{out.answer}")
                if "score" not in r:
                    raise ValueError(f"judge JSON missing 'score': {r}")
                scores["answer_correctness"] = self._clamp(r["score"])
                details["correctness_reason"] = r.get("reason", "")
            except Exception as e:
                details["answer_correctness_error"] = f"{type(e).__name__}: {e}"
        return scores, details