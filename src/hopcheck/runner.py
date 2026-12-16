"""Dataset loading, adapters, execution, aggregation, gating."""
from __future__ import annotations
import hashlib, importlib, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import yaml
from .core import (GoldCase, SystemOutput, CaseResult, norm_triple,
                   citation_validity, path_metrics, entity_resolution, citation_truth)
from .judge import Judge

def load_dataset(path: str) -> list[GoldCase]:
    p = Path(path)
    raw = (yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix in {".yaml", ".yml"}
           else [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
    if not raw:
        raise ValueError(f"dataset is empty: {p}")
    cases = []
    for r in raw:
        paths = [[tuple(t) for t in gp] for gp in r.get("gold_paths", [])]
        for gp in paths:
            for t in gp:
                if len(t) != 3:
                    raise ValueError(f"case {r['id']}: triple must have 3 elements, got {t}")
        cases.append(GoldCase(
            id=str(r["id"]), question=r["question"], gold_answer=r.get("gold_answer", ""),
            gold_entities=r.get("gold_entities", []), gold_paths=paths,
            aliases=r.get("aliases", {}), tags=r.get("tags", [])))
    return cases

def _ensure_cwd_on_path():
    cwd = str(Path.cwd())          # console scripts don't put CWD on sys.path
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

def load_adapter(cfg: dict):
    a = cfg["adapter"]
    if "http" in a:
        def call(question: str):
            req = urllib.request.Request(a["http"], data=json.dumps({"question": question}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=a.get("timeout", 120)) as r:
                return json.loads(r.read())
        return call
    mod, attr = a["python"].split(":")
    _ensure_cwd_on_path()
    return getattr(importlib.import_module(mod), attr)

# ---- ground-truth graph sources for citation_truth ----

def _require_networkx():
    try:
        import networkx as nx
    except ImportError as e:
        raise ImportError("this graph source requires networkx — install it in your env "
                          "(uv pip install networkx / pip install networkx)") from e
    return nx

def _warn_skipped(skipped: int, attr: str):
    if skipped:
        print(f"hopcheck: {skipped} graph edge(s) skipped — no '{attr}' attribute "
              f"(set graph.predicate_attr to match your schema)", file=sys.stderr)

def _jsonl_triples(path: Path) -> set:
    graph = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        if len(t) != 3:
            raise ValueError(f"graph export line must be a 3-element list: {t!r}")
        graph.add(norm_triple(t))
    return graph

def _node_link_triples(path: Path, attr: str) -> set:
    """NetworkX node-link JSON — parsed with stdlib, no networkx import needed.
    Handles both the modern 'edges' key and the legacy 'links' key."""
    data = json.loads(path.read_text(encoding="utf-8"))
    edges = data.get("edges", data.get("links", []))
    directed = data.get("directed", True)
    triples, skipped = set(), 0
    for e in edges:
        p = e.get(attr)
        if p is None and isinstance(e.get("key"), str):
            p = e["key"]
        if p is None:
            skipped += 1
            continue
        triples.add(norm_triple((e["source"], p, e["target"])))
        if not directed:
            triples.add(norm_triple((e["target"], p, e["source"])))
    _warn_skipped(skipped, attr)
    return triples

def _nx_triples(G, attr: str) -> set:
    triples, skipped = set(), 0
    directed = G.is_directed()
    if G.is_multigraph():
        it = ((u, v, data.get(attr, k if isinstance(k, str) else None))
              for u, v, k, data in G.edges(keys=True, data=True))
    else:
        it = ((u, v, data.get(attr)) for u, v, data in G.edges(data=True))
    for u, v, p in it:
        if p is None:
            skipped += 1
            continue
        triples.add(norm_triple((u, p, v)))
        if not directed:
            triples.add(norm_triple((v, p, u)))
    _warn_skipped(skipped, attr)
    return triples

def load_graph(spec) -> set | None:
    """Ground-truth graph for citation_truth. Accepted forms:
      "triples.jsonl"             — one ["s","p","o"] per line (stdlib only)
      {node_link: "graph.json"}   — NetworkX node-link JSON (stdlib only)
      {graphml: "graph.graphml"}  — GraphML file (requires networkx)
      {networkx: "pkg.mod:attr"}  — graph object or zero-arg factory (requires networkx)
    Dict forms accept predicate_attr (default "predicate").
    """
    if not spec:
        return None
    if isinstance(spec, str):
        return _jsonl_triples(Path(spec))
    if not isinstance(spec, dict):
        raise ValueError(f"graph must be a path or a mapping, got {type(spec).__name__}")
    attr = spec.get("predicate_attr", "predicate")
    if "node_link" in spec:
        return _node_link_triples(Path(spec["node_link"]), attr)
    if "graphml" in spec:
        nx = _require_networkx()
        return _nx_triples(nx.read_graphml(spec["graphml"]), attr)
    if "networkx" in spec:
        _require_networkx()
        mod, name = spec["networkx"].split(":")
        _ensure_cwd_on_path()
        obj = getattr(importlib.import_module(mod), name)
        if callable(obj):
            obj = obj()
        if not hasattr(obj, "edges") or not hasattr(obj, "is_directed"):
            raise ValueError(f"{spec['networkx']} did not resolve to a NetworkX graph")
        return _nx_triples(obj, attr)
    raise ValueError(f"graph mapping needs one of: node_link, graphml, networkx — got {list(spec)}")

def _triples(xs) -> list:
    out = []
    for t in xs:
        t = tuple(t)
        if len(t) != 3:
            raise ValueError(f"triple must have 3 elements, got {t!r}")
        out.append(t)
    return out

def coerce(out) -> SystemOutput:
    if isinstance(out, SystemOutput):
        return out
    return SystemOutput(answer=out.get("answer", ""),
                        cited_triples=_triples(out.get("cited_triples", [])),
                        retrieved_triples=_triples(out.get("retrieved_triples", [])),
                        resolved_entities=out.get("resolved_entities", {}))

def eval_case(case: GoldCase, call, judge: Judge | None, graph: set | None) -> CaseResult:
    try:
        out = coerce(call(case.question))
    except Exception as e:
        return CaseResult(case.id, case.tags, {}, error=f"{type(e).__name__}: {e}",
                          question=case.question)
    scores, details = {}, {}
    for res in (citation_validity(case, out), path_metrics(case, out),
                entity_resolution(case, out), citation_truth(case, out, graph)):
        if res:
            scores.update(res[0]); details.update(res[1])
    if judge:
        s, d = judge.score(case, out)
        scores.update(s); details.update(d)
    return CaseResult(case.id, case.tags, scores, details,
                      question=case.question, answer=out.answer)

def _mean(xs):
    return sum(xs) / len(xs) if xs else None

def run(cases, call, judge, graph, workers: int, dataset_path: str) -> dict:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda c: eval_case(c, call, judge, graph), cases))
    keys = sorted({k for r in results for k in r.scores})
    overall = {k: _mean([r.scores[k] for r in results if k in r.scores]) for k in keys}
    per_tag = {}
    for tag in sorted({t for r in results for t in r.tags}):
        rs = [r for r in results if tag in r.tags]
        per_tag[tag] = {k: v for k in keys
                        if (v := _mean([r.scores[k] for r in rs if k in r.scores])) is not None}
    return {"created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
            "judge": judge.model if judge else None,
            "metrics": {k: v for k, v in overall.items() if v is not None},
            "per_tag": per_tag, "cases": [asdict(r) for r in results]}

def gate(report: dict, baseline: dict | None, thresholds: dict,
         max_regression: float, max_errors: int = 0) -> list[str]:
    problems = []
    errors = [c for c in report["cases"] if c.get("error")]
    if len(errors) > max_errors:
        problems.append(f"{len(errors)} case error(s) exceeds max_errors={max_errors}")
    for k, v in report["metrics"].items():
        if k in thresholds and v < thresholds[k]:
            problems.append(f"{k}={v:.3f} below threshold {thresholds[k]:.3f}")
        if baseline and k in baseline.get("metrics", {}):
            delta = v - baseline["metrics"][k]
            if delta < -max_regression:
                problems.append(f"{k} regressed {delta:+.3f} (allowed -{max_regression:.3f})")
    return problems