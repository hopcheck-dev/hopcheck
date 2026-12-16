"""Types and deterministic, graph-native metrics. No LLM, no network."""
from __future__ import annotations
from dataclasses import dataclass, field

Triple = tuple[str, str, str]

def norm(s: str) -> str:
    return " ".join(str(s).strip().lower().split())

def norm_triple(t) -> Triple:
    return (norm(t[0]), norm(t[1]), norm(t[2]))

@dataclass
class GoldCase:
    id: str
    question: str
    gold_answer: str = ""
    gold_entities: list[str] = field(default_factory=list)
    gold_paths: list[list[Triple]] = field(default_factory=list)
    aliases: dict[str, list[str]] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

@dataclass
class SystemOutput:
    answer: str
    cited_triples: list[Triple] = field(default_factory=list)
    retrieved_triples: list[Triple] = field(default_factory=list)
    resolved_entities: dict[str, str] = field(default_factory=dict)

@dataclass
class CaseResult:
    id: str
    tags: list[str]
    scores: dict[str, float]
    details: dict = field(default_factory=dict)
    error: str | None = None
    question: str = ""
    answer: str = ""

# ---- deterministic metrics: each returns (scores, details) or None if N/A ----

def citation_validity(case: GoldCase, out: SystemOutput):
    """Fraction of cited triples that exist in the retrieved subgraph.
    A cited triple not in the subgraph = fabricated evidence by the generator."""
    if not out.cited_triples:
        if not case.gold_paths:
            return None
        return {"citation_validity": 0.0}, {"note": "no citations produced"}
    retrieved = {norm_triple(t) for t in out.retrieved_triples}
    cited = [norm_triple(t) for t in out.cited_triples]
    bad = [t for t in cited if t not in retrieved]
    return ({"citation_validity": 1.0 - len(bad) / len(cited)},
            {"hallucinated_citations": bad})

def path_metrics(case: GoldCase, out: SystemOutput):
    """Multi-hop coverage: per gold evidence path, fraction of its triples
    present in the retrieved subgraph. path_complete = at least one full chain.
    path_details carries per-hop retrieved/cited status for the HTML report."""
    if not case.gold_paths:
        return None
    retrieved = {norm_triple(t) for t in out.retrieved_triples}
    cited = {norm_triple(t) for t in out.cited_triples}
    coverage, path_details = [], []
    for path in case.gold_paths:
        p = [norm_triple(t) for t in path]
        hits = sum(t in retrieved for t in p)
        coverage.append(hits / len(p))
        path_details.append({
            "triples": [list(t) for t in path],
            "retrieved": [t in retrieved for t in p],
            "cited": [t in cited for t in p],
            "coverage": hits / len(p),
        })
    return ({"path_support": sum(coverage) / len(coverage),
             "path_complete": float(any(c == 1.0 for c in coverage))},
            {"per_path_coverage": coverage, "path_details": path_details})

def entity_resolution(case: GoldCase, out: SystemOutput):
    """Recall of gold entities among canonical IDs the system resolved to.
    Alias-aware: gold aliases count as acceptable resolutions."""
    if not case.gold_entities:
        return None
    resolved = {norm(v) for v in out.resolved_entities.values()}
    missing = []
    for e in case.gold_entities:
        acceptable = {norm(e)} | {norm(a) for a in case.aliases.get(e, [])}
        if not acceptable & resolved:
            missing.append(e)
    recall = 1.0 - len(missing) / len(case.gold_entities)
    return {"entity_resolution": recall}, {"missing_entities": missing}

def citation_truth(case: GoldCase, out: SystemOutput, graph: set[Triple] | None):
    """Cited triples verified against the ground-truth graph export (not just
    the retrieved subgraph). Catches retriever+generator jointly inventing facts."""
    if graph is None or not out.cited_triples:
        return None
    cited = [norm_triple(t) for t in out.cited_triples]
    bad = [t for t in cited if t not in graph]
    return ({"citation_truth": 1.0 - len(bad) / len(cited)},
            {"fabricated_triples": bad})