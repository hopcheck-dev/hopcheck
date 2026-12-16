# HopCheck

[![PyPI](https://img.shields.io/pypi/v/hopcheck)](https://pypi.org/project/hopcheck/)
[![Python](https://img.shields.io/pypi/pyversions/hopcheck)](https://pypi.org/project/hopcheck/)
[![License](https://img.shields.io/pypi/l/hopcheck)](LICENSE)

**Graph-native regression testing for GraphRAG.**

Your RAG eval says the answer is "0.87 faithful." It can't tell you that retrieval
missed hop 2 of 3 — the answer was right by luck, and the next chunking change
breaks it silently.

HopCheck gates CI on what vector-RAG evals can't see: evidence paths, citation
integrity, and entity resolution. Deterministic by default — no API keys, no
token spend, safe on every pull request.

## Install

```bash
pip install hopcheck
```

or with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install hopcheck    # permanent global CLI
uvx hopcheck --version      # or run straight from PyPI, no install
```

Python 3.10+. One dependency (`pyyaml`). NetworkX is imported lazily from your
environment only if you use a live-graph source — HopCheck itself stays light.

## Quickstart

```bash
hopcheck init      # scaffolds hopcheck.yaml, a demo golden, a demo adapter
hopcheck run       # PASS out of the box
```

## Metrics

| Metric | Question it answers | LLM needed? |
|---|---|---|
| `citation_validity` | Did the generator cite evidence it never retrieved? | No |
| `citation_truth` | Do cited triples exist in the ground-truth graph? | No |
| `path_support` | How much of each gold evidence chain did retrieval capture? | No |
| `path_complete` | Did retrieval capture at least one full multi-hop chain? | No |
| `entity_resolution` | Were mentions linked to the right canonical nodes (alias-aware)? | No |
| `faithfulness` | Is every claim supported by the cited triples? | Optional judge |
| `answer_correctness` | Does the answer match the reference? | Optional judge |

## Works with any stack

Microsoft GraphRAG, LlamaIndex, LangGraph + Neo4j/Neptune/NetworkX, or your own
pipeline. HopCheck doesn't care what built your system — one adapter, four fields:

```python
def system(question: str) -> dict:
    return {
        "answer": ...,
        "cited_triples": [(s, p, o), ...],       # evidence the answer claims
        "retrieved_triples": [(s, p, o), ...],   # subgraph the retriever pulled
        "resolved_entities": {mention: canonical_id},
    }
```

Python callable (`adapter: {python: "pkg.mod:system"}`) or HTTP endpoint
(`adapter: {http: "http://localhost:8000/rag"}`).

## Golden cases

Goldens are YAML (or JSONL). The heart of each case is `gold_paths` — the
evidence chains a correct answer must traverse:

```yaml
- id: supplier-approvals-3hop
  question: "Which team approves spend for suppliers owned by Acme Holdings?"
  gold_answer: "The central finance team."
  gold_entities: [acme_holdings, finance_team]
  aliases: {acme_holdings: ["Acme Holdings Ltd", "Acme group"]}
  gold_paths:
    - [[acme_holdings, owns, acme_services],
       [acme_services, contracted_by, dept_x],
       [dept_x, approvals_by, finance_team]]
  tags: [multi-hop, 3-hop]
```

- `gold_paths` — each path is an ordered triple chain; multiple paths = alternative valid evidence routes
- `aliases` — acceptable surface forms for entity resolution
- `tags` — reports break down per tag, so tag by hop count (`1-hop`, `2-hop`, `3-hop`) and watch exactly where you regress

## Verify citations against your live graph

`citation_truth` checks cited triples against the ground-truth graph. A citation
can pass `citation_validity` (it *was* retrieved) yet fail `citation_truth` (it
doesn't exist in the graph) — retriever and generator **jointly** inventing facts.
No vector-RAG eval expresses that failure.

NetworkX (object, factory, or GraphML):

```yaml
graph: {networkx: "myproj.graph:G", predicate_attr: predicate}
graph: {graphml: "graph.graphml"}
```

No NetworkX install required:

```yaml
graph: {node_link: "graph.json"}     # nx.node_link_data export
graph: graph_export.jsonl            # [["s","p","o"], ...] per line
```

Predicates are read from edge attributes (default key: `predicate`); MultiDiGraph
string keys work as fallback; undirected graphs match both directions. Edges
without a predicate are skipped and reported, never silently.

## Regression gating

```bash
hopcheck run                                      # first real run
hopcheck promote --report hopcheck-reports/latest.json
hopcheck run --baseline baseline.json             # every PR gated
```

Fail on absolute `thresholds` or drops beyond `max_regression` versus the
baseline. Commit `baseline.json` and your goldens — they are the gate's reference.

Outputs: terminal table, `hopcheck-reports/run-*.json` + `latest.json`, and JUnit
XML (`--junit`) for CI annotations. Exit codes: **0** pass, **1** gate failed,
**2** setup error.

Recommended PR command (deterministic, free, fast):

```bash
hopcheck run --baseline baseline.json --no-judge --junit hopcheck.xml
```

## Optional LLM judge — fully local with Ollama

`faithfulness` and `answer_correctness` via any OpenAI-compatible endpoint —
OpenAI, Azure, vLLM, or **Ollama**, so no data ever leaves your machine:

```bash
ollama pull qwen2.5:7b
```

```yaml
judge:
  enabled: true
  model: qwen2.5:7b
  base_url: "http://localhost:11434/v1"
  timeout: 120        # local inference is slower than an API
workers: 2            # don't queue 8 cases behind one local model
```

No API key needed for Ollama. A judge outage never crashes a run — deterministic
metrics still gate. Keep CI on `--no-judge` and run the judge locally or nightly;
re-promote the baseline whenever you swap judge models (scores shift between models).

## Configuration reference

```yaml
dataset: goldens/core.yaml
adapter: {python: "hopcheck_adapter:system"}   # or {http: "http://localhost:8000/rag"}

graph: {networkx: "networkx_graph:GRAPH", predicate_attr: predicate}  # optional

judge:
  enabled: false                # deterministic by default; enable for semantic checks
  model: gpt-4o-mini
  base_url: "https://api.openai.com/v1"
  api_key_env: OPENAI_API_KEY
  timeout: 60

thresholds:
  path_support: 0.85
  path_complete: 0.70
  citation_validity: 0.95
  citation_truth: 0.95
  entity_resolution: 0.90
max_regression: 0.02            # max allowed drop vs baseline, per metric
max_errors: 0                   # adapter errors tolerated per run
workers: 8
```

## Roadmap

- Live-graph citation verification: **NetworkX ✅ (v0.1.1)**; Neo4j / Neptune next
- Single-file HTML report
- Hosted run history, drift charts, team dashboards

## License

Apache-2.0