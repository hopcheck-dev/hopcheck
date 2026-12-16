# HopCheck

**Graph-native regression testing for GraphRAG.**

Your RAG eval says the answer is "0.87 faithful." It can't tell you that retrieval
missed hop 2 of 3 — the answer was right by luck, and the next chunking change
breaks it silently.

HopCheck gates CI on what vector-RAG evals can't see: evidence paths, citation
integrity, and entity resolution. Deterministic by default — no API keys, no
token spend, safe on every pull request.

## Metrics

| Metric | Question it answers | LLM needed? |
|---|---|---|
| `citation_validity` | Did the generator cite evidence it never retrieved? | No |
| `citation_truth` | Do cited triples exist in the actual graph? (graph export) | No |
| `path_support` | How much of each gold evidence chain did retrieval capture? | No |
| `path_complete` | Did retrieval capture at least one full multi-hop chain? | No |
| `entity_resolution` | Were mentions linked to the right canonical nodes (alias-aware)? | No |
| `faithfulness` | Is every claim supported by the cited triples? | Optional judge |
| `answer_correctness` | Does the answer match the reference? | Optional judge |

## Quickstart

    pip install hopcheck
    hopcheck init      # scaffolds hopcheck.yaml, a demo golden, a demo adapter
    hopcheck run       # PASS out of the box

## Works with any stack

Microsoft GraphRAG, LlamaIndex, LangGraph + Neo4j/Neptune, or your own pipeline.
HopCheck doesn't care what built your system — one adapter, four fields:

    def system(question: str) -> dict:
        return {
            "answer": ...,
            "cited_triples": [(s, p, o), ...],       # evidence the answer claims
            "retrieved_triples": [(s, p, o), ...],   # subgraph the retriever pulled
            "resolved_entities": {mention: canonical_id},
        }

Python callable (`adapter: {python: "pkg.mod:system"}`) or HTTP endpoint
(`adapter: {http: "http://localhost:8000/rag"}`).

## Regression gating

    hopcheck run                                      # first real run
    hopcheck promote --report hopcheck-reports/latest.json
    hopcheck run --baseline baseline.json             # every PR gated

Fail on absolute thresholds or regressions beyond `max_regression`. JUnit XML
(`--junit`) for CI annotations. Exit codes: 0 pass, 1 gate failed, 2 setup error.

## Optional LLM judge

`faithfulness` and `answer_correctness` via any OpenAI-compatible endpoint —
OpenAI, Azure, vLLM, Ollama. Off by default; a judge outage never crashes a run.

## Roadmap

- Live-graph citation verification (Neo4j / Neptune adapters)
- Hosted run history, drift charts, team dashboards

## License

Apache-2.0