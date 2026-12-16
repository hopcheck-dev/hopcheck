from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import yaml
from . import __version__
from .judge import Judge
from .html import render_html
from .runner import load_dataset, load_adapter, load_graph, run, gate
from .report import print_table, junit_xml

DEMO_CASE = """- id: demo-3hop
  question: "Which team approves spend for suppliers owned by Acme Holdings?"
  gold_answer: "The central finance team."
  gold_entities: [acme_holdings, finance_team]
  gold_paths:
    - [[acme_holdings, owns, acme_services],
       [acme_services, contracted_by, dept_x],
       [dept_x, approvals_by, finance_team]]
  tags: [multi-hop]
"""
DEMO_ADAPTER = '''def system(question: str) -> dict:
    """DEMO: replace with your GraphRAG adapter (see README)."""
    return {"answer": "The central finance team.",
            "cited_triples": [("acme_holdings", "owns", "acme_services"),
                              ("acme_services", "contracted_by", "dept_x"),
                              ("dept_x", "approvals_by", "finance_team")],
            "retrieved_triples": [("acme_holdings", "owns", "acme_services"),
                                  ("acme_services", "contracted_by", "dept_x"),
                                  ("dept_x", "approvals_by", "finance_team")],
            "resolved_entities": {"Acme Holdings": "acme_holdings",
                                  "finance team": "finance_team"}}
'''
DEMO_CFG = """dataset: goldens/core.yaml
adapter: {python: "hopcheck_adapter:system"}
judge: {enabled: false, model: gpt-4o-mini, base_url: "https://api.openai.com/v1"}
thresholds: {path_support: 0.85, path_complete: 0.70, citation_validity: 0.95, entity_resolution: 0.90}
max_regression: 0.02
workers: 8
"""

def _load_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def _write_html(path: str, report, baseline, thresholds, problems):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_html(report, baseline, thresholds, problems), encoding="utf-8")
    print(f"html report: {p}")

def main():
    # Windows-safe output: never crash on ✗/— when stdout is redirected
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(prog="hopcheck",
                                 description="Graph-native regression testing for GraphRAG")
    ap.add_argument("--version", action="version", version=f"hopcheck {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="scaffold config, demo golden, demo adapter")
    r = sub.add_parser("run", help="run evals and gate")
    r.add_argument("--config", default="hopcheck.yaml")
    r.add_argument("--baseline", help="baseline.json from a previous promoted run")
    r.add_argument("--out", default="hopcheck-reports")
    r.add_argument("--junit", help="write JUnit XML to this path")
    r.add_argument("--html", nargs="?", const="hopcheck-reports/report.html", default=None,
                   help="write single-file HTML report (optional path; default hopcheck-reports/report.html)")
    r.add_argument("--judge", action="store_true")
    r.add_argument("--no-judge", action="store_true")
    p = sub.add_parser("promote", help="promote a run report to baseline")
    p.add_argument("--report", required=True)
    p.add_argument("--to", default="baseline.json")
    rp = sub.add_parser("report", help="render HTML from an existing run report (no re-run)")
    rp.add_argument("--report", default="hopcheck-reports/latest.json")
    rp.add_argument("--out", default="hopcheck-reports/report.html")
    rp.add_argument("--baseline")
    rp.add_argument("--config", default="hopcheck.yaml")
    args = ap.parse_args()

    if args.cmd == "init":
        for path, content in [("hopcheck.yaml", DEMO_CFG), ("goldens/core.yaml", DEMO_CASE),
                              ("hopcheck_adapter.py", DEMO_ADAPTER)]:
            f = Path(path)
            if f.exists():
                print(f"exists, skipping: {path}"); continue
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content, encoding="utf-8")
            print(f"created: {path}")
        print("\nNext: hopcheck run")
        return

    if args.cmd == "promote":
        try:
            report = _load_json(args.report)
        except (OSError, json.JSONDecodeError) as e:
            print(f"cannot read report: {e}", file=sys.stderr)
            sys.exit(2)
        if not isinstance(report, dict) or "metrics" not in report or "cases" not in report:
            print("not a hopcheck run report (missing metrics/cases) — run 'hopcheck run' first",
                  file=sys.stderr)
            sys.exit(2)
        Path(args.to).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"promoted {args.report} -> {args.to}")
        return

    if args.cmd == "report":
        try:
            report = _load_json(args.report)
            cfg = (yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
                   if Path(args.config).exists() else {}) or {}
        except (OSError, json.JSONDecodeError, yaml.YAMLError) as e:
            print(f"cannot render: {e}", file=sys.stderr)
            sys.exit(2)
        baseline = None
        if args.baseline:
            try:
                baseline = _load_json(args.baseline)
            except (OSError, json.JSONDecodeError) as e:
                print(f"cannot read baseline: {e}", file=sys.stderr)
                sys.exit(2)
        thresholds = cfg.get("thresholds", {})
        problems = gate(report, baseline, thresholds,
                        cfg.get("max_regression", 0.02), cfg.get("max_errors", 0))
        _write_html(args.out, report, baseline, thresholds, problems)
        return

    try:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        cases = load_dataset(cfg["dataset"])
        call = load_adapter(cfg)
        graph = load_graph(cfg.get("graph"))
    except yaml.YAMLError as e:
        print(f"YAML error in config/dataset:\n{e}", file=sys.stderr)
        sys.exit(2)
    except (OSError, KeyError, ValueError, TypeError, ImportError, AttributeError) as e:
        print(f"setup error: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(2)

    enabled = cfg.get("judge", {}).get("enabled", False)
    enabled = True if args.judge else False if args.no_judge else enabled
    judge = None
    if enabled:
        jc = cfg.get("judge", {})
        judge = Judge(jc.get("model", "gpt-4o-mini"),
                      jc.get("base_url", "https://api.openai.com/v1"),
                      jc.get("api_key_env", "OPENAI_API_KEY"),
                      jc.get("timeout", 60))

    report = run(cases, call, judge, graph, cfg.get("workers", 8), cfg["dataset"])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"run-{stamp}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.junit:
        Path(args.junit).write_text(junit_xml(report, cfg.get("thresholds", {})), encoding="utf-8")

    baseline = None
    if args.baseline:
        bpath = Path(args.baseline)
        if not bpath.exists():
            print(f"baseline not found: {bpath} — run 'hopcheck promote' first", file=sys.stderr)
            sys.exit(2)
        try:
            baseline = _load_json(args.baseline)
        except json.JSONDecodeError:
            print(f"baseline is not valid JSON: {bpath} — regenerate with 'hopcheck promote'",
                  file=sys.stderr)
            sys.exit(2)
        if not isinstance(baseline, dict) or "metrics" not in baseline:
            print(f"baseline is not a hopcheck report: {bpath} — regenerate with 'hopcheck promote'",
                  file=sys.stderr)
            sys.exit(2)

    problems = gate(report, baseline, cfg.get("thresholds", {}),
                    cfg.get("max_regression", 0.02), cfg.get("max_errors", 0))
    if args.html:
        _write_html(args.html, report, baseline, cfg.get("thresholds", {}), problems)
    print_table(report, baseline, problems)
    sys.exit(1 if problems else 0)

if __name__ == "__main__":
    main()