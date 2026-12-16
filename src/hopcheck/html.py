"""Single-file HTML report. Static, no JS, no external assets. All content escaped."""
from __future__ import annotations
import html
from datetime import datetime, timezone
from . import __version__

CSS = """
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; background: #0d1117; color: #e6edf3;
       font: 15px/1.5 -apple-system, "Segoe UI", Roboto, sans-serif; }
.wrap { max-width: 1100px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 18px; margin: 36px 0 12px; border-bottom: 1px solid #21262d; padding-bottom: 6px; }
.meta { color: #8b949e; font-size: 13px; }
.banner { margin: 20px 0; padding: 14px 18px; border-radius: 8px; font-weight: 700; font-size: 18px; }
.banner.pass { background: #12261e; border: 1px solid #238636; color: #3fb950; }
.banner.fail { background: #2d1214; border: 1px solid #da3633; color: #f85149; }
.banner ul { margin: 8px 0 0; font-weight: 400; font-size: 14px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 12px; }
.card { background: #161b22; border: 1px solid #21262d; border-radius: 8px; padding: 14px; }
.card .name { font-size: 13px; color: #8b949e; font-family: ui-monospace, Consolas, monospace; }
.card .score { font-size: 30px; font-weight: 700; margin: 4px 0; }
.card.ok .score { color: #3fb950; } .card.bad .score { color: #f85149; }
.card .sub { font-size: 12px; color: #8b949e; }
.delta.up { color: #3fb950; } .delta.down { color: #f85149; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid #21262d; }
th { color: #8b949e; font-weight: 600; }
.case { background: #161b22; border: 1px solid #21262d; border-radius: 8px;
        padding: 18px; margin: 14px 0; }
.case .head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
.case .id { font-family: ui-monospace, Consolas, monospace; font-weight: 700; }
.tag { display: inline-block; background: #1f2937; border: 1px solid #30363d; color: #8b949e;
       border-radius: 12px; padding: 1px 10px; font-size: 12px; margin-left: 6px; }
.status { font-weight: 700; font-size: 13px; }
.status.pass { color: #3fb950; } .status.fail { color: #f85149; } .status.error { color: #d29922; }
.q { color: #8b949e; font-style: italic; margin: 8px 0 2px; }
.a { margin: 0 0 12px; }
.chain { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 8px 0; }
.triple { font-family: ui-monospace, Consolas, monospace; font-size: 13px;
          border-radius: 6px; padding: 4px 9px; border: 1px solid; }
.triple b { font-weight: 700; } .triple i { font-style: normal; opacity: .75; margin: 0 5px; }
.triple.ok   { background: #12261e; border-color: #238636; color: #3fb950; }
.triple.warn { background: #272115; border-color: #9e6a03; color: #d29922; }
.triple.bad  { background: #2d1214; border-color: #da3633; color: #f85149; }
.arrow { color: #484f58; }
.legend { font-size: 12px; color: #8b949e; margin: 6px 0 0; }
.findings { margin: 12px 0 0; padding: 10px 14px; border-radius: 6px; font-size: 13px;
            background: #2d1214; border: 1px solid #da3633; }
.findings.warn { background: #272115; border-color: #9e6a03; }
.findings .t { font-weight: 700; color: #f85149; }
.findings.warn .t { color: #d29922; }
.findings code { font-family: ui-monospace, Consolas, monospace; }
.findings li { margin: 3px 0; }
footer { margin-top: 48px; color: #484f58; font-size: 12px; }
"""

def _esc(x) -> str:
    return html.escape(str(x))

def _triple_html(t, state: str) -> str:
    s, p, o = (_esc(x) for x in t)
    title = {"ok": "retrieved and cited", "warn": "retrieved but NOT cited",
             "bad": "NOT retrieved"}[state]
    return f'<span class="triple {state}" title="{title}"><b>{s}</b><i>{p}</i><b>{o}</b></span>'

def _chain(pd: dict) -> str:
    parts = []
    for t, ret, cit in zip(pd.get("triples", []), pd.get("retrieved", []), pd.get("cited", [])):
        state = "bad" if not ret else ("ok" if cit else "warn")
        parts.append(_triple_html(t, state))
    return '<div class="chain">' + '<span class="arrow">→</span>'.join(parts) + "</div>"

def _case_status(c: dict, thresholds: dict) -> str:
    if c.get("error"):
        return "error"
    if any(k in thresholds and v < thresholds[k] for k, v in c.get("scores", {}).items()):
        return "fail"
    return "pass"

def _findings(c: dict) -> str:
    d = c.get("details", {})
    blocks = []
    panels = [
        ("hallucinated_citations", "Cited but never retrieved", False),
        ("fabricated_triples", "Cited but absent from the ground-truth graph", False),
        ("missing_entities", "Unresolved gold entities", False),
        ("unsupported_claims", "Claims the judge could not ground", False),
    ]
    for key, title, warn in panels:
        items = d.get(key) or []
        if items:
            lis = "".join(f"<li><code>{_esc(i)}</code></li>" for i in items)
            cls = "findings warn" if warn else "findings"
            blocks.append(f'<div class="{cls}"><span class="t">{title}</span><ul>{lis}</ul></div>')
    for key in ("faithfulness_error", "answer_correctness_error", "judge_error"):
        if d.get(key):
            blocks.append(f'<div class="findings warn"><span class="t">Judge issue</span> '
                          f'<code>{_esc(d[key])}</code></div>')
    if c.get("error"):
        blocks.append(f'<div class="findings"><span class="t">Adapter error</span> '
                      f'<code>{_esc(c["error"])}</code></div>')
    return "".join(blocks)

def render_html(report: dict, baseline: dict | None = None,
                thresholds: dict | None = None, problems: list[str] | None = None) -> str:
    thresholds = thresholds or {}
    problems = problems or []
    metrics = report.get("metrics", {})
    cases = report.get("cases", [])
    errors = sum(1 for c in cases if c.get("error"))

    if problems:
        banner = ('<div class="banner fail">FAIL<ul>'
                  + "".join(f"<li>{_esc(p)}</li>" for p in problems) + "</ul></div>")
    else:
        banner = '<div class="banner pass">PASS — all thresholds and regression checks satisfied</div>'

    cards = []
    for k, v in sorted(metrics.items()):
        bad = k in thresholds and v < thresholds[k]
        sub = f"threshold {thresholds[k]:.2f}" if k in thresholds else "no threshold"
        if baseline and k in baseline.get("metrics", {}):
            delta = v - baseline["metrics"][k]
            cls = "up" if delta >= 0 else "down"
            sub += f' · <span class="delta {cls}">{delta:+.3f} vs baseline</span>'
        cards.append(f'<div class="card {"bad" if bad else "ok"}"><div class="name">{_esc(k)}</div>'
                     f'<div class="score">{v:.3f}</div><div class="sub">{sub}</div></div>')

    tag_rows = []
    keys = sorted(metrics)
    for tag, vals in sorted(report.get("per_tag", {}).items()):
        cells = "".join(f"<td>{vals[k]:.3f}</td>" if k in vals else "<td>—</td>" for k in keys)
        tag_rows.append(f"<tr><td>{_esc(tag)}</td>{cells}</tr>")
    tag_table = ""
    if tag_rows:
        head = "".join(f"<th>{_esc(k)}</th>" for k in keys)
        tag_table = ("<h2>By tag</h2><table><tr><th>tag</th>" + head + "</tr>"
                     + "".join(tag_rows) + "</table>")

    case_html = []
    for c in cases:
        st = _case_status(c, thresholds)
        tags = "".join(f'<span class="tag">{_esc(t)}</span>' for t in c.get("tags", []))
        chains = "".join(_chain(pd) for pd in c.get("details", {}).get("path_details", []))
        legend = ('<div class="legend">🟢 retrieved + cited · 🟡 retrieved, not cited · '
                  '🔴 not retrieved</div>') if chains else ""
        scores = " · ".join(f"{_esc(k)} {v:.3f}" for k, v in sorted(c.get("scores", {}).items()))
        case_html.append(
            f'<div class="case"><div class="head"><span class="id">{_esc(c.get("id", ""))}{tags}</span>'
            f'<span class="status {st}">{st.upper()}</span></div>'
            f'<div class="q">{_esc(c.get("question", ""))}</div>'
            f'<div class="a">{_esc(c.get("answer", ""))}</div>'
            f"{chains}{legend}{_findings(c)}"
            f'<div class="meta" style="margin-top:10px">{scores}</div></div>')

    judge = report.get("judge") or "off"
    sha = (report.get("dataset_sha256") or "")[:12]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HopCheck report</title><style>{CSS}</style></head>
<body><div class="wrap">
<h1>HopCheck report</h1>
<div class="meta">{_esc(report.get("created_at", ""))} · dataset {_esc(sha)} · judge {_esc(judge)}
 · {len(cases)} cases, {errors} errors</div>
{banner}
<h2>Metrics</h2><div class="cards">{''.join(cards)}</div>
{tag_table}
<h2>Cases</h2>{''.join(case_html)}
<footer>HopCheck v{__version__} · generated {now} · single file, no external assets</footer>
</div></body></html>"""