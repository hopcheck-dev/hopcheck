"""Terminal table, JUnit XML, JSON (written by cli)."""
from __future__ import annotations
import json
import xml.etree.ElementTree as ET

def print_table(report: dict, baseline: dict | None, problems: list[str]):
    print(f"\n{'metric':<22}{'score':>8}{'baseline':>10}{'delta':>9}")
    print("-" * 49)
    for k, v in sorted(report["metrics"].items()):
        b = baseline["metrics"].get(k) if baseline else None
        row = f"{k:<22}{v:>8.3f}"
        row += f"{b:>10.3f}{v - b:>+9.3f}" if b is not None else f"{'—':>10}{'—':>9}"
        print(row)
    n = len(report["cases"])
    errs = sum(1 for c in report["cases"] if c.get("error"))
    print(f"\n{n} cases, {errs} errors")
    if problems:
        print("\nFAIL")
        for p in problems:
            print(f"  ✗ {p}")
    else:
        print("\nPASS")

def junit_xml(report: dict, thresholds: dict) -> str:
    suite = ET.Element("testsuite", name="hopcheck", tests=str(len(report["cases"])))
    for c in report["cases"]:
        tc = ET.SubElement(suite, "testcase", name=c["id"], classname="hopcheck")
        fails = [f"{k}={v:.3f} < {thresholds[k]:.3f}"
                 for k, v in c["scores"].items() if k in thresholds and v < thresholds[k]]
        if c.get("error"):
            fails.append(c["error"])
        if fails:
            f = ET.SubElement(tc, "failure", message="; ".join(fails))
            f.text = json.dumps(c.get("details", {}), indent=2)
    return ET.tostring(suite, encoding="unicode")