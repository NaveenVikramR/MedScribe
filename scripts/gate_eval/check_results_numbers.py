"""
Fail if docs/RESULTS.md quotes a percentage that no generated output contains.

    python scripts/gate_eval/check_results_numbers.py

Sources: every *.md file in eval_data/gate_eval/results/, plus every float in the
results JSON files and in eval_data/gate_eval/audit_legacy.json, formatted as the
scripts format them (one decimal place).
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "eval_data" / "gate_eval" / "results"
PCT = re.compile(r"\d+\.\d%")


def _floats(x):
    if isinstance(x, float):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _floats(v)
    elif isinstance(x, list):
        for v in x:
            yield from _floats(v)


def known_percentages() -> set[str]:
    known = set()
    for p in RES.glob("*.md"):
        known |= set(PCT.findall(p.read_text(encoding="utf-8")))
    for p in [*RES.glob("*.json"), ROOT / "eval_data" / "gate_eval" / "audit_legacy.json"]:
        for v in _floats(json.loads(p.read_text(encoding="utf-8"))):
            known.add(f"{100 * v:.1f}%")
    return known


def unknown_in(doc: Path) -> list[str]:
    known = known_percentages()
    return sorted({p for p in PCT.findall(doc.read_text(encoding="utf-8")) if p not in known})


def main():
    bad = unknown_in(ROOT / "docs" / "RESULTS.md")
    for b in bad:
        print("NOT FOUND in generated outputs:", b)
    print("OK: every percentage in docs/RESULTS.md is generated" if not bad else f"{len(bad)} unknown")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
