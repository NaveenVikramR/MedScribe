"""
Collect and cache gate signals for the DEV split.

    python scripts/gate_eval/collect_signals.py --backend local
    python scripts/gate_eval/collect_signals.py --backend production   # needs Groq + Postgres + MiniLM

Writes eval_data/gate_eval/signals/dev_<backend>.json. TEST signals are only
ever collected inside scripts/gate_eval/final_test_run.py.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.gate_eval.signals import collect  # noqa: E402

DIR = ROOT / "eval_data" / "gate_eval"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["local", "production"], default="local")
    ap.add_argument("--split", default="dev", choices=["dev"], help="only DEV; TEST is sealed")
    args = ap.parse_args()
    sig = collect(DIR / f"{args.split}.json", args.backend,
                  checkpoint=DIR / "signals" / "partial" / f"{args.split}_{args.backend}.json")
    out = DIR / "signals" / f"{args.split}_{args.backend}.json"
    out.write_text(json.dumps(sig, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n = sum(len(v) for v in sig["cases"].values())
    print(f"wrote {out.relative_to(ROOT)}: {len(sig['cases'])} cases, {n} candidates")


if __name__ == "__main__":
    main()
