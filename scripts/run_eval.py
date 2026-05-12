"""Threshold gate for Lab 24 Phase A evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_lab24 import run_phase_a


def parse_thresholds(values: list[str]) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for raw in values:
        key, _, value = raw.partition("=")
        if not key or not value:
            raise ValueError(f"Invalid threshold '{raw}'. Expected metric=value.")
        thresholds[key.strip()] = float(value.strip())
    return thresholds


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", action="append", default=[])
    args = parser.parse_args()

    phase_a = run_phase_a()
    summary = phase_a["summary"]
    thresholds = parse_thresholds(args.threshold)
    failed = []
    for metric, minimum in thresholds.items():
        actual = float(summary.get(metric, 0.0))
        if actual < minimum:
            failed.append((metric, actual, minimum))

    report = ROOT / "phase-a" / "ragas_summary.json"
    print(json.dumps({"summary": summary, "thresholds": thresholds, "failed": failed}, ensure_ascii=False, indent=2))
    print(f"Summary report: {report}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
