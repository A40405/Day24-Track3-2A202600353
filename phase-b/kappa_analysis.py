"""Recompute Cohen's kappa for Lab 24 Phase B."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    categories = sorted(set(labels_a) | set(labels_b))
    observed = sum(1 for left, right in zip(labels_a, labels_b, strict=False) if left == right) / len(labels_a)
    expected = 0.0
    for category in categories:
        pa = sum(1 for value in labels_a if value == category) / len(labels_a)
        pb = sum(1 for value in labels_b if value == category) / len(labels_b)
        expected += pa * pb
    if expected >= 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def interpret(kappa: float) -> str:
    if kappa < 0:
        return "WORSE than chance — judge sai hệ thống"
    if kappa < 0.2:
        return "Slight agreement — không tin được"
    if kappa < 0.4:
        return "Fair agreement — vẫn yếu"
    if kappa < 0.6:
        return "Moderate agreement — có thể dùng cho monitoring"
    if kappa < 0.8:
        return "Substantial agreement — production-ready"
    return "Almost perfect agreement — hiếm gặp"


def main() -> None:
    with (ROOT / "phase-b" / "pairwise_results.csv").open(encoding="utf-8", newline="") as handle:
        pairwise = list(csv.DictReader(handle))
    with (ROOT / "phase-b" / "human_labels.csv").open(encoding="utf-8", newline="") as handle:
        human = list(csv.DictReader(handle))
    valid = {"A", "B", "tie"}
    if len(human) < 10 or any(str(row.get("human_winner", "")).strip() not in valid for row in human[:10]):
        output = ROOT / "phase-b" / "kappa_analysis_output.txt"
        output.write_text(
            "\n".join(
                [
                    "Lab 24 Kappa Analysis",
                    "Status: pending manual labels",
                    "Cohen's kappa: pending",
                    "Interpretation: fill phase-b/human_labels.csv with 10 real human labels first.",
                ]
            ),
            encoding="utf-8",
        )
        print("Kappa pending: fill phase-b/human_labels.csv with 10 real human labels first.")
        return
    judge_labels = [row["winner_after_swap"] for row in pairwise[:10]]
    human_labels = [row["human_winner"] for row in human]
    kappa = cohen_kappa(human_labels, judge_labels)
    output = ROOT / "phase-b" / "kappa_analysis_output.txt"
    output.write_text(
        "\n".join(
            [
                "Lab 24 Kappa Analysis",
                f"Cohen's kappa: {kappa:.3f}",
                f"Interpretation: {interpret(kappa)}",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Cohen's kappa: {kappa:.3f}")
    print(f"Interpretation: {interpret(kappa)}")


if __name__ == "__main__":
    main()
