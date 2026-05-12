# Human Calibration Instructions

Fill `phase-b/human_labels.csv` for the first 10 pairwise rows.

Allowed values:
- `human_winner`: `A`, `B`, or `tie`
- `confidence`: `low`, `medium`, or `high`
- `notes`: short explanation of the choice

The `llm_suggested_winner` column is only a reviewer aid. Replace it with a real human judgment.
After filling the file, rerun `python phase-b/kappa_analysis.py` or `python scripts/run_lab24.py`.