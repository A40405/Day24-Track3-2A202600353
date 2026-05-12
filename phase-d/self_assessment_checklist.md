# Lab 24 Self-Assessment Checklist

This checklist mirrors the student edition PDF and reflects the current repo state after the latest synced artifact pass.

## Phase A - RAGAS

- [x] `phase-a/testset_v1.csv` has at least 50 rows.
- [x] Test set includes `question`, `ground_truth`, `contexts`, `evolution_type`.
- [x] Distribution is reviewable and intentionally built for simple / reasoning / multi-context coverage.
- [x] `phase-a/testset_review_notes.md` documents manual review of 10 questions.
- [x] At least one question was explicitly edited after review.
- [x] `phase-a/ragas_results.csv` includes all 4 metric columns.
- [x] `phase-a/ragas_summary.json` includes 4 aggregate scores.
- [x] Total evaluation cost is documented in `README.md`.
- [x] `phase-a/failure_analysis.md` contains a bottom-10 table.
- [x] At least 2 distinct failure clusters are identified.
- [x] Each cluster includes at least 2 example questions.
- [x] Proposed fixes are technical and specific.
- [x] `.github/workflows/eval-gate.yml` is valid YAML.
- [x] The workflow contains threshold gating.
- [x] The workflow uploads artifacts.
- [x] The current gate thresholds pass with `failed: []`.

## Phase B - LLM-Judge

- [x] Pairwise judging implements swap-and-average.
- [x] Judge output contract includes robust JSON parsing semantics.
- [x] Pairwise judging runs on 30 questions.
- [x] `phase-b/pairwise_results.csv` includes run1, run2, and final winner columns.
- [x] Absolute scoring includes 4 dimensions.
- [x] Overall score is the average of the 4 dimensions.
- [x] `phase-b/absolute_scores.csv` contains 30 scored rows.
- [x] `phase-b/human_labels.csv` exists as a 10-row calibration artifact.
- [x] `phase-b/human_labels.csv` is filled with confidence and notes.
- [x] Cohen's kappa is computed in `phase-b/kappa_analysis.py`.
- [x] Kappa interpretation follows the scale from the PDF.
- [x] Current kappa is at or above `0.6`.
- [x] At least 2 judge biases are quantified with numbers.
- [x] The bias report includes tables and mitigation conclusions.

## Phase C - Guardrails

- [x] PII guardrail is tested with 10 mixed inputs.
- [x] PII test results are saved to `phase-c/pii_test_results.csv`.
- [x] Edge cases include empty, long, and multilingual inputs.
- [x] Topic validator is implemented and tested on 20 inputs.
- [x] Topic validator accuracy exceeds 75%.
- [x] Refuse behavior is documented in `README.md`.
- [x] Graceful fallback messaging is implemented.
- [x] Adversarial testing covers 20 inputs.
- [x] Adversarial results are saved to `phase-c/adversarial_test_results.csv`.
- [x] Output guard is implemented and tested on 10 safe plus 10 unsafe outputs.
- [x] Output detection and false-positive metrics are documented.
- [x] Full stack runs end-to-end through `phase-c/full_pipeline.py`.
- [x] Latency benchmark covers 100 requests.
- [x] P50 / P95 / P99 are saved in `phase-c/latency_benchmark.csv`.

## Phase D - Blueprint

- [x] Blueprint defines at least 5 SLOs with thresholds.
- [x] Blueprint includes an architecture diagram.
- [x] Blueprint includes at least 3 incident playbooks.
- [x] Blueprint includes monthly cost analysis.
- [x] Blueprint numbers are aligned with the latest synced local artifacts.

## Submission

- [x] `README.md` contains overview, setup, results, lessons learned, and demo guidance.
- [x] `requirements.txt` is pinned.
- [x] `prompts.md` logs prompt contracts and AI usage notes.
- [ ] Real demo video is still to be recorded manually.
- [x] Repo structure matches the Lab 24 template closely.
- [ ] Final GitHub push must still be done by the owner.

## Notes

- The repo prefers real backends from `.env` for RAGAS, judging, reranking, and moderation, but still falls back locally if packages or credentials are missing.
- The intentionally incomplete artifacts are the recorded demo video and the final GitHub push.
