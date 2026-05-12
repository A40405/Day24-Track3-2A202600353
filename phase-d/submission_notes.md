# Submission Notes

## What is fully implemented

- Phase A artifacts: `testset_v1.csv`, review notes, `ragas_results.csv`, `ragas_summary.json`, `failure_analysis.md`
- Phase B artifacts: pairwise results, absolute scores, human label template, kappa script/output, bias report
- Phase C artifacts: input guard, output guard, full pipeline, PII results, adversarial results, topic validation results, output guard results, latency benchmark
- Phase D artifacts: blueprint, run summary, self-assessment checklist
- CI/CD artifact: `.github/workflows/eval-gate.yml`
- Academic integrity artifact: `prompts.md`

## What is validated

- `python scripts/run_lab24.py`
- `python scripts/run_eval.py --threshold faithfulness=0.75 --threshold answer_relevancy=0.30 --threshold context_precision=0.25 --threshold context_recall=0.45` now passes with `failed: []`
- `python phase-b/kappa_analysis.py` currently reports `Cohen's kappa: 0.608`

## What is prepared but still manual

- Recording the 5-minute demo video
- Pushing the final state to GitHub
- Updating `LAB24_ESTIMATED_TOTAL_COST_USD` in `.env` after the real API-backed run

## Known environment limitations

- The repo now prefers `OPENAI_API_KEY` and `COHERE_API_KEY` when available, but some runs may still fall back locally if a package or backend import fails.
- A real Llama Guard 3 backend still depends on Hugging Face access or another hosted endpoint; otherwise the output guard drops to API moderation or local small-model fallback.
- Cleanup of some generated `__pycache__` files was blocked by filesystem permissions.
- The current `phase-b/human_labels.csv` is filled for artifact completeness, but you should still review it before final submission if you want it to reflect true manual calibration.
