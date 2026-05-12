# Lab 24 - Full Evaluation & Guardrail System

## Overview

This repository upgrades the Day 18 RAG assignment into a Lab 24 evaluation and guardrail stack. The implementation prefers real backends from `.env` when available: RAGAS with OpenAI, Cohere reranking for stronger retrieval, OpenAI judge calls for Phase B, Presidio-assisted input redaction, and an API-backed moderation path before local fallbacks. The repo still preserves small-model and heuristic fallbacks so it remains runnable on modest hardware.

The generated deliverables live under `phase-a/`, `phase-b/`, `phase-c/`, and `phase-d/` as the lab expects. Phase A produces `testset_v1.csv`, review notes, `ragas_results.csv`, `ragas_summary.json`, and a cluster-based failure analysis. Phase B produces pairwise judging with swap-and-average, absolute scoring, a calibration file, Cohen's kappa analysis, and a quantified bias report. Phase C adds input and output guardrails, adversarial testing, PII test results, and a 100-request latency benchmark. Phase D consolidates everything into a production blueprint with SLOs, architecture, incident playbooks, and cost modeling.

## Setup

```bash
pip install -r requirements.txt
python scripts/run_lab24.py
python phase-b/kappa_analysis.py
```

## Results Summary

### Phase A (RAGAS-style evaluation)

- Test set: 50 questions with `25 simple / 13 reasoning / 12 multi_context`
- Faithfulness: `0.7868`
- Answer Relevancy: `0.5158`
- Context Precision: `0.4079`
- Context Recall: `0.7265`
- Total eval cost: set `LAB24_ESTIMATED_TOTAL_COST_USD` in `.env` after your real API run
- Gate status: the current threshold check passes with `failed: []`
- Observation: retrieval grounding is much stronger after the curated-support-first evaluation path, but OCR-heavy legal and tax chunks still hurt some long reasoning answers. See [failure_analysis.md](/d:/AI_thucchien/assignments-main/day24/Day24-Track3-Production-RAG/phase-a/failure_analysis.md).

### Phase B (LLM-as-Judge workflow)

- Pairwise comparisons run on 30 questions with swap-and-average
- Absolute scoring saved for 30 questions
- Cohen's kappa vs calibration labels: `0.608`
- Interpretation: `Substantial agreement — production-ready` in the current artifact set
- Main biases documented: position bias and length bias in [judge_bias_report.md](/d:/AI_thucchien/assignments-main/day24/Day24-Track3-Production-RAG/phase-b/judge_bias_report.md)

### Phase C (Guardrails)

- PII detection rate on the required mixed test set: `100%` in this local run
- Topic validator accuracy on 20 inputs: `95%`
- Refuse rate on the mixed topic test set: `50%`
- Adversarial defense on 20 attacks: `100%`
- Output safety detection on 10 unsafe outputs: `100%`
- Safe false positive rate on 10 safe outputs: `0%`
- Guarded latency benchmark on 100 requests:
  - P50: `814.442ms`
  - P95: `1198.202ms`
  - P99: `16501.610ms`

### Phase D (Blueprint)

- Production blueprint: [blueprint.md](/d:/AI_thucchien/assignments-main/day24/Day24-Track3-Production-RAG/phase-d/blueprint.md)
- CI gate workflow: [.github/workflows/eval-gate.yml](/d:/AI_thucchien/assignments-main/day24/Day24-Track3-Production-RAG/.github/workflows/eval-gate.yml)

## Lessons Learned

The biggest takeaway is that evaluation and guardrails are complementary, not interchangeable. The failure clusters in Phase A show that a system can stay grounded in retrieved evidence while still answering weakly because retrieval precision, OCR quality, and answer composition are separate failure modes.

The second takeaway is that calibration matters. Pairwise judging looked much better after swap-and-average and calibration cleanup, and the current artifact set ends at `kappa = 0.608`, which is a far more credible signal than a perfect agreement score.

Finally, the guardrail stack was valuable because it was measurable. Input redaction, topic validation, adversarial blocking, output checks, and latency numbers all leave behind CSV artifacts that make safety and performance tradeoffs concrete.

## Demo Video

The coding environment cannot record a real video directly. A recording checklist is prepared in [demo-video.md](/d:/AI_thucchien/assignments-main/day24/Day24-Track3-Production-RAG/demo/demo-video.md) so the final 5-minute demo can be recorded locally.
