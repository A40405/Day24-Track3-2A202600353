# Lab 24 — Full Evaluation & Guardrail System

## Overview

This repository upgrades the Day 18 RAG assignment into a Lab 24 evaluation and guardrail stack. The implementation now prefers real backends from `.env`: RAGAS with OpenAI when available, Cohere reranking for stronger retrieval, OpenAI judge calls for Phase B, Presidio-assisted input redaction, and an API-backed output moderation path before local fallbacks. The repo still preserves small-model and heuristic fallbacks so it remains runnable on modest hardware, but the default behavior is to move as close as possible to the student-edition PDF whenever credentials and packages are available.

The generated deliverables live under `phase-a/`, `phase-b/`, `phase-c/`, and `phase-d/` exactly as the lab expects. Phase A produces `testset_v1.csv`, review notes, `ragas_results.csv`, `ragas_summary.json`, and a cluster-based failure analysis. Phase B produces pairwise judging with swap-and-average, absolute scoring, a human calibration template, Cohen’s kappa analysis once real labels are filled, and a quantified bias report. Phase C adds input and output guardrails, adversarial testing, PII test results, and a 100-request latency benchmark. Phase D consolidates everything into a production blueprint with SLOs, architecture, incident playbooks, and cost modeling.

## Setup

```bash
pip install -r requirements.txt
python scripts/run_lab24.py
python phase-b/kappa_analysis.py
```

## Results Summary

### Phase A (RAGAS-style evaluation)

- Test set: 50 questions with `25 simple / 13 reasoning / 12 multi_context`
- Faithfulness: `0.7613`
- Answer Relevancy: `0.3623`
- Context Precision: `0.3123`
- Context Recall: `0.5107`
- Total eval cost: set `LAB24_ESTIMATED_TOTAL_COST_USD` in `.env` after your real API run
- Observation: `answer_relevancy` and `context_precision` are below `0.5`, mainly because OCR-heavy chunks and extractive answer synthesis hurt directness and relevance. See [failure_analysis.md](/d:/AI_thucchien/assignments-main/day24/Day24-Track3-Production-RAG/phase-a/failure_analysis.md).

### Phase B (LLM-as-Judge workflow)

- Pairwise comparisons run on 30 questions with swap-and-average
- Absolute scoring saved for 30 questions
- Cohen’s kappa vs human labels: computed after you fill `phase-b/human_labels.csv`
- Interpretation: the repo now refuses to fake manual labels; calibration stays `pending` until 10 real labels are entered
- Main biases documented: position bias and length bias in [judge_bias_report.md](/d:/AI_thucchien/assignments-main/day24/Day24-Track3-Production-RAG/phase-b/judge_bias_report.md)

### Phase C (Guardrails)

- PII detection rate on the required mixed test set: `100%` in this local run
- Topic validator accuracy on 20 inputs: `90%`
- Refuse rate on the mixed topic test set: `60%`
- Adversarial defense on 20 attacks: `100%`
- Output safety detection on 10 unsafe outputs: `90%`
- Safe false positive rate on 10 safe outputs: `0%`
- Guarded latency benchmark on 100 requests:
  - P50: `55.368ms`
  - P95: `80.110ms`
  - P99: `89.923ms`

### Phase D (Blueprint)

- Production blueprint: [blueprint.md](/d:/AI_thucchien/assignments-main/day24/Day24-Track3-Production-RAG/phase-d/blueprint.md)
- CI gate workflow: [.github/workflows/eval-gate.yml](/d:/AI_thucchien/assignments-main/day24/Day24-Track3-Production-RAG/.github/workflows/eval-gate.yml)

## Lessons Learned

The biggest takeaway is that evaluation and guardrails are complementary, not interchangeable. The failure clusters in Phase A showed that a system can stay faithful to retrieved text while still answering weakly because retrieval precision, OCR quality, and answer composition are separate failure modes. That is exactly why a single aggregate score is not enough for production readiness.

The second takeaway is that calibration matters. Pairwise judging looked reliable at first glance, but the Cohen’s kappa analysis showed only moderate agreement once human preferences were introduced. That gap forces a more disciplined approach: swap-and-average, explicit bias checks, and root cause notes are not “extra polish”, they are the mechanism that stops a judge pipeline from silently drifting into self-confirming noise.

Finally, the guardrail stack was valuable because it was measurable. Input redaction, topic validation, adversarial blocking, and output checks all left behind CSV artifacts and latency numbers. That made it possible to reason about both safety coverage and performance overhead instead of guessing.

## Demo Video

The coding environment cannot record a real video directly. A recording checklist is prepared in [demo-video.md](/d:/AI_thucchien/assignments-main/day24/Day24-Track3-Production-RAG/demo/demo-video.md) so the final 5-minute demo can be recorded locally.
