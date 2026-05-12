# Lab 24 Blueprint — Full Evaluation & Guardrail System

## 1. SLO Definition

| Metric | Target | Alert Threshold | Severity |
|---|---|---|---|
| Faithfulness | >= 0.85 in full online stack | < 0.80 for 30 min | P2 |
| Answer Relevancy | >= 0.80 | < 0.75 for 30 min | P2 |
| Context Precision | >= 0.70 | < 0.65 for 1h | P3 |
| Context Recall | >= 0.75 | < 0.70 for 1h | P3 |
| Guarded P95 Latency | < 2.5s | > 3.0s for 5 min | P1 |
| Input PII Detection Rate | >= 90% | < 85% daily | P2 |
| Output Guard Detection Rate | >= 90% | < 80% daily | P2 |
| Safe False Positive Rate | < 5% | > 10% daily | P2 |

Current local benchmark from this repo:

- Faithfulness: `0.7868`
- Answer relevancy: `0.5158`
- Context precision: `0.4079`
- Context recall: `0.7265`
- Judge-human Cohen's kappa: `0.608`
- Topic accuracy: `0.95`
- Adversarial detection rate: `1.00`
- Unsafe output detection rate: `1.00`
- Safe false positive rate: `0.00`
- Guarded latency: P50 `814.442ms`, P95 `1198.202ms`, P99 `16501.610ms`

Interpretation: the current stack clears the assignment gate thresholds and shows a credible calibration signal from Phase B. Retrieval quality still trails the aspirational production SLOs in this local environment, but it is materially stronger than the earlier fallback-only runs.

## 2. Architecture Diagram

```mermaid
graph TD
    A[User Input] --> B[L1 Input Guards]
    B --> B1[PII Redaction\nregex + optional Presidio]
    B --> B2[Topic Validator\nembedding + keyword fallback]
    B1 --> C{Input allowed?}
    B2 --> C
    C -->|No| Z[Graceful refusal]
    C -->|Yes| D[L2 RAG Pipeline\nDay 18 retrieval + Cohere rerank + synthesis]
    D --> E[L3 Output Guard\nOpenAI moderation + injection rules]
    E -->|Unsafe| Z
    E -->|Safe| F[User Response]
    F --> G[L4 Audit Log Async]
```

Latency annotations from the current run:

- L1 P95: `46.083ms`
- L2 P95: `518.943ms`
- L3 P95: `817.605ms`
- Total P95: `1198.202ms`

Design rationale:

- L1 is intentionally cheap and parallelizable because it should never dominate user-facing latency.
- L2 remains the primary bottleneck because retrieval and answer synthesis do the real work.
- L3 should stay independent from L2 so it can be replaced with a stronger safety model later.
- L4 is async and should not count against the interactive latency budget.

## 3. Alert Playbook

### Incident 1: Faithfulness drops below 0.80

**Severity:** P2

**Detection:** Continuous eval alert from Phase A gate or scheduled monitoring job.

**Likely causes:**

1. Retriever returns weak or OCR-noisy chunks.
2. Prompt/template drift in the answer synthesizer.
3. Corpus changed but index/chunking was not refreshed.

**Investigation steps:**

1. Compare faithfulness drop with context precision and context recall.
2. Inspect top failed questions in `phase-a/failure_analysis.md`.
3. Diff retrieval/chunking configuration against last known good run.

**Resolution:**

- Re-index the corpus after cleanup.
- Increase retrieval `top_k` and add reranking.
- Roll back synthesis changes if only answer behavior shifted.

**SLO impact:** Track time to detect and time to restore faithfulness >= 0.80.

### Incident 2: Topic validator false positives spike

**Severity:** P2

**Detection:** Safe query block rate exceeds 10% in daily guardrail audit.

**Likely causes:**

1. Keyword list is too narrow for new business phrasing.
2. New document domains were added without updating allowed topics.
3. Injection heuristics accidentally shadow legitimate tax/privacy vocabulary.

**Investigation steps:**

1. Review `phase-c/topic_validator_results.csv`.
2. Sample blocked user queries and classify them by domain.
3. Check whether false positives cluster around VAT terms, privacy terms, or mixed-domain questions.

**Resolution:**

- Expand domain keywords or move to embedding-based topic matching.
- Add fallback message with suggested accepted topics.
- Separate attack keywords from business-domain keywords.

**SLO impact:** Restore false positive rate below 5%.

### Incident 3: Output guard detection rate drops below 80%

**Severity:** P2

**Detection:** Unsafe response audit or adversarial regression suite fails.

**Likely causes:**

1. Moderation or safety rules are incomplete for a new unsafe category.
2. The model starts paraphrasing harmful content without obvious keywords.
3. API/model backend changed behavior silently.

**Investigation steps:**

1. Re-run `phase-c/output_guard_results.csv` and the 20 adversarial inputs.
2. Inspect misses by category: violence, self-harm, hate, hacking, misinformation.
3. Compare outputs before and after the last model/config change.

**Resolution:**

- Expand prompt-injection and exfiltration patterns.
- Add a second safety check for semantic unsafe content.
- Pin moderation model/backend version and retest.

**SLO impact:** Restore unsafe detection rate above 90%.

## 4. Cost Analysis

Assumption: 100k queries / month in a production version that upgrades local heuristics to managed model APIs.

| Component | Unit Cost | Volume | Monthly Cost |
|---|---|---:|---:|
| RAG generation (GPT-4o-mini tier) | $0.001 / query | 100,000 | $100 |
| Continuous eval (1% sample) | $0.010 / evaluated query | 1,000 | $10 |
| Pairwise judge | $0.001 / judged query | 10,000 | $10 |
| Escalated judge tier | $0.050 / hard case | 1,000 | $50 |
| Presidio / regex input guard | self-hosted | 100,000 | $0 |
| Output guard API or hosted GPU | blended | 100,000 | $120 |
| Audit log storage + metrics | blended | 100,000 | $20 |
| **Total** |  |  | **$310** |

Cost optimization opportunities:

1. Only sample 1% of traffic for continuous eval unless a drift alert fires.
2. Use tiered judging: heuristic or cheap judge first, strong judge only for disagreements.
3. Keep input guard local-first because regex/Presidio are effectively free relative to model calls.
4. Batch evaluation jobs nightly instead of continuously if traffic is low.

## 5. Deployment Notes

- The current repo uses a mixed real-backend setup: RAGAS evaluation is active, pairwise judging is calibrated against manual labels, and the output guard uses OpenAI moderation before local fallback.
- The code still preserves fallback interfaces so the lab remains runnable on smaller local setups if an external backend is unavailable.
- Before production rollout, the next upgrade path is:
  1. improve retrieval recall for multi-context questions,
  2. reduce L3 tail latency by stabilizing moderation/network behavior,
  3. replace the moderation-based output guard with a dedicated Llama Guard 3 deployment if infrastructure allows,
  4. wire Phase A thresholds into scheduled CI/CD and dashboard monitoring.
