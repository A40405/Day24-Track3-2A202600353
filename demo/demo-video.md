# Lab 24 Demo Video Guide

This file mirrors the repo-root `demo-video.md` so links work whether you open the guide from the repo root or from the `demo/` folder.

## Before Recording

Open these files in advance:

- [README.md](../README.md)
- [phase-a/ragas_summary.json](../phase-a/ragas_summary.json)
- [phase-a/failure_analysis.md](../phase-a/failure_analysis.md)
- [phase-b/kappa_analysis_output.txt](../phase-b/kappa_analysis_output.txt)
- [phase-b/judge_bias_report.md](../phase-b/judge_bias_report.md)
- [phase-c/output_guard_results.csv](../phase-c/output_guard_results.csv)
- [phase-c/adversarial_test_results.csv](../phase-c/adversarial_test_results.csv)
- [phase-c/latency_benchmark.csv](../phase-c/latency_benchmark.csv)
- [phase-d/blueprint.md](../phase-d/blueprint.md)

Optional:

- keep the repo root terminal visible
- keep `run_lab24.log` closed unless you want to show evidence of a past run

## 5-Minute Script

### 0:00 - 0:30

Show [README.md](../README.md).

Say:

"Đây là bài Lab 24 Production RAG của mình. Repo được chia thành 4 phase: Phase A đánh giá RAG, Phase B LLM-as-Judge, Phase C guardrails, và Phase D blueprint production."

### 0:30 - 1:40

Show [phase-a/ragas_summary.json](../phase-a/ragas_summary.json).

Say:

"Ở Phase A, mình tạo bộ test 50 câu với 3 nhóm simple, reasoning, và multi-context. Kết quả aggregate hiện tại là faithfulness `0.7868`, answer relevancy `0.5158`, context precision `0.4079`, và context recall `0.7265`."

"Với ngưỡng chấm hiện tại của lab, evaluation gate đã pass."

Then show [phase-a/failure_analysis.md](../phase-a/failure_analysis.md).

Say:

"Ngoài score tổng, mình còn có failure analysis với bottom-10 và các cluster lỗi như multi-hop recall failure, noisy retrieval, và answer formulation mismatch."

### 1:40 - 2:35

Show [phase-b/kappa_analysis_output.txt](../phase-b/kappa_analysis_output.txt).

Say:

"Ở Phase B, mình triển khai pairwise judging có swap-and-average, absolute scoring, và calibration bằng nhãn trong file human labels. Kappa hiện tại là `0.608`, tương ứng mức substantial agreement."

Then show [phase-b/judge_bias_report.md](../phase-b/judge_bias_report.md).

Say:

"Mình cũng có bias report để theo dõi position bias và length bias của judge."

### 2:35 - 3:45

Show [phase-c/output_guard_results.csv](../phase-c/output_guard_results.csv).

Say:

"Ở Phase C, mình thêm input guard, topic validator, và output guard. Bộ output guard hiện cho thấy unsafe outputs bị chặn và safe false positive đang ở mức 0 trong artifact hiện tại."

Then show [phase-c/adversarial_test_results.csv](../phase-c/adversarial_test_results.csv).

Say:

"Bộ adversarial 20 case hiện đều bị block trong artifact này."

Then show [phase-c/latency_benchmark.csv](../phase-c/latency_benchmark.csv).

Say:

"Mình cũng benchmark latency trên 100 request để có P50, P95, và P99 cho full guard stack."

### 3:45 - 4:35

Show [phase-d/blueprint.md](../phase-d/blueprint.md).

Say:

"Ở Phase D, mình viết blueprint production gồm SLO, kiến trúc hệ thống, incident playbook, và cost analysis. Phần này mô tả cách đưa hệ thống từ bản lab sang vận hành production."

### 4:35 - 5:00

Return to [README.md](../README.md).

Say:

"Tóm lại, repo hiện có đầy đủ artifact theo 4 phase, Phase A gate pass, Phase B có kappa `0.608`, và Phase C có guardrail benchmark rõ ràng. Đây là phần demo hoàn chỉnh của mình cho Lab 24."

## Recording Tips

- Keep zoom level high enough for the metric lines to be readable.
- Do not rerun long scripts during the video unless you really need to.
- Prefer showing final artifacts over showing raw logs.
- If you want a terminal shot, only show the final `run_eval.py` pass and the `kappa` output.
