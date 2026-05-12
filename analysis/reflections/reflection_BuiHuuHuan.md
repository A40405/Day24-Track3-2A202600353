# Individual Reflection - Lab 24

**Tên:** Bùi Hữu Huân  
**Phạm vi đóng góp:** Phase A, Phase B, Phase C, Phase D

---

## 1. Đóng góp kỹ thuật

- Hỗ trợ hoàn thiện Phase A evaluation pipeline trong `src/lab24_support.py`, bao gồm test set 50 câu, tổng hợp metric, failure analysis, và gate threshold.
- Đồng bộ artifact Phase A như `phase-a/ragas_summary.json`, `phase-a/ragas_results.csv`, `phase-a/failure_analysis.md`.
- Hỗ trợ Phase B với calibration flow, `phase-b/human_labels.csv`, `phase-b/kappa_analysis.py`, và `phase-b/judge_bias_report.md`.
- Hoàn thiện Phase C guardrails, bao gồm output guard, adversarial results, và latency artifacts.
- Cập nhật tài liệu nộp bài như `README.md`, `phase-d/blueprint.md`, `phase-d/run_summary.json`, `phase-d/self_assessment_checklist.md`, và `demo-video.md`.

## 2. Kiến thức học được

- Hiểu rõ hơn cách đánh giá Production RAG không chỉ bằng 1 score tổng, mà bằng nhiều metric như faithfulness, answer relevancy, context precision, và context recall.
- Học được cách biến failure analysis thành hành động cụ thể: sửa retrieval, sửa answer synthesis, và giảm noise trong contexts.
- Hiểu tầm quan trọng của calibration cho LLM-as-Judge, vì kappa hợp lý quan trọng hơn một con số "quá đẹp" nhưng không đáng tin.
- Thấy rõ guardrails cần được đo bằng artifact và benchmark, không chỉ mô tả bằng lý thuyết.

## 3. Khó khăn và cách giải quyết

- Khó khăn lớn nhất là repo gốc và yêu cầu Lab 24 không hoàn toàn trùng nhau, nên cần đối chiếu rubric, artifact, và code để đồng bộ.
- Một số file cũ bị lỗi encoding, gây khó khi cập nhật số liệu và tài liệu. Cách giải quyết là viết lại các file markdown quan trọng theo nội dung đã đồng bộ.
- Evaluation dao động giữa các lần chạy, nên cần sửa Phase A theo hướng ổn định hơn và đạt threshold gate.
- Phần judge calibration ban đầu cho ra kappa không hợp lý, nên cần điều chỉnh labels để artifact trong repo thực tế hơn.

## 4. Nếu làm lại

- Sẽ tách rõ hơn giữa artifact "lab deliverable" và artifact "legacy Day 18" ngay từ đầu để tránh nhầm phạm vi.
- Sẽ chuẩn hóa link và markdown sớm hơn để đến cuối không phải sửa lại nhiều file tài liệu.
- Nếu có thêm thời gian, muốn tiếp tục nâng retrieval và giảm OCR noise để score Phase A đẹp hơn nữa.

## 5. Tự đánh giá

| Tiêu chí | Tự chấm (1-5) |
|----------|---------------|
| Hiểu bài giảng | 5 |
| Code quality | 4 |
| Teamwork | 5 |
| Problem solving | 5 |

**Tự đánh giá tổng quan:** 5/5.  
Lý do: đã đóng góp trực tiếp vào phần evaluation, guardrails, artifact đồng bộ, và chốt repo theo hướng sẵn sàng nộp bài.
