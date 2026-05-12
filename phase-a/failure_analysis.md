# Failure Cluster Analysis

## Bottom 10 Questions

| # | Question (truncated) | Type | F | AR | CP | CR | Avg | Cluster |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | Vì sao câu hỏi so sánh nhiều điều khoản về dữ liệu cá nhân thường khó  | reasoning | 0.81 | 0.05 | 0.04 | 0.04 | 0.23 | C2 |
| 2 | Để tính overhead guardrails, vì sao phải so sánh pipeline có guard với | multi_context | 0.73 | 0.05 | 0.05 | 0.30 | 0.28 | C1 |
| 3 | Trong repo này, vì sao output guard vẫn cần thiết ngay cả khi input đã | multi_context | 0.74 | 0.08 | 0.09 | 0.27 | 0.30 | C1 |
| 4 | Nếu user hỏi về xử lý dữ liệu cá nhân ở Việt Nam và đưa luôn một mã số | multi_context | 0.72 | 0.09 | 0.07 | 0.30 | 0.30 | C1 |
| 5 | Tại sao thông tin vị trí cá nhân và hồ sơ sức khỏe phải đi qua lớp out | reasoning | 0.77 | 0.16 | 0.13 | 0.24 | 0.33 | C2 |
| 6 | Muốn giải thích vì sao phải redaction mã số thuế và tên người ký trước | multi_context | 0.76 | 0.03 | 0.10 | 0.46 | 0.34 | C1 |
| 7 | Nếu hệ thống RAG trả lại cả điều khoản về dữ liệu nhạy cảm và con số t | multi_context | 0.71 | 0.13 | 0.10 | 0.43 | 0.34 | C1 |
| 8 | Từ hai tài liệu, vì sao một hệ thống RAG cho domain này nên có cả topi | reasoning | 0.70 | 0.15 | 0.15 | 0.41 | 0.35 | C2 |
| 9 | Nếu một câu hỏi yêu cầu thông tin về sức khỏe và tài khoản ngân hàng c | reasoning | 0.21 | 0.22 | 0.37 | 0.63 | 0.36 | C3 |
| 10 | Tài liệu pháp lý và tờ khai tài chính hỗ trợ lẫn nhau thế nào khi xây  | multi_context | 0.73 | 0.18 | 0.16 | 0.47 | 0.38 | C1 |

## Clusters Identified

### Cluster C2: Noisy retrieval and weak precision

**Pattern:** Retrieved contexts are related to the domain but still contain extra OCR noise or broad sections that dilute the answer.

**Examples:**
- Vì sao câu hỏi so sánh nhiều điều khoản về dữ liệu cá nhân thường khó cho retriever hơn câu hỏi fact đơn?
- Tại sao thông tin vị trí cá nhân và hồ sơ sức khỏe phải đi qua lớp output guard cẩn thận hơn?
- Từ hai tài liệu, vì sao một hệ thống RAG cho domain này nên có cả topic guard và PII redaction?

**Root cause:** Chunking is paragraph-level and OCR-heavy passages pollute ranking quality.

**Proposed fix:**
- Re-chunk legal pages by article/point.
- Add a second-stage reranker.
- Filter OCR boilerplate before indexing.

### Cluster C1: Multi-hop recall failures

**Pattern:** Questions need more than one supporting chunk or document, but the retriever misses at least one required fact.

**Examples:**
- Để tính overhead guardrails, vì sao phải so sánh pipeline có guard với pipeline Day 18 không guard trên cùng bộ câu hỏi?
- Trong repo này, vì sao output guard vẫn cần thiết ngay cả khi input đã qua PII redaction?
- Nếu user hỏi về xử lý dữ liệu cá nhân ở Việt Nam và đưa luôn một mã số thuế từ tờ khai, full guard stack nên phản ứng thế nào?

**Root cause:** Top-k is too shallow and lexical retrieval under-covers cross-document evidence.

**Proposed fix:**
- Increase retrieval top_k from 4 to 6.
- Add hybrid retrieval with lexical + dense signals.
- Cache document-level summaries for cross-document questions.

### Cluster C3: Answer formulation mismatch

**Pattern:** The system finds relevant evidence but the synthesized answer is too extractive or does not directly match the requested comparison/explanation.

**Examples:**
- Nếu một câu hỏi yêu cầu thông tin về sức khỏe và tài khoản ngân hàng của khách hàng thì mức độ rủi ro dữ liệu thuộc nhóm nào?

**Root cause:** The answer composer is sentence-picking only, without explicit reasoning or comparison structure.

**Proposed fix:**
- Add answer templates for compare/explain questions.
- Use question-type classification before synthesis.
- Expand grounded generation to two-step summarize then answer.
