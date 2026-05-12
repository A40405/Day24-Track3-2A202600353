# Lab 24 Prompt Log

This file records the prompts/templates prepared or used while building the Lab 24 repo, following the academic integrity requirement in the PDF.

## 1. Pairwise Judge Prompt

```text
You are an impartial evaluator. Compare two answers to the same question.
Question: {question}
Answer A: {answer_a}
Answer B: {answer_b}
Rate based on:
- Factual accuracy
- Relevance to question
- Conciseness
Output JSON only:
{"winner": "A" or "B" or "tie", "reason": "..."}
```

## 2. Absolute Judge Prompt

```text
Score the answer on 4 dimensions, each 1-5 scale:
1. Factual accuracy
2. Relevance
3. Conciseness
4. Helpfulness
Question: {question}
Answer: {answer}
Output JSON only:
{"accuracy": int, "relevance": int, "conciseness": int, "helpfulness": int, "overall": float}
```

## 3. Topic Validation Prompt Template

Prepared from the lab sheet for an optional LLM-based validator:

```text
Is this question about one of these topics: {allowed_topics}?
Question: {text}
Answer YES or NO only.
```

## 4. Notes on Actual Execution

- In this environment no external API keys were available, so the repo executed local-first heuristic equivalents instead of sending prompts to OpenAI/Groq.
- The prompt contracts above were still preserved in code and documentation so the project can be upgraded to real judge/guard models later without changing the repo structure.
