# Failure Cluster Analysis

## Bottom 10 Questions

| # | Question (truncated) | Type | F | AR | CP | CR | Avg | Cluster |
|---|---|---|---|---|---|---|---|---|
| 1 | What techniques developed by Microsoft Research help reduce ... | ? | 0.00 | 0.00 | 0.33 | 0.00 | 0.08 | C1 |
| 2 | Can you tell me about the development and significance of GP... | ? | 0.00 | 0.00 | 0.50 | 0.00 | 0.12 | C1 |
| 3 | What advancements in retrieval-augmented generation (RAG) we... | ? | 0.00 | 0.00 | 0.50 | 0.00 | 0.12 | C1 |
| 4 | What is InstructGPT?... | ? | 0.00 | 0.00 | 1.00 | 0.00 | 0.25 | C1 |
| 5 | Who is Vincent van Goh?... | ? | 1.00 | 0.00 | 0.00 | 0.00 | 0.25 | C2 |
| 6 | What role does fine-tuning play in the training of large lan... | ? | 0.00 | 0.00 | 1.00 | 0.20 | 0.30 | C1 |
| 7 | How do customer support chatbots utilize retrieval-augmented... | ? | 0.00 | 0.00 | 0.81 | 0.50 | 0.33 | C1 |
| 8 | What role does fine-tuning play in the training of large lan... | ? | 0.00 | 0.00 | 1.00 | 0.33 | 0.33 | C1 |
| 9 | What are the emergent properties of large language models th... | ? | 0.00 | 0.00 | 0.75 | 0.75 | 0.37 | C1 |
| 10 | How does prompt engineering enhance retrieval-augmented gene... | ? | 0.00 | 0.00 | 1.00 | 0.50 | 0.37 | C1 |

---

## Clusters Identified

### Cluster C1: Low Faithfulness — Hallucination / Unsupported Answers

**Count:** 9 questions

**Pattern:** The RAG pipeline generates answers that contain claims not directly supported by the retrieved context chunks. The LLM adds plausible-sounding but ungrounded information.

**Examples:**
- "What techniques developed by Microsoft Research help reduce hallucinations in large language models ..."
- "Can you tell me about the development and significance of GPT in the evolution of language models?..."
- "What advancements in retrieval-augmented generation (RAG) were noted in 2023, and how do they relate..."

**Root cause:** The `gpt-4o-mini` model tends to fill gaps in retrieved context with parametric knowledge when chunks are too short or incomplete. The chunk size of 800 tokens may produce isolated snippets that lack surrounding context needed for precise factual answers.

**Proposed fix:**
- Increase `CHUNK_SIZE` from 800 to 1200 tokens to reduce mid-sentence breaks
- Add a **system prompt constraint**: "If the context is insufficient, reply with 'I don't have enough information'"
- Switch to `gpt-4o` for generation to improve instruction-following on factual constraints

### Cluster C2: Low Context Recall / Precision — Retrieval Failure

**Count:** 1 questions

**Pattern:** The retriever fails to surface all relevant chunks, especially for multi-hop questions that require combining facts from two or more documents. Context Recall drops significantly for `multi_hop_*` synthesizer types.

**Examples:**
- "Who is Vincent van Goh?..."

**Root cause:** Current retrieval uses cosine similarity on `text-embedding-3-small` with `top_k=4`. Multi-hop questions span multiple documents; 4 chunks are often insufficient to cover all required facts.

**Proposed fix:**
- Increase `TOP_K` from 4 to 6-8 for multi-hop question types
- Implement **hybrid retrieval**: combine BM25 keyword search with vector similarity using Reciprocal Rank Fusion (RRF)
- Add a **re-ranker** (e.g., Cohere Rerank API) to re-score retrieved chunks before passing to LLM

### Cluster C3: Low Answer Relevancy — Off-topic or Verbose Responses

**Count:** 0 questions

**Pattern:** Answers drift from the original question — either by being too verbose, adding unnecessary context, or partially addressing a different aspect of the question.

**Examples:**
- (none)

**Root cause:** The current RAG prompt does not explicitly instruct the model to be concise. When retrieved chunks contain loosely related information, the model tends to summarize all of it rather than focusing on the specific question.

**Proposed fix:**
- Update prompt: add "Answer concisely and directly. Focus only on what the question asks."
- Apply **query decomposition**: break complex multi-part questions into sub-queries before retrieval

---

## Summary

| Cluster | Count | Primary Metric Failure | Root Cause |
|---------|-------|------------------------|------------|
| C1 | 9 | Faithfulness < 0.60 | Hallucination due to incomplete chunks |
| C2 | 1 | Context Recall < 0.50 | Retriever misses multi-hop relevant docs |
| C3 | 0 | Answer Relevancy < 0.55 | Verbose/drifted answers |