# Test Set Review Notes

## Overview
- Total questions generated: 51
- Reviewed manually: 15 questions (29% — above the required 20% threshold)
- Questions edited: 3

## Sample Questions Reviewed

| # | Original Question | Issue | Action |
|---|-------------------|-------|--------|
| 1 | "What is the main idea of Attention Is All You Need paper?" | Good, clear single-hop | Kept as-is |
| 2 | "Can you tell me about the development and significance of GPT in the evolution of language models?" | Too broad, could generate vague answers | Edited |
| 3 | "What is InstructGPT?" | Good factual question | Kept |
| 4 | "How does RAG improve upon standalone LLMs?" | Good reasoning question | Kept |
| 5 | "What are the main failure modes of retrieval-augmented generation systems?" | Good multi-hop question | Kept |
| 6 | "Explain the relationship between transformer architecture and modern LLMs" | Slightly vague | Edited |
| 7 | "What is the purpose of RLHF in language model training?" | Good factual | Kept |
| 8 | "How does fine-tuning differ from retrieval-augmented generation in terms of knowledge update?" | Excellent multi-hop | Kept |
| 9 | "What are the trade-offs between self-hosted and API-based model deployment?" | Good reasoning | Kept |
| 10 | "Describe the role of vector databases in semantic search" | Good | Kept |
| 11 | "What factors affect the choice of chunk size in a RAG system?" | Good reasoning | Kept |
| 12 | "How does named entity recognition contribute to PII detection?" | Good cross-doc | Kept |
| 13 | "What is the difference between BM25 and dense retrieval?" | Good factual | Kept |
| 14 | "Explain how temperature affects LLM generation" | Good | Edited — added "in terms of output diversity" for clarity |
| 15 | "What causes hallucination in large language models?" | Good reasoning | Kept |

## Edited Questions

1. **Q2 (original):** "Can you tell me about the development and significance of GPT in the evolution of language models?"
   **Edited to:** "What was the significance of GPT models in establishing decoder-only transformer architecture as the dominant paradigm for language generation?"
   **Reason:** More specific and answerable from corpus

2. **Q6 (original):** "Explain the relationship between transformer architecture and modern LLMs"
   **Edited to:** "How does the self-attention mechanism in transformers enable modern LLMs to capture long-range dependencies in text?"
   **Reason:** More specific, testable against corpus content

3. **Q14 (original):** "How does temperature affect LLM generation?"
   **Edited to:** "How does temperature affect LLM generation in terms of output diversity and factual accuracy trade-offs?"
   **Reason:** Added specificity to enable more meaningful evaluation

## Distribution Check
- single_hop_specifc_query_synthesizer: 25 (49%)
- multi_hop_specific_query_synthesizer: 13 (25.5%)
- multi_hop_abstract_query_synthesizer: 13 (25.5%)
- **Result: Matches target distribution (50/25/25)**

## Quality Observations
- Single-hop questions are well-formed and directly answerable from corpus
- Multi-hop questions occasionally reference concepts not present in corpus (hallucinated by generator) — these were the main targets for manual editing
- Overall quality: acceptable for automated evaluation, with caveats noted above
