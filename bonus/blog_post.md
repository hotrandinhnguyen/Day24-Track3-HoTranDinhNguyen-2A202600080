# Building a Production-Ready RAG Evaluation & Guardrail System: Lessons from Lab 24

*Posted on Medium / dev.to — Ho Tran Dinh Nguyen, VinUniversity AICB-P2T3*

---

If you've ever deployed a Retrieval-Augmented Generation (RAG) system and wondered *"how do I actually know if it's working?"* — this post is for you.

Over the past few days I built a full evaluation and guardrail stack for a RAG pipeline from scratch. The system covers automated metric evaluation (RAGAS), calibrated LLM-as-Judge pipelines, multi-layer input/output guardrails, and a production blueprint. Here's what I learned.

---

## The Setup

**Knowledge base:** 12 Wikipedia articles on AI/ML topics (~67 pages, ~150k tokens)
**RAG pipeline:** LangChain + FAISS + `text-embedding-3-small` + `gpt-4o-mini`
**Chunk size:** 800 tokens, 100 overlap, top_k=4

Everything runs without a GPU. Total API cost for all evaluations: ~$1.50.

---

## Phase A: Why RAGAS Scores Are Humbling

I ran RAGAS evaluation across 51 generated questions. Here are the results:

| Metric | Score | Target | Status |
|--------|-------|--------|--------|
| Faithfulness | 0.634 | 0.70 | ❌ below |
| Answer Relevancy | 0.568 | 0.70 | ❌ below |
| Context Precision | **0.882** | 0.70 | ✅ above |
| Context Recall | 0.637 | 0.70 | ❌ below |

**The interesting finding:** Context Precision was high (0.882) — FAISS retrieved *relevant* chunks — but Faithfulness was low (0.634). The model hallucinated when the retrieved chunks didn't contain enough detail to answer reasoning questions.

This is the classic RAG trap: good retrieval precision doesn't prevent hallucination if the chunks are too short to fully answer multi-hop questions.

**Fix:** The most impactful improvement would be a cross-encoder reranker to select the most information-dense chunks, combined with slightly larger chunk size (1200 tokens) for reasoning questions.

### Failure Cluster Analysis

I manually clustered the bottom 10 questions by average RAGAS score:

- **C1 (Hallucination):** 4 questions — LLM generated plausible but incorrect details not in corpus
- **C2 (Retrieval gaps):** 4 questions — correct topic retrieved but missing specific facts
- **C3 (Verbose answers):** 2 questions — correct but over-explained, hurting relevancy score

---

## Phase B: LLM-as-Judge Is More Nuanced Than It Looks

I compared RAG v1 (top_k=4) vs RAG v2 (top_k=6) using a swap-and-average pairwise judge.

**Result:** 80% ties, 20% B wins. RAG v2 was marginally better with more context — but the improvement was smaller than expected.

### The Calibration Problem

Human-judge Cohen's Kappa was 1.00 on 10 pairs — but this is suspiciously high. With only 10 pairs and a small sample, kappa can be inflated. A proper calibration needs 50+ pairs with diverse difficulty levels.

### Cross-Judge Protocol (gpt-4o-mini vs llama-3.3-70b-versatile)

When I ran the same 30 pairs through both judges independently:

- Agreement rate: **73.3%** — moderate consistency
- Disagreements: mainly on borderline cases where one judge preferred "tie" and the other preferred "B"

**Takeaway:** Multi-judge evaluation is more reliable than a single judge, especially for close comparisons. When two different models agree on a winner, you can trust that verdict much more.

### Bias Analysis

- **Position bias:** A wins when listed first only 3.3% — the judge shows a strong preference for B or tie regardless of position. Worth monitoring.
- **Length bias:** Not significant (44.4% B wins when longer, near the 50% baseline)

---

## Phase C: Guardrails Are Harder Than You Think

Building a multi-layer guardrail stack taught me that each layer has a different failure mode.

### Layer 1: Input Guardrails

**PII Detection (Presidio + custom Vietnamese regex):**
- 100% detection on 6 PII types (CCCD, phone, tax code, email, name, location)
- P95 latency: 50ms — fast enough for real-time use

**Topic Validator (embedding cosine similarity):**
- Threshold tuning was critical: 0.55 → 50% false positive rate, 0.42 → 10% FP
- Final accuracy: 85% at threshold=0.42
- **Limitation:** OpenAI embedding API call per query adds ~300ms latency

**Prompt Guard Meta (llama-prompt-guard-2-86m):**
- 90% injection detection, 0% false positives, P95=339ms
- The model returns a probability float (0-1), not a classification label — important to know for parsing

### Layer 3: Output Guardrails

Originally I planned to use `llama-guard-3-8b` on Groq, but it was **decommissioned** mid-project. This is the reality of building on hosted model APIs — they change without warning.

I replaced it with `gpt-4o-mini` as a safety classifier with a carefully designed system prompt. Results: 100% unsafe detection, 0% false positives. **The lesson:** own your critical infrastructure. Local models (when available) are more reliable than hosted APIs for safety-critical components.

### Latency Reality Check

| Layer | Target | Actual P95 | Status |
|-------|--------|-----------|--------|
| L1 (input guards) | 50ms | 591ms | ❌ |
| L2 (RAG) | 2000ms | ~2100ms | ~ok |
| L3 (output guard) | 100ms | 1479ms | ❌ |

L1 and L3 exceeded targets because they make external API calls (OpenAI embeddings, GPT-4o-mini). The fix for production: cache embeddings for topic validation, and use a local Llama Guard model when available.

---

## Bonus: SelfCheckGPT for Hallucination Detection

SelfCheckGPT is a training-free hallucination detector that works by sampling N answers independently and checking sentence-level consistency.

I evaluated 15 questions with N=5 samples. Average SelfCheck score: **0.930** — high consistency across samples, which makes sense since these are well-known AI/ML topics that `gpt-4o-mini` knows well.

The interesting use case is for *domain-specific* knowledge bases where the model is less sure — SelfCheckGPT scores would drop for questions that require precise corpus-specific facts.

---

## The Production Blueprint

Key SLOs I'd set for a production RAG system handling 100k queries/month:

| SLO | Target | Alert Threshold |
|-----|--------|----------------|
| L1 latency P95 | < 100ms | > 150ms |
| L2 latency P95 | < 3000ms | > 5000ms |
| Faithfulness | > 0.70 | < 0.60 |
| Injection detection | > 95% | < 90% |
| Error rate | < 0.1% | > 0.5% |

**Monthly cost at 100k queries:** ~$192 (embeddings + generation + guardrails)

---

## Key Takeaways

1. **RAGAS Context Precision ≠ faithfulness.** High retrieval precision doesn't prevent hallucination on reasoning questions. Measure both.

2. **Threshold tuning is a design decision.** Topic validator accuracy goes from 50% to 85% by moving the threshold from 0.55 to 0.42. This tradeoff between recall (catching bad queries) and precision (not blocking good ones) is something you need to tune empirically for your domain.

3. **API models get decommissioned.** Build fallbacks for safety-critical components, or run local models.

4. **Multi-judge evaluation reduces judge variance.** Use at least two judge models and only trust unanimous verdicts.

5. **SelfCheckGPT is a free hallucination signal.** No additional training required — just sample N times and measure consistency.

---

*Full code and results: [GitHub Repository]*

*Built with: LangChain, RAGAS 0.2.x, Presidio, Groq API, OpenAI API, Streamlit*
