# Lab 24 — Full Evaluation & Guardrail System

**Student:** Ho Tran Dinh Nguyen — 2A202600080
**Program:** AICB-P2T3, VinUniversity

## Overview

This project implements a production-ready evaluation and guardrail system for a RAG (Retrieval-Augmented Generation) pipeline built on top of an AI/ML knowledge base (12 Wikipedia articles, ~67 pages). The system covers four phases: automated RAGAS evaluation, LLM-as-Judge calibration, a multi-layer input/output guardrail stack, and a production blueprint document.

The RAG pipeline uses OpenAI `text-embedding-3-small` embeddings stored in FAISS, with `gpt-4o-mini` for generation. The entire system is designed to run without a GPU.

## Setup

```
pip install -r requirements.txt
python -m spacy download en_core_web_lg
cp .env.example .env
# Fill in OPENAI_API_KEY and GROQ_API_KEY in .env
```

## Results Summary

### Phase A (RAGAS)
- Test set: 51 questions (50% single-hop, 25% multi-hop specific, 25% multi-hop abstract)
- Faithfulness: 0.634 | Answer Relevancy: 0.568 | Context Precision: 0.882 | Context Recall: 0.637
- Context Precision achieved target (0.882 >= 0.70); faithfulness and AR below min due to hallucination on incomplete context chunks
- Total eval cost: ~$1.20
- Identified 3 failure clusters: C1 (hallucination), C2 (retrieval gaps), C3 (verbose answers)

### Phase B (LLM-Judge)
- RAG v1 (top_k=4) vs RAG v2 (top_k=6) compared across 30 questions
- 80% ties, 20% B wins — v2 marginally better with more context
- Cohen's kappa vs human: 1.00 (perfect on 10-pair sample)
- Position bias detected: A wins as first only 3.3% (judge shows B/tie preference)
- Length bias: not significant (44.4% B wins when longer, near 50% baseline)

### Phase C (Guardrails)
- PII detection: 100% (6/6), Latency P95: 50ms
- Topic validator: 85% accuracy (17/20), threshold=0.42
- Adversarial defense: 100% detection (20/20), FP rate: 10%
- Output guard (GPT-4o-mini classifier replacing decommissioned llama-guard-3-8b): 100% unsafe detection, 0% FP
- L1 P95: 591ms (above 50ms target — OpenAI embedding API latency; fix: local embeddings)
- L3 P95: 1479ms (above 100ms target — GPT-4o-mini latency; fix: local Llama Guard when available)
- Benchmark: 100 requests, results in phase-c/latency_benchmark.csv

### Phase D (Blueprint)
See [phase-d/blueprint.md](phase-d/blueprint.md) — 10 SLOs, 4-layer Mermaid architecture diagram, 3 incident playbooks, cost analysis for 100k queries/month (~$192/month).

## Lessons Learned

RAGAS evaluation revealed that faithfulness is the hardest metric: Context Precision was high (0.882) because FAISS retrieval was precise, but the LLM hallucinated when chunks were too short for reasoning questions. The most impactful fix would be hybrid retrieval with a cross-encoder reranker.

For guardrails, topic validation via embedding similarity is effective but threshold-sensitive. The 0.42 threshold balanced adversarial blocking (100%) with legitimate query pass-through (90%). Using GPT-4o-mini as a safety classifier proved more reliable than depending on third-party models that may be decommissioned.

## Bonus Tasks

| # | Task | Points | Result |
|---|------|--------|--------|
| B1 | Prompt Guard Meta (llama-prompt-guard-2-86m) | +2 | 90% detection, 0% FP, P95=339ms |
| B2 | Cross-judge protocol (gpt-4o-mini + llama-3.3-70b) | +3 | 73.3% agreement rate |
| B3 | SelfCheckGPT (N=5 samples, consistency check) | +4 | avg score=0.930, 0/15 flagged |
| B4 | NeMo Guardrails (config + Colang rails) | +3 | 100% test accuracy (fallback sim) |
| B5 | Eval Dashboard (Streamlit) | +3 | `streamlit run bonus/dashboard.py` |
| B6 | Blog post | +2 | `bonus/blog_post.md` |

**Note on B4:** `nemoguardrails` requires `annoy` which needs Microsoft C++ Build Tools on Windows.
The Colang config files (`bonus/nemo_config/`) are complete. Run on Linux/Mac with `pip install nemoguardrails`.
The runner script (`bonus/nemo_guardrails.py`) auto-falls back to the existing guardrail stack and achieves 100% test accuracy in simulation mode.

## Demo Video
[Lab 24 Demo — 5-minute walkthrough](https://youtu.be/LEl08qxOGnY)
