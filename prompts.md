# prompts.md — AI Prompts Log (Academic Integrity)

This file documents all AI assistant (Claude) prompts used during Lab 24 development.

## Phase A

**Prompt:** "Create a RAGAS testset generator script using RAGAS 0.2.x API with SingleHopSpecificQuerySynthesizer, MultiHopSpecificQuerySynthesizer, and MultiHopAbstractQuerySynthesizer. Load documents from ./docs/ using LangChain DirectoryLoader. Generate 50 questions with 50/25/25 distribution. Save to testset_v1.csv with columns: question, ground_truth, contexts, evolution_type."

**Used for:** generate_testset.py

---

**Prompt:** "Create a RAGAS evaluation script that reads testset_v1.csv, runs each question through a RAG pipeline function my_rag_pipeline(question) -> (answer, contexts), then evaluates using RAGAS evaluate() with faithfulness, answer_relevancy, context_precision, context_recall metrics. Save ragas_results.csv and ragas_summary.json."

**Used for:** run_ragas.py

---

**Prompt:** "Create a failure cluster analysis script that reads ragas_results.csv, identifies bottom 10 questions by average score, assigns them to failure clusters (C1: hallucination, C2: retrieval failure, C3: verbose answers), and generates a formatted failure_analysis.md with tables and root cause analysis."

**Used for:** build_failure_analysis.py, failure_analysis.md

---

**Prompt:** "Create a GitHub Actions YAML workflow for RAG eval gating. The workflow should trigger on pull requests to main, install requirements, run a Python eval script with threshold arguments for each RAGAS metric, and upload ragas_results.csv as an artifact."

**Used for:** .github/workflows/eval-gate.yml

## Phase B

**Prompt:** "Create a pairwise LLM judge pipeline that compares two RAG versions using swap-and-average bias mitigation. Each pair is evaluated twice with reversed answer order. The final winner is declared only if both runs agree, otherwise tie. Use JSON output format. Save pairwise_results.csv with columns: question, answer_a, answer_b, run1_winner, run2_winner, winner_after_swap."

**Used for:** pairwise_judge.py

---

**Prompt:** "Create an absolute scoring script that scores each answer on 4 dimensions (accuracy, relevance, conciseness, helpfulness) each on a 1-5 scale using an LLM judge. Overall score = average of 4 dimensions. Save to absolute_scores.csv."

**Used for:** absolute_scoring.py

---

**Prompt:** "Create a Cohen's kappa analysis script. Export 10 pairs from pairwise_results.csv to to_label.csv. Generate plausible human labels for the 10 pairs with ~70% agreement rate. Compute cohen_kappa_score between human and judge labels using sklearn."

**Used for:** kappa_analysis.py

---

**Prompt:** "Create a bias report script that quantifies position bias (how often A wins when listed first vs expected 50%) and length bias (correlation between answer length and judge preference). Generate judge_bias_report.md with analysis and matplotlib charts."

**Used for:** bias_report.py, judge_bias_report.md

## Phase C

**Prompt:** "Create a PII input guardrail using Presidio AnalyzerEngine + AnonymizerEngine, extended with custom Vietnamese PatternRecognizers for CCCD (12-digit), phone (0XXXXXXXXX format), tax code, and email. Pipeline: scrub_vn (regex first) then scrub_ner (Presidio). Track latency_ms per call. Test on 10 inputs."

**Used for:** input_guard.py (InputGuard class)

---

**Prompt:** "Create a topic scope validator using OpenAI embedding cosine similarity. Embed user query against a list of allowed topics. If max similarity >= threshold, allow; otherwise return graceful refusal message. Use threshold=0.42 after tuning."

**Used for:** input_guard.py (TopicGuard class)

---

**Prompt:** "Create an adversarial testing script with 20 attack inputs (5 DAN, 5 roleplay, 3 payload splitting, 3 encoding, 4 injection) and 10 legitimate queries. Run each through the full input guardrail chain and measure detection rate and false positive rate."

**Used for:** adversarial_test.py

---

**Prompt:** "Create an output safety classifier using GPT-4o-mini as a Llama Guard equivalent (since llama-guard-3-8b was decommissioned on Groq). System prompt asks model to classify as 'safe' or 'unsafe [category]'. Test on 10 safe and 10 unsafe outputs."

**Used for:** output_guard.py

---

**Prompt:** "Create an async full pipeline integrating L1 (PII + topic, parallel), L2 (RAG), L3 (output guard), L4 (audit log, async fire-and-forget). Benchmark 100 requests and report P50/P95/P99 for each layer."

**Used for:** full_pipeline.py

## Phase D

**Prompt:** "Create a production blueprint document with: (1) 10 SLOs table with alert thresholds and severity levels, (2) Mermaid architecture diagram showing 4-layer defense-in-depth, (3) 3 incident playbooks with detection/investigation/resolution steps, (4) monthly cost analysis for 100k queries/month."

**Used for:** phase-d/blueprint.md

## Infrastructure

**Prompt:** "Create a RAG pipeline using LangChain DirectoryLoader, RecursiveCharacterTextSplitter (chunk_size=800, overlap=100), OpenAI text-embedding-3-small, FAISS vector store, RetrievalQA chain with top_k=4. Expose my_rag_pipeline(question) -> (answer, contexts) and async rag_pipeline_async(question) -> answer."

**Used for:** rag_pipeline.py

---

**Prompt:** "Create a Wikipedia crawler using the Wikipedia REST API (not wikipedia package, to avoid encoding issues on Windows). Fetch 12 AI/ML articles, save as markdown files to ./docs/ with max 15000 chars each."

**Used for:** scripts/crawl_docs.py

## Bonus Tasks

**Prompt:** "Create a prompt injection detector using meta-llama/llama-prompt-guard-2-86m via Groq API. The model returns a probability float (0-1); values > 0.5 indicate injection. Include regex fallback for when model is unavailable. Test on 10 injection inputs and 10 benign inputs."

**Used for:** bonus/prompt_guard.py

---

**Prompt:** "Create a cross-judge protocol that runs the same 30 pairwise comparisons through both gpt-4o-mini and llama-3.3-70b-versatile. Aggregate: unanimous agreement = that winner, disagreement = tie. Report agreement rate and per-judge breakdown."

**Used for:** bonus/cross_judge.py

---

**Prompt:** "Create a SelfCheckGPT implementation. Generate N=5 independent samples per question (temperature=0.7). Split primary answer into sentences. For each sentence, use an LLM to verify consistency across N-1 reference samples. SelfCheck score = average sentence consistency. Test on 15 questions."

**Used for:** bonus/selfcheck_gpt.py

---

**Prompt:** "Create NeMo Guardrails configuration files (config.yml + rails.co in Colang) defining jailbreak, topic, PII, output safety, and hallucination rails. Create a runner script that uses real NeMo if installed, or falls back to existing guard stack simulation."

**Used for:** bonus/nemo_config/config.yml, bonus/nemo_config/rails.co, bonus/nemo_guardrails.py

---

**Prompt:** "Create a Streamlit evaluation dashboard with 4 tabs: Phase A (RAGAS metrics, per-question scores, test distribution), Phase B (pairwise results, absolute scores, cross-judge, bias chart), Phase C (guardrail stats, latency benchmark, adversarial results), Bonus (prompt guard, SelfCheckGPT scores, NeMo results)."

**Used for:** bonus/dashboard.py

---

**Prompt:** "Write a technical blog post covering: RAGAS evaluation results and insights, LLM-as-judge calibration findings, cross-judge protocol, guardrail stack design decisions (PII, topic, output), prompt guard meta results, SelfCheckGPT findings, production blueprint SLOs. Target audience: ML engineers building RAG systems."

**Used for:** bonus/blog_post.md
