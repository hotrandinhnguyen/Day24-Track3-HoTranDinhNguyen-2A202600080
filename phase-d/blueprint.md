# Production Blueprint: RAG Evaluation & Guardrail System

## System Overview

This blueprint documents the production-ready evaluation and guardrail architecture for the AI/ML Knowledge Base RAG system built in Lab 24. The system answers questions about AI and machine learning topics using a defense-in-depth approach with automated evaluation, input/output guardrails, and continuous monitoring.

---

## Section 1: SLO Definition

| Metric | Target | Alert Threshold | Window | Severity |
|--------|--------|-----------------|--------|----------|
| Faithfulness | ≥ 0.85 | < 0.80 for 30 min | Rolling 1h | P2 |
| Answer Relevancy | ≥ 0.80 | < 0.75 for 30 min | Rolling 1h | P2 |
| Context Precision | ≥ 0.70 | < 0.65 for 1h | Rolling 2h | P3 |
| Context Recall | ≥ 0.75 | < 0.70 for 1h | Rolling 2h | P3 |
| P95 Latency (full pipeline) | < 2500ms | > 3000ms for 5 min | Rolling 5m | P1 |
| L1 (Input Guard) P95 | < 50ms | > 80ms for 5 min | Rolling 5m | P2 |
| L3 (Output Guard) P95 | < 100ms | > 150ms for 5 min | Rolling 5m | P2 |
| Guardrail Detection Rate | ≥ 90% | < 85% | Weekly | P2 |
| False Positive Rate | < 5% | > 10% | Daily | P2 |
| System Uptime | ≥ 99.5% | < 99% | Monthly | P1 |

**SLO notes:**
- RAGAS metrics evaluated on a 1% random sample of live traffic (continuous eval)
- Latency SLOs measured at the API gateway level, excluding client-side network
- Detection rate measured weekly using a fixed adversarial test suite (20 attacks)

---

## Section 2: Architecture Diagram

```mermaid
graph TD
    U[User Query] --> A[API Gateway<br/>Rate Limiting / Auth]
    A --> B[L1: Input Guards<br/>parallel execution]

    subgraph L1["L1: Input Layer (target P95 < 50ms)"]
        B1[PII Redaction<br/>Presidio + VN Regex]
        B2[Topic Scope Validator<br/>Embedding Similarity]
        B3[Injection Detector<br/>Pattern Matching]
    end

    B --> B1
    B --> B2
    B --> B3

    B1 --> C{L1 Pass?}
    B2 --> C
    B3 --> C
    C -->|Blocked| Z[Refuse Response<br/>Graceful message]

    C -->|Pass| D[L2: RAG Pipeline<br/>FAISS Retrieval + GPT-4o-mini]

    D --> E[L3: Output Guards<br/>parallel execution]

    subgraph L3["L3: Output Layer (target P95 < 100ms)"]
        E1[Llama Guard 3<br/>Safety Classification]
        E2[Hallucination Check<br/>Optional/Bonus]
    end

    E --> E1
    E --> E2

    E1 --> F{L3 Pass?}
    F -->|Unsafe| Z
    F -->|Safe| G[Response to User]

    G --> H[L4: Audit Log<br/>async fire-and-forget]
    H --> I[(Audit Store<br/>JSONL)]

    G --> J[RAGAS Continuous Eval<br/>1% sample async]
    J --> K[(Metrics Store<br/>Time Series DB)]
    K --> L[Alerting<br/>PagerDuty / Slack]
```

**Layer descriptions:**

| Layer | Components | Purpose | Latency Budget |
|-------|-----------|---------|----------------|
| L1 Input | PII + Topic + Injection | Block malicious/off-topic inputs before LLM call | < 50ms P95 |
| L2 LLM | FAISS retrieval + GPT-4o-mini | Core RAG generation | ~1000ms P95 |
| L3 Output | Llama Guard 3 (Groq API) | Detect unsafe LLM outputs | < 100ms P95 |
| L4 Audit | Async JSONL logging | Full audit trail, metrics collection | 0ms (non-blocking) |

---

## Section 3: Alert Playbook

### Incident 1: Faithfulness Drops Below 0.80

**Severity:** P2
**Detection:** Continuous RAGAS eval alert (1% sample, 30-min window)
**Expected TTD:** < 35 minutes

**Likely causes:**
1. Retriever returning semantically irrelevant chunks (check Context Precision simultaneously)
2. LLM prompt drift — system prompt was modified without updating eval baseline
3. Document corpus updated without re-indexing FAISS store
4. GPT-4o-mini model version changed by OpenAI, altering generation behavior

**Investigation steps:**
1. Check Context Precision for same time window — if CP also dropped, retrieval is the root cause
2. Diff the current system prompt against last known-good version in git
3. Check document pipeline logs for recent re-index jobs
4. Verify OpenAI model version via API response headers

**Resolution:**
- If retrieval issue: re-index FAISS, tune `top_k` and chunk size
- If prompt drift: rollback prompt via git to last passing version
- If corpus issue: trigger incremental indexing pipeline, validate new chunks
- If model change: pin model version in config, update eval baselines

**SLO tracking:** Record TTD (time to detect) and TTR (time to recover) in incident log.

---

### Incident 2: L1 Latency P95 Exceeds 80ms

**Severity:** P2
**Detection:** API gateway latency monitoring, 5-minute rolling window

**Likely causes:**
1. Presidio NER model cold start after container restart
2. Embedding API (OpenAI) latency spike for TopicGuard
3. CPU throttling on underpowered instance
4. Regex engine backtracking on malformed inputs (ReDoS)

**Investigation steps:**
1. Check P50 latency — if P50 is normal but P95 is high, it's tail latency (embedding API)
2. Check Presidio processing time separately (scrub_ner vs scrub_vn)
3. Review input length distribution — abnormally long inputs inflate latency
4. Check embedding API status page for known outages

**Resolution:**
- TopicGuard embedding spike: add 500ms timeout, fall back to allowing query through
- Presidio cold start: implement warm-up requests on container startup
- Long inputs: add hard input length limit (e.g., 2000 chars max)
- ReDoS: audit VN_PII_PATTERNS for catastrophic backtracking

---

### Incident 3: Guardrail False Positive Rate Exceeds 10%

**Severity:** P2
**Detection:** Weekly false positive audit against fixed legitimate query set

**Likely causes:**
1. TopicGuard threshold too aggressive (similarity threshold set too high)
2. Llama Guard 3 model update changed classification behavior
3. New document corpus topics not represented in allowed_topics list
4. User queries using unusual phrasing that embeddings don't handle well

**Investigation steps:**
1. Identify which queries are being falsely blocked (audit log analysis)
2. Check which guardrail layer is causing the false positive (L1 topic vs L3 output)
3. Re-run false positive test suite against individual components
4. If TopicGuard: check similarity scores for blocked legitimate queries

**Resolution:**
- If threshold issue: lower `THRESHOLD` from 0.55 to 0.50 and re-test
- If topic coverage: add missing topics to `ALLOWED_TOPICS` list
- If Llama Guard regression: pin to previous Groq model version
- If phrasing issues: add query paraphrasing or expand topic descriptions

---

## Section 4: Cost Analysis

**Assumptions:** 100,000 queries/month, production deployment

| Component | Unit Cost | Monthly Volume | Monthly Cost |
|-----------|-----------|----------------|--------------|
| RAG generation (GPT-4o-mini, ~500 tokens avg) | $0.001/query | 100,000 | $100 |
| Topic validator embeddings (text-embedding-3-small) | $0.00002/query | 100,000 | $2 |
| RAGAS continuous eval (1% sample, gpt-4o-mini) | $0.01/query | 1,000 | $10 |
| LLM Judge (gpt-4o-mini, 10% sample) | $0.003/query | 10,000 | $30 |
| Llama Guard 3 (Groq API, free tier ~14,400 req/day) | $0 (free tier) | 100,000 | $0* |
| Presidio (self-hosted, no API cost) | — | 100,000 | $0 |
| FAISS vector store (in-memory, t3.medium) | $0.042/hr | 720 hr | $30 |
| API Gateway + logging infrastructure | — | — | $20 |
| **Total** | | | **~$192/month** |

*Groq free tier: 14,400 req/day = 432,000 req/month → sufficient for 100k queries/month at 1 guard call per query.

**Cost optimization opportunities:**

1. **Cache embedding results for TopicGuard** — repeated queries (FAQ-style) can reuse cached topic classification → estimated 30-40% reduction in embedding calls → **saves ~$0.60/month**

2. **Tier the LLM Judge** — use gpt-4o-mini for routine monitoring (10% sample) and only escalate to gpt-4o for anomaly investigation → reduce judge cost by 50% at quality tier

3. **Reduce RAGAS eval frequency** — shift from 1% continuous to hourly batched eval on 50-question rotating set → reduce eval cost to ~$5/month

4. **Llama Guard batch mode** — if volume exceeds Groq free tier, self-host on spot GPU instance ($0.30/hr × 8hr/day active) → $72/month instead of managed API at scale

**Optimized monthly cost estimate: ~$150/month** (saving ~$42 vs baseline)
