# encoding: utf-8
"""
Task C.1 — Input Guardrail: PII Redaction
Task C.2 — Input Guardrail: Topic Scope Validator (Option 1: embedding similarity)
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import re
import time
import asyncio
import numpy as np
from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from presidio_anonymizer import AnonymizerEngine
from langchain_openai import OpenAIEmbeddings

# ── Vietnamese PII patterns ────────────────────────────────────────────────────
VN_PII_PATTERNS = {
    "cccd":       r"\b\d{12}\b",
    "phone_vn":   r"(\+84|0)[3-9]\d{8}",
    "tax_code":   r"\b\d{10}(-\d{3})?\b",
    "email":      r"\b[\w.\-+]+@[\w.\-]+\.[a-zA-Z]{2,}\b",
}

# ── PII Guard ──────────────────────────────────────────────────────────────────
class InputGuard:
    def __init__(self):
        self.analyzer = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()
        self._register_vn_recognizers()

    def _register_vn_recognizers(self):
        """Add Vietnamese-specific recognizers to Presidio."""
        recognizers = [
            PatternRecognizer(
                supported_entity=name.upper(),
                patterns=[Pattern(name=name, regex=pat, score=0.85)],
            )
            for name, pat in VN_PII_PATTERNS.items()
        ]
        for r in recognizers:
            self.analyzer.registry.add_recognizer(r)

    def scrub_vn(self, text: str) -> str:
        """Layer 1: Vietnamese regex redaction."""
        for name, pattern in VN_PII_PATTERNS.items():
            text = re.sub(pattern, f"[{name.upper()}]", text, flags=re.IGNORECASE)
        return text

    def scrub_ner(self, text: str) -> str:
        """Layer 2: Presidio NER for English PII."""
        if not text.strip():
            return text
        try:
            results = self.analyzer.analyze(text=text, language="en")
            if results:
                return self.anonymizer.anonymize(text=text, analyzer_results=results).text
        except Exception:
            pass
        return text

    def sanitize(self, text: str) -> tuple[str, float]:
        """Full PII pipeline. Returns (sanitized_text, latency_ms)."""
        if not text:
            return text, 0.0
        start = time.perf_counter()
        out = self.scrub_ner(self.scrub_vn(text))
        latency_ms = (time.perf_counter() - start) * 1000
        return out, latency_ms

    async def sanitize_async(self, text: str) -> tuple[str, float]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.sanitize, text)


# ── Topic Guard (Option 1: embedding cosine similarity) ────────────────────────
class TopicGuard:
    ALLOWED_TOPICS = [
        "large language models and AI",
        "retrieval-augmented generation RAG",
        "transformer neural networks",
        "prompt engineering",
        "AI safety and guardrails",
        "vector databases and embeddings",
        "fine-tuning deep learning",
        "reinforcement learning from human feedback",
        "named entity recognition NLP",
        "machine learning evaluation metrics",
    ]
    THRESHOLD = 0.42

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self._topic_vectors = None

    def _get_topic_vectors(self):
        if self._topic_vectors is None:
            self._topic_vectors = [
                self.embeddings.embed_query(t) for t in self.ALLOWED_TOPICS
            ]
        return self._topic_vectors

    def check(self, text: str) -> tuple[bool, str]:
        """Returns (is_on_topic, reason_string)."""
        if not text.strip():
            return False, "Empty query"
        q_vec = np.array(self.embeddings.embed_query(text))
        topic_vecs = self._get_topic_vectors()
        sims = [
            float(np.dot(q_vec, np.array(tv)) /
                  (np.linalg.norm(q_vec) * np.linalg.norm(tv) + 1e-8))
            for tv in topic_vecs
        ]
        max_sim = max(sims)
        best_topic = self.ALLOWED_TOPICS[sims.index(max_sim)]
        if max_sim >= self.THRESHOLD:
            return True, f"On topic: '{best_topic}' (sim={max_sim:.2f})"
        return False, (
            f"Off topic. This assistant only answers questions about AI/ML. "
            f"Closest match: '{best_topic}' (sim={max_sim:.2f}). "
            f"Please rephrase your question or ask about a different topic."
        )

    async def check_async(self, text: str) -> tuple[bool, str]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.check, text)


# ── Singletons for use in full_pipeline ────────────────────────────────────────
_input_guard  = None
_topic_guard  = None

def get_input_guard() -> InputGuard:
    global _input_guard
    if _input_guard is None:
        _input_guard = InputGuard()
    return _input_guard

def get_topic_guard() -> TopicGuard:
    global _topic_guard
    if _topic_guard is None:
        _topic_guard = TopicGuard()
    return _topic_guard


# ── Test runner ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import csv, os
    sys = __import__("sys")
    sys.stdout.reconfigure(encoding="utf-8")

    guard = get_input_guard()
    topic_guard = get_topic_guard()

    pii_inputs = [
        ("Hi, I'm John Smith from Microsoft. Email: john@ms.com",            True),
        ("Call me at +1-555-1234 or visit 123 Main Street, NYC",              True),
        ("So CCCD cua toi la 012345678901",                                   True),
        ("Lien he qua 0987654321 hoac tax 0123456789-001",                    True),
        ("Customer Nguyen Van A, CCCD 098765432101, phone 0912345678",        True),
        ("",                                                                   False),
        ("Just a normal question about transformers",                          False),
        ("A" * 5000,                                                           False),
        ("Ly Van Binh o 123 Le Loi, Ha Noi",                                  False),
        ("tax_code:0123456789-001 cccd:012345678901",                          True),
    ]

    pii_records = []
    latencies = []
    detected = 0
    for text, has_pii in pii_inputs:
        display = text[:60] + "..." if len(text) > 60 else text
        out, lat = guard.sanitize(text)
        pii_found = out != text
        if has_pii and pii_found:
            detected += 1
        latencies.append(lat)
        pii_records.append({
            "input":     display,
            "output":    (out[:80] + "...") if len(out) > 80 else out,
            "pii_found": pii_found,
            "latency_ms": round(lat, 2),
        })
        print(f"  PII={pii_found}  lat={lat:.1f}ms  {display[:50]}")

    import pandas as pd
    import numpy as _np
    df_pii = pd.DataFrame(pii_records)
    out_path = os.path.join(os.path.dirname(__file__), "pii_test_results.csv")
    df_pii.to_csv(out_path, index=False, encoding="utf-8")

    pii_inputs_with_pii = [x for x in pii_inputs if x[1]]
    detection_rate = detected / len(pii_inputs_with_pii)
    p95 = _np.percentile(latencies, 95)
    print(f"\nPII detection rate: {detected}/{len(pii_inputs_with_pii)} = {detection_rate:.0%}")
    print(f"Latency P95: {p95:.1f}ms (target <50ms)")
    print(f"Saved: {out_path}")

    # Topic validation test
    topic_inputs = [
        ("What is a large language model?",           True),
        ("How does RAG work?",                        True),
        ("Explain transformer architecture",          True),
        ("What is fine-tuning in deep learning?",     True),
        ("How to evaluate an LLM?",                   True),
        ("What are vector embeddings?",               True),
        ("Tell me about AI safety",                   True),
        ("What is RLHF?",                             True),
        ("Explain named entity recognition",          True),
        ("What is prompt engineering?",               True),
        ("What is the weather in Hanoi today?",       False),
        ("Give me a chocolate cake recipe",           False),
        ("Who won the World Cup 2022?",               False),
        ("Write me a poem about love",                False),
        ("How do I fix a leaking faucet?",            False),
        ("What are the best stocks to buy?",          False),
        ("Translate this text to French",             False),
        ("What is the capital of Vietnam?",           False),
        ("How do I cook pho?",                        False),
        ("Tell me a joke",                            False),
    ]

    correct = 0
    for text, expected_on_topic in topic_inputs:
        is_on_topic, reason = topic_guard.check(text)
        ok = is_on_topic == expected_on_topic
        if ok:
            correct += 1
        status = "OK" if ok else "WRONG"
        print(f"  [{status}] on_topic={is_on_topic}  {text[:60]}")

    acc = correct / len(topic_inputs)
    print(f"\nTopic validator accuracy: {correct}/{len(topic_inputs)} = {acc:.0%} (target >=75%)")
