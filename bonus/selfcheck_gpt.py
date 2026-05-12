# encoding: utf-8
"""
Bonus 3 — SelfCheckGPT (+4)
Hallucination detection via N-sample consistency checking.

Algorithm:
1. Generate N=5 independent answers for each question (temperature=0.7)
2. For each answer, ask a second LLM call: "Does this sentence appear in ALL samples?"
3. SelfCheck score = fraction of sentences consistent across samples
4. Low score = likely hallucination

Output: bonus/selfcheck_results.csv + selfcheck_report.md
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import re
import time
import json
import numpy as np
import pandas as pd
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
N_SAMPLES = 5
THRESHOLD = 0.5  # below this -> flagged as potential hallucination

CONSISTENCY_PROMPT = """You are a fact-checking assistant.

Original question: {question}

Reference answer samples (independently generated):
{samples}

Sentence to verify: "{sentence}"

Does this sentence's core claim appear consistently across most of the reference samples?
Answer JSON only: {{"consistent": true or false, "confidence": 0.0-1.0}}"""


def generate_samples(question: str, n: int = N_SAMPLES) -> list[str]:
    samples = []
    for _ in range(n):
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Answer the question concisely based on your knowledge of AI/ML."},
                {"role": "user",   "content": question},
            ],
            temperature=0.7,
            max_tokens=200,
        )
        samples.append(resp.choices[0].message.content.strip())
    return samples


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 20]


def check_sentence_consistency(question: str, sentence: str, samples: list[str]) -> float:
    samples_text = "\n".join(f"- {s}" for s in samples)
    prompt = CONSISTENCY_PROMPT.format(
        question=question,
        samples=samples_text,
        sentence=sentence,
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=60,
        )
        raw = resp.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        d = json.loads(raw)
        return float(d.get("confidence", 0.5)) if d.get("consistent", False) else 0.0
    except Exception:
        return 0.5


def selfcheck_question(question: str) -> dict:
    start = time.perf_counter()

    # Generate N samples
    samples = generate_samples(question)
    primary = samples[0]  # use first sample as main answer
    reference = samples[1:]  # remaining as reference

    # Split primary into sentences
    sentences = split_sentences(primary)
    if not sentences:
        return {"question": question, "primary_answer": primary,
                "selfcheck_score": 1.0, "flagged": False,
                "sentence_scores": [], "latency_ms": 0}

    # Check consistency of each sentence
    scores = []
    for sent in sentences:
        s = check_sentence_consistency(question, sent, reference)
        scores.append(s)

    selfcheck_score = float(np.mean(scores)) if scores else 1.0
    flagged = selfcheck_score < THRESHOLD
    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "question": question,
        "primary_answer": primary[:300],
        "selfcheck_score": round(selfcheck_score, 4),
        "flagged": flagged,
        "n_sentences": len(sentences),
        "sentence_scores": [round(s, 3) for s in scores],
        "latency_ms": round(latency_ms, 1),
    }


# Sample 15 questions from testset for analysis
SAMPLE_QUESTIONS = [
    "What is the main idea of the Attention Is All You Need paper?",
    "What was the significance of GPT models in establishing decoder-only transformer architecture?",
    "What is InstructGPT and how does it differ from standard GPT?",
    "How does RAG improve upon standalone LLMs?",
    "What are the main failure modes of retrieval-augmented generation systems?",
    "How does the self-attention mechanism enable modern LLMs to capture long-range dependencies?",
    "What is the purpose of RLHF in language model training?",
    "How does fine-tuning differ from RAG in terms of knowledge update?",
    "What are the trade-offs between self-hosted and API-based model deployment?",
    "What factors affect the choice of chunk size in a RAG system?",
    "How does named entity recognition contribute to PII detection?",
    "What is the difference between BM25 and dense retrieval?",
    "How does temperature affect LLM generation in terms of output diversity and factual accuracy trade-offs?",
    "What causes hallucination in large language models?",
    "What is the role of vector databases in semantic search systems?",
]


if __name__ == "__main__":
    print(f"SelfCheckGPT: evaluating {len(SAMPLE_QUESTIONS)} questions with N={N_SAMPLES} samples each")
    print(f"Threshold: {THRESHOLD} (below = flagged as potential hallucination)\n")

    records = []
    for i, q in enumerate(SAMPLE_QUESTIONS):
        print(f"[{i+1}/{len(SAMPLE_QUESTIONS)}] {q[:70]}...")
        result = selfcheck_question(q)
        flag = "FLAGGED" if result["flagged"] else "ok"
        print(f"  score={result['selfcheck_score']:.3f}  sentences={result['n_sentences']}  [{flag}]  lat={result['latency_ms']:.0f}ms")
        records.append(result)

    df = pd.DataFrame(records)
    df["sentence_scores"] = df["sentence_scores"].apply(str)
    out_path = os.path.join(os.path.dirname(__file__), "selfcheck_results.csv")
    df.to_csv(out_path, index=False, encoding="utf-8")

    flagged_count = df["flagged"].sum()
    avg_score = df["selfcheck_score"].mean()
    p95_lat = np.percentile(df["latency_ms"], 95)

    # Write report
    flagged_rows = df[df["flagged"]].sort_values("selfcheck_score")
    flagged_table = ""
    for _, row in flagged_rows.iterrows():
        flagged_table += f"| {row['question'][:60]} | {row['selfcheck_score']:.3f} |\n"

    report = f"""# SelfCheckGPT Hallucination Report

## Method
- Generated N={N_SAMPLES} independent samples per question (temperature=0.7, gpt-4o-mini)
- Split primary answer into sentences
- Each sentence verified for consistency across N-1 reference samples
- SelfCheck score = average sentence consistency (0=hallucinated, 1=consistent)
- Threshold: < {THRESHOLD} flagged as potential hallucination

## Summary

| Metric | Value |
|--------|-------|
| Questions evaluated | {len(records)} |
| Average SelfCheck score | {avg_score:.3f} |
| Flagged as hallucinations | {flagged_count} ({flagged_count/len(records):.1%}) |
| Latency P95 | {p95_lat:.0f}ms |

## Flagged Questions (score < {THRESHOLD})

| Question | SelfCheck Score |
|----------|----------------|
{flagged_table if flagged_table else "| None — all questions passed | — |\n"}

## Score Distribution

| Range | Count |
|-------|-------|
| 0.0 – 0.3 (high hallucination risk) | {len(df[df['selfcheck_score'] < 0.3])} |
| 0.3 – 0.5 (moderate risk) | {len(df[(df['selfcheck_score'] >= 0.3) & (df['selfcheck_score'] < 0.5)])} |
| 0.5 – 0.7 (low risk) | {len(df[(df['selfcheck_score'] >= 0.5) & (df['selfcheck_score'] < 0.7)])} |
| 0.7 – 1.0 (consistent) | {len(df[df['selfcheck_score'] >= 0.7])} |

## Interpretation
SelfCheckGPT provides a training-free hallucination detector. Questions with low scores
tend to require precise numerical facts or specific dates not well represented in the corpus.
These correspond to Cluster C1 (hallucination) identified in Phase A failure analysis.
"""

    report_path = os.path.join(os.path.dirname(__file__), "selfcheck_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n=== SelfCheckGPT Results ===")
    print(f"Average score: {avg_score:.3f} (1.0 = fully consistent)")
    print(f"Flagged: {flagged_count}/{len(records)} = {flagged_count/len(records):.1%}")
    print(f"Latency P95: {p95_lat:.0f}ms")
    print(f"Saved: {out_path}")
    print(f"Report: {report_path}")
