# encoding: utf-8
"""
Bonus 2 — Cross-judge Protocol (+3)
Runs pairwise comparison using TWO judge models:
  - Judge 1: gpt-4o-mini (OpenAI)
  - Judge 2: llama-3.3-70b-versatile (Groq)
Aggregate: if both agree -> that winner; if they disagree -> tie.
Output: bonus/cross_judge_results.csv + cross_judge_report.md
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import json
import time
import pandas as pd
import numpy as np
from openai import OpenAI
from groq import Groq

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
groq_client   = Groq(api_key=os.getenv("GROQ_API_KEY", ""))

JUDGE_SYSTEM = "You are an impartial evaluator. Output JSON only, no markdown."

JUDGE_TEMPLATE = """Compare two AI answers to the same question.

Question: {question}
Answer A: {answer_a}
Answer B: {answer_b}

Criteria: factual accuracy, relevance, conciseness.
Output JSON only:
{{"winner": "A" or "B" or "tie", "reason": "one sentence"}}"""


def call_openai_judge(question: str, a: str, b: str) -> tuple[str, str]:
    prompt = JUDGE_TEMPLATE.format(question=question, answer_a=a, answer_b=b)
    resp = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user",   "content": prompt},
        ],
        temperature=0,
        max_tokens=100,
    )
    raw = resp.choices[0].message.content.strip()
    return _parse(raw)


def call_groq_judge(question: str, a: str, b: str) -> tuple[str, str]:
    prompt = JUDGE_TEMPLATE.format(question=question, answer_a=a, answer_b=b)
    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user",   "content": prompt},
        ],
        temperature=0,
        max_tokens=100,
    )
    raw = resp.choices[0].message.content.strip()
    return _parse(raw)


def _parse(text: str) -> tuple[str, str]:
    try:
        text = text.replace("```json", "").replace("```", "").strip()
        d = json.loads(text)
        return d.get("winner", "tie"), d.get("reason", "")
    except Exception:
        if '"A"' in text or "'A'" in text:
            return "A", "parsed"
        if '"B"' in text or "'B'" in text:
            return "B", "parsed"
        return "tie", "parse error"


def aggregate(w1: str, w2: str) -> str:
    if w1 == w2:
        return w1
    return "tie"


def run_cross_judge():
    src = os.path.join(os.path.dirname(__file__), "..", "phase-b", "pairwise_results.csv")
    df = pd.read_csv(src, encoding="utf-8")
    # pairwise_results.csv has columns: question, answer_a, answer_b, run1_winner, run2_winner, winner_after_swap
    questions = df["question"].tolist()
    answers_a = df["answer_a"].tolist()
    answers_b = df["answer_b"].tolist()

    records = []
    agreements = 0

    for i, (q, a, b) in enumerate(zip(questions, answers_a, answers_b)):
        print(f"  [{i+1}/{len(questions)}] judging...")
        start = time.perf_counter()

        try:
            w_openai, r_openai = call_openai_judge(q, str(a), str(b))
        except Exception as e:
            w_openai, r_openai = "tie", f"error:{e}"

        try:
            w_groq, r_groq = call_groq_judge(q, str(a), str(b))
        except Exception as e:
            w_groq, r_groq = "tie", f"error:{e}"

        final = aggregate(w_openai, w_groq)
        agree = w_openai == w_groq
        if agree:
            agreements += 1

        lat = (time.perf_counter() - start) * 1000
        records.append({
            "question": q[:120],
            "answer_a": str(a)[:120],
            "answer_b": str(b)[:120],
            "openai_winner": w_openai,
            "openai_reason": r_openai[:80],
            "groq_winner": w_groq,
            "groq_reason": r_groq[:80],
            "final_winner": final,
            "agreed": agree,
            "latency_ms": round(lat, 1),
        })
        print(f"    openai={w_openai}  groq={w_groq}  final={final}  agree={agree}")

    out_df = pd.DataFrame(records)
    out_path = os.path.join(os.path.dirname(__file__), "cross_judge_results.csv")
    out_df.to_csv(out_path, index=False, encoding="utf-8")

    agreement_rate = agreements / len(records)
    dist = out_df["final_winner"].value_counts().to_dict()
    latencies = out_df["latency_ms"].tolist()
    p95 = np.percentile(latencies, 95)

    _write_report(agreement_rate, dist, out_df, p95, len(records))
    return agreement_rate, dist


def _write_report(agreement_rate, dist, df, p95, n):
    a_wins  = dist.get("A", 0)
    b_wins  = dist.get("B", 0)
    ties    = dist.get("tie", 0)

    openai_dist = df["openai_winner"].value_counts().to_dict()
    groq_dist   = df["groq_winner"].value_counts().to_dict()

    report = f"""# Cross-Judge Report

## Protocol
Two judge models evaluated the same {n} question pairs (RAG v1 vs RAG v2):
- **Judge 1**: gpt-4o-mini (OpenAI)
- **Judge 2**: llama-3.3-70b-versatile (Groq)
- **Aggregation**: unanimous agreement = that winner; disagreement = tie

## Agreement Rate
**{agreement_rate:.1%}** ({int(agreement_rate*n)}/{n} pairs agreed)

## Final Winner Distribution

| Winner | Count | % |
|--------|-------|---|
| A (RAG v1, top_k=4) | {a_wins} | {a_wins/n:.1%} |
| B (RAG v2, top_k=6) | {b_wins} | {b_wins/n:.1%} |
| Tie | {ties} | {ties/n:.1%} |

## Per-Judge Breakdown

| Judge | A wins | B wins | Ties |
|-------|--------|--------|------|
| gpt-4o-mini | {openai_dist.get('A',0)} | {openai_dist.get('B',0)} | {openai_dist.get('tie',0)} |
| llama-3.3-70b | {groq_dist.get('A',0)} | {groq_dist.get('B',0)} | {groq_dist.get('tie',0)} |

## Latency
- P95 per pair (both judges): {p95:.0f}ms

## Interpretation
Cross-judge agreement at {agreement_rate:.1%} indicates {'high' if agreement_rate >= 0.7 else 'moderate'} consistency between the two judge models.
{'B (RAG v2 top_k=6) is preferred by both judges' if b_wins > a_wins else 'A (RAG v1 top_k=4) is preferred or results are tied'}.
"""

    report_path = os.path.join(os.path.dirname(__file__), "cross_judge_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    print("Running cross-judge protocol (gpt-4o-mini vs llama-3.3-70b-versatile)...")
    agreement_rate, dist = run_cross_judge()
    print(f"\n=== Cross-Judge Results ===")
    print(f"Agreement rate: {agreement_rate:.1%}")
    print(f"Final distribution: {dist}")
