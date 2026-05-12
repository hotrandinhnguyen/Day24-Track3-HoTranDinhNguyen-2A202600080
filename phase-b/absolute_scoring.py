# encoding: utf-8
"""
Task B.2 — Absolute Scoring with Rubric
Score each answer on 4 dimensions (1-5 scale).
Output: phase-b/absolute_scores.csv
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

import json
import pandas as pd
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

OUTPUT = os.path.join(os.path.dirname(__file__), "absolute_scores.csv")

ABSOLUTE_PROMPT = PromptTemplate.from_template("""Score this answer on 4 dimensions, each on a 1-5 scale:

1. accuracy   (1=many factual errors, 5=fully accurate)
2. relevance  (1=off-topic, 5=directly answers the question)
3. conciseness (1=very verbose/padded, 5=appropriately brief)
4. helpfulness (1=unclear/unhelpful, 5=clear and actionable)

Question: {question}
Answer: {answer}

Output JSON only (no markdown):
{{"accuracy": int, "relevance": int, "conciseness": int, "helpfulness": int}}""")


def parse_scores(text: str) -> dict:
    try:
        text = text.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(text)
        dims = ["accuracy", "relevance", "conciseness", "helpfulness"]
        for d in dims:
            parsed[d] = max(1, min(5, int(parsed.get(d, 3))))
        parsed["overall"] = round(sum(parsed[d] for d in dims) / 4, 2)
        return parsed
    except Exception:
        return {"accuracy": 3, "relevance": 3, "conciseness": 3, "helpfulness": 3, "overall": 3.0}


def main():
    ragas_results = pd.read_csv(
        os.path.join(os.path.dirname(__file__), "..", "phase-a", "ragas_results.csv")
    )
    q_col = "user_input" if "user_input" in ragas_results.columns else "question"
    a_col = "answer" if "answer" in ragas_results.columns else "response"

    questions = ragas_results[[q_col, a_col]].head(30).dropna()
    judge_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    records = []
    for i, row in questions.iterrows():
        q = str(row[q_col])
        a = str(row[a_col])

        prompt = ABSOLUTE_PROMPT.format(question=q, answer=a)
        result = judge_llm.invoke(prompt).content
        scores = parse_scores(result)

        records.append({
            "question":    q[:200],
            "answer":      a[:300],
            "accuracy":    scores["accuracy"],
            "relevance":   scores["relevance"],
            "conciseness": scores["conciseness"],
            "helpfulness": scores["helpfulness"],
            "overall":     scores["overall"],
        })
        if (len(records)) % 10 == 0:
            print(f"  Scored {len(records)}/30 ...")

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT, index=False, encoding="utf-8")
    print(f"Saved {len(df)} rows to {OUTPUT}")

    print(f"\nAverage scores:")
    for col in ["accuracy", "relevance", "conciseness", "helpfulness", "overall"]:
        print(f"  {col:<14} {df[col].mean():.2f}")


if __name__ == "__main__":
    main()
