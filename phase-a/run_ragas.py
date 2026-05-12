# encoding: utf-8
"""
Task A.2 — Run RAGAS 4 Metrics
Reads testset_v1.csv, runs each question through the RAG pipeline,
then evaluates with faithfulness, answer_relevancy, context_precision, context_recall.
Output: phase-a/ragas_results.csv, phase-a/ragas_summary.json
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

import json
import ast
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_openai import ChatOpenAI
from rag_pipeline import my_rag_pipeline

TESTSET = os.path.join(os.path.dirname(__file__), "testset_v1.csv")
RESULTS = os.path.join(os.path.dirname(__file__), "ragas_results.csv")
SUMMARY = os.path.join(os.path.dirname(__file__), "ragas_summary.json")

def parse_contexts(val):
    """Parse contexts column — could be list, string repr of list, or plain string."""
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
        return [val]
    return [str(val)]

def main():
    df = pd.read_csv(TESTSET)
    print(f"Loaded {len(df)} test questions")

    print("Running RAG pipeline on each question...")
    records = []
    for i, row in df.iterrows():
        question = str(row["question"])
        ground_truth = str(row.get("ground_truth", ""))

        try:
            answer, contexts = my_rag_pipeline(question)
        except Exception as e:
            print(f"  [{i}] ERROR: {e}")
            answer = ""
            contexts = []

        records.append({
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": ground_truth,
        })

        if (i + 1) % 10 == 0:
            print(f"  Progress: {i + 1}/{len(df)}")

    print(f"\nAll {len(records)} questions answered. Running RAGAS evaluation...")

    dataset = Dataset.from_list(records)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        raise_exceptions=False,
    )

    results_df = scores.to_pandas()
    results_df.to_csv(RESULTS, index=False, encoding="utf-8")
    print(f"Saved detailed results to {RESULTS}")

    summary = {
        "faithfulness":      round(float(results_df["faithfulness"].mean(skipna=True)), 4),
        "answer_relevancy":  round(float(results_df["answer_relevancy"].mean(skipna=True)), 4),
        "context_precision": round(float(results_df["context_precision"].mean(skipna=True)), 4),
        "context_recall":    round(float(results_df["context_recall"].mean(skipna=True)), 4),
    }

    with open(SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {SUMMARY}")

    print("\n=== RAGAS Summary ===")
    targets = {
        "faithfulness":      (0.85, 0.70),
        "answer_relevancy":  (0.80, 0.65),
        "context_precision": (0.70, 0.55),
        "context_recall":    (0.75, 0.60),
    }
    for metric, score in summary.items():
        target, min_ok = targets[metric]
        status = "TARGET" if score >= target else ("OK" if score >= min_ok else "BELOW MIN")
        print(f"  {metric:<22} {score:.4f}  [{status}]  (target={target}, min={min_ok})")


if __name__ == "__main__":
    main()
