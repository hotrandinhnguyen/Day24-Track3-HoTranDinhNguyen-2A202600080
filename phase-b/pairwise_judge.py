# encoding: utf-8
"""
Task B.1 — Pairwise Judge Pipeline
Compare RAG v1 (top_k=4) vs RAG v2 (top_k=6) using swap-and-average.
Output: phase-b/pairwise_results.csv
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
from rag_pipeline import get_vectorstore, RAG_PROMPT
from langchain.chains import RetrievalQA

OUTPUT = os.path.join(os.path.dirname(__file__), "pairwise_results.csv")

JUDGE_PROMPT = PromptTemplate.from_template("""You are an impartial evaluator. Compare two answers to the same question.

Question: {question}
Answer A: {answer_a}
Answer B: {answer_b}

Evaluate based on:
- Factual accuracy
- Relevance to the question
- Conciseness

Output JSON only (no markdown):
{{"winner": "A" or "B" or "tie", "reason": "brief explanation"}}""")


def parse_judge_output(text: str) -> dict:
    try:
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception:
        if '"A"' in text or "'A'" in text:
            return {"winner": "A", "reason": "parsed from text"}
        if '"B"' in text or "'B'" in text:
            return {"winner": "B", "reason": "parsed from text"}
        return {"winner": "tie", "reason": "parse error"}


def pairwise_judge_with_swap(question, ans1, ans2, judge_llm) -> tuple[str, str, str]:
    """Returns (winner_after_swap, run1_winner, run2_winner)."""

    # Run 1: ans1=A, ans2=B
    prompt1 = JUDGE_PROMPT.format(question=question, answer_a=ans1, answer_b=ans2)
    r1 = parse_judge_output(judge_llm.invoke(prompt1).content)
    run1_winner = r1["winner"]

    # Run 2: swap order — ans2=A, ans1=B
    prompt2 = JUDGE_PROMPT.format(question=question, answer_a=ans2, answer_b=ans1)
    r2 = parse_judge_output(judge_llm.invoke(prompt2).content)
    # Flip the winner label since order was swapped
    if r2["winner"] == "A":
        run2_winner = "B"
    elif r2["winner"] == "B":
        run2_winner = "A"
    else:
        run2_winner = "tie"

    # Aggregate: agree → that winner, disagree → tie
    if run1_winner == run2_winner:
        final = run1_winner
    else:
        final = "tie"

    return final, run1_winner, run2_winner


def build_v2_chain(top_k=6):
    """RAG v2: same pipeline but top_k=6 for more context."""
    vs = get_vectorstore()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vs.as_retriever(search_kwargs={"k": top_k}),
        return_source_documents=False,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    return chain


def main():
    testset = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "phase-a", "testset_v1.csv"))
    ragas_results = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "phase-a", "ragas_results.csv"))

    # Use v1 answers from ragas_results
    v1_answers = {}
    q_col = "user_input" if "user_input" in ragas_results.columns else "question"
    a_col = "answer" if "answer" in ragas_results.columns else "response"
    for _, row in ragas_results.iterrows():
        v1_answers[str(row[q_col])] = str(row.get(a_col, ""))

    questions = testset.head(30)
    q_col_ts = "question" if "question" in testset.columns else "user_input"

    print("Building RAG v2 chain (top_k=6)...")
    v2_chain = build_v2_chain(top_k=6)
    judge_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    records = []
    for i, row in questions.iterrows():
        q = str(row[q_col_ts])
        ans_v1 = v1_answers.get(q, "")

        # Get v2 answer
        try:
            ans_v2 = v2_chain.invoke({"query": q})["result"]
        except Exception as e:
            ans_v2 = ""
            print(f"  v2 error [{i}]: {e}")

        if not ans_v1 or not ans_v2:
            print(f"  [{i}] SKIP (empty answer)")
            continue

        final, run1, run2 = pairwise_judge_with_swap(q, ans_v1, ans_v2, judge_llm)
        records.append({
            "question":          q[:200],
            "answer_a":          ans_v1[:500],
            "answer_b":          ans_v2[:500],
            "run1_winner":       run1,
            "run2_winner":       run2,
            "winner_after_swap": final,
        })
        print(f"  [{len(records)}/30] run1={run1}, run2={run2}, final={final}")

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT, index=False, encoding="utf-8")
    print(f"\nSaved {len(df)} rows to {OUTPUT}")

    # Quick stats
    vc = df["winner_after_swap"].value_counts()
    print(f"\nWinner distribution:\n{vc.to_string()}")
    pos_bias = (df["run1_winner"] == "A").sum() / len(df)
    print(f"\nPosition bias check: A wins as first = {pos_bias:.1%} (expected ~50%)")


if __name__ == "__main__":
    main()
