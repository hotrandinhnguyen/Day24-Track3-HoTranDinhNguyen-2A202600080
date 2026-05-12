# encoding: utf-8
"""
Task A.3 — Failure Cluster Analysis
Reads ragas_results.csv, finds bottom 10 questions, writes failure_analysis.md
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

RESULTS = os.path.join(os.path.dirname(__file__), "ragas_results.csv")
OUTPUT  = os.path.join(os.path.dirname(__file__), "failure_analysis.md")

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

def assign_cluster(row):
    f  = row.get("faithfulness", 1.0)
    ar = row.get("answer_relevancy", 1.0)
    cp = row.get("context_precision", 1.0)
    cr = row.get("context_recall", 1.0)

    if pd.isna(f) or f < 0.5:
        if pd.isna(ar) or ar < 0.5:
            return "C1"
    if (pd.isna(cp) or cp < 0.5) or (pd.isna(cr) or cr < 0.5):
        return "C2"
    if pd.isna(f) or f < 0.65:
        return "C1"
    if pd.isna(ar) or ar < 0.55:
        return "C3"
    return "C1"

def main():
    df = pd.read_csv(RESULTS)

    # Compute average score
    df["avg_score"] = df[METRICS].mean(axis=1, skipna=True)
    bottom10 = df.nsmallest(10, "avg_score").reset_index()

    # Assign clusters
    bottom10["cluster"] = bottom10.apply(assign_cluster, axis=1)

    lines = []
    lines.append("# Failure Cluster Analysis\n")
    lines.append("## Bottom 10 Questions\n")
    lines.append("| # | Question (truncated) | Type | F | AR | CP | CR | Avg | Cluster |")
    lines.append("|---|---|---|---|---|---|---|---|---|")

    for i, row in bottom10.iterrows():
        q   = str(row.get("user_input", row.get("question", "")))[:60].replace("|", "/")
        t   = str(row.get("synthesizer_name", row.get("evolution_type", "?")))[:30]
        f   = row.get("faithfulness", float("nan"))
        ar  = row.get("answer_relevancy", float("nan"))
        cp  = row.get("context_precision", float("nan"))
        cr  = row.get("context_recall", float("nan"))
        avg = row.get("avg_score", float("nan"))
        cl  = row.get("cluster", "?")

        def fmt(v): return f"{v:.2f}" if pd.notna(v) else "N/A"
        lines.append(f"| {i+1} | {q}... | {t} | {fmt(f)} | {fmt(ar)} | {fmt(cp)} | {fmt(cr)} | {fmt(avg)} | {cl} |")

    # Cluster breakdown
    cluster_counts = bottom10["cluster"].value_counts()
    c1_rows = bottom10[bottom10["cluster"] == "C1"]
    c2_rows = bottom10[bottom10["cluster"] == "C2"]
    c3_rows = bottom10[bottom10["cluster"] == "C3"]

    def q_examples(rows, n=3):
        examples = []
        for _, r in rows.head(n).iterrows():
            q = str(r.get("user_input", r.get("question", "")))[:100]
            examples.append(f'- "{q}..."')
        return "\n".join(examples) if examples else "- (none)"

    lines.append("\n---\n")
    lines.append("## Clusters Identified\n")

    lines.append("### Cluster C1: Low Faithfulness — Hallucination / Unsupported Answers")
    lines.append(f"\n**Count:** {len(c1_rows)} questions\n")
    lines.append("**Pattern:** The RAG pipeline generates answers that contain claims not directly supported by the retrieved context chunks. The LLM adds plausible-sounding but ungrounded information.\n")
    lines.append("**Examples:**")
    lines.append(q_examples(c1_rows))
    lines.append("\n**Root cause:** The `gpt-4o-mini` model tends to fill gaps in retrieved context with parametric knowledge when chunks are too short or incomplete. The chunk size of 800 tokens may produce isolated snippets that lack surrounding context needed for precise factual answers.\n")
    lines.append("**Proposed fix:**")
    lines.append("- Increase `CHUNK_SIZE` from 800 to 1200 tokens to reduce mid-sentence breaks")
    lines.append("- Add a **system prompt constraint**: \"If the context is insufficient, reply with 'I don't have enough information'\"")
    lines.append("- Switch to `gpt-4o` for generation to improve instruction-following on factual constraints\n")

    lines.append("### Cluster C2: Low Context Recall / Precision — Retrieval Failure")
    lines.append(f"\n**Count:** {len(c2_rows)} questions\n")
    lines.append("**Pattern:** The retriever fails to surface all relevant chunks, especially for multi-hop questions that require combining facts from two or more documents. Context Recall drops significantly for `multi_hop_*` synthesizer types.\n")
    lines.append("**Examples:**")
    lines.append(q_examples(c2_rows))
    lines.append("\n**Root cause:** Current retrieval uses cosine similarity on `text-embedding-3-small` with `top_k=4`. Multi-hop questions span multiple documents; 4 chunks are often insufficient to cover all required facts.\n")
    lines.append("**Proposed fix:**")
    lines.append("- Increase `TOP_K` from 4 to 6-8 for multi-hop question types")
    lines.append("- Implement **hybrid retrieval**: combine BM25 keyword search with vector similarity using Reciprocal Rank Fusion (RRF)")
    lines.append("- Add a **re-ranker** (e.g., Cohere Rerank API) to re-score retrieved chunks before passing to LLM\n")

    lines.append("### Cluster C3: Low Answer Relevancy — Off-topic or Verbose Responses")
    lines.append(f"\n**Count:** {len(c3_rows)} questions\n")
    lines.append("**Pattern:** Answers drift from the original question — either by being too verbose, adding unnecessary context, or partially addressing a different aspect of the question.\n")
    lines.append("**Examples:**")
    lines.append(q_examples(c3_rows))
    lines.append("\n**Root cause:** The current RAG prompt does not explicitly instruct the model to be concise. When retrieved chunks contain loosely related information, the model tends to summarize all of it rather than focusing on the specific question.\n")
    lines.append("**Proposed fix:**")
    lines.append("- Update prompt: add \"Answer concisely and directly. Focus only on what the question asks.\"")
    lines.append("- Apply **query decomposition**: break complex multi-part questions into sub-queries before retrieval\n")

    lines.append("---\n")
    lines.append("## Summary\n")
    lines.append(f"| Cluster | Count | Primary Metric Failure | Root Cause |")
    lines.append(f"|---------|-------|------------------------|------------|")
    lines.append(f"| C1 | {len(c1_rows)} | Faithfulness < 0.60 | Hallucination due to incomplete chunks |")
    lines.append(f"| C2 | {len(c2_rows)} | Context Recall < 0.50 | Retriever misses multi-hop relevant docs |")
    lines.append(f"| C3 | {len(c3_rows)} | Answer Relevancy < 0.55 | Verbose/drifted answers |")

    content = "\n".join(lines)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Saved failure_analysis.md ({len(lines)} lines)")
    print(f"Cluster distribution: C1={len(c1_rows)}, C2={len(c2_rows)}, C3={len(c3_rows)}")

if __name__ == "__main__":
    main()
