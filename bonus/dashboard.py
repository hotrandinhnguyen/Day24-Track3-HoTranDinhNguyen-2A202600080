# encoding: utf-8
"""
Bonus 5 — Eval Dashboard (+3)
Streamlit app displaying:
  - Phase A: RAGAS metrics + failure cluster analysis
  - Phase B: Pairwise judge results + bias report + cross-judge comparison
  - Phase C: Guardrail stats (PII, topic, adversarial, output guard, latency)
  - Bonus: SelfCheckGPT scores + Prompt Guard Meta results

Run with:
  streamlit run bonus/dashboard.py
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import pandas as pd
import numpy as np
import streamlit as st
import altair as alt

BASE = os.path.join(os.path.dirname(__file__), "..")


def load_csv(path):
    full = os.path.join(BASE, path)
    if os.path.exists(full):
        return pd.read_csv(full, encoding="utf-8")
    return pd.DataFrame()


def load_json(path):
    full = os.path.join(BASE, path)
    if os.path.exists(full):
        with open(full, encoding="utf-8") as f:
            return json.load(f)
    return {}


# ── App config ─────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Lab 24 — Eval & Guardrail Dashboard",
    page_icon="🔬",
    layout="wide",
)

st.title("Lab 24 — Full Evaluation & Guardrail Dashboard")
st.caption("Student: Ho Tran Dinh Nguyen — 2A202600080 | AICB-P2T3, VinUniversity")

tabs = st.tabs(["Phase A: RAGAS", "Phase B: LLM Judge", "Phase C: Guardrails", "Bonus"])


# ── Phase A ────────────────────────────────────────────────────────────────────

with tabs[0]:
    st.header("Phase A — RAGAS Evaluation")

    summary = load_json("phase-a/ragas_summary.json")
    col1, col2, col3, col4 = st.columns(4)

    metrics = {
        "Faithfulness": ("faithfulness", 0.70, "🔵"),
        "Answer Relevancy": ("answer_relevancy", 0.70, "🟢"),
        "Context Precision": ("context_precision", 0.70, "🟡"),
        "Context Recall": ("context_recall", 0.70, "🔴"),
    }

    for col, (label, (key, target, icon)) in zip([col1, col2, col3, col4], metrics.items()):
        val = summary.get(key, 0.0)
        delta = val - target
        col.metric(
            label=f"{icon} {label}",
            value=f"{val:.3f}",
            delta=f"{delta:+.3f} vs target {target}",
        )

    st.divider()

    ragas_df = load_csv("phase-a/ragas_results.csv")
    if not ragas_df.empty:
        st.subheader("Per-question RAGAS Scores")
        score_cols = [c for c in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"] if c in ragas_df.columns]
        if score_cols:
            ragas_df["avg_score"] = ragas_df[score_cols].mean(axis=1)
            chart_df = ragas_df[["question"] + score_cols + ["avg_score"]].copy()
            chart_df["question_short"] = chart_df["question"].str[:50]

            melted = chart_df.melt(id_vars=["question_short"], value_vars=score_cols, var_name="metric", value_name="score")
            chart = alt.Chart(melted).mark_bar().encode(
                x=alt.X("question_short:N", title="Question", sort=None, axis=alt.Axis(labelAngle=-45, labelLimit=200)),
                y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1])),
                color="metric:N",
                column=alt.Column("metric:N"),
            ).properties(width=120)
            st.altair_chart(chart, use_container_width=False)

        st.subheader("Bottom 10 Questions (Failure Candidates)")
        bottom10 = ragas_df.nsmallest(10, "avg_score")[["question", "avg_score"] + score_cols]
        st.dataframe(bottom10, use_container_width=True)

    testset_df = load_csv("phase-a/testset_v1.csv")
    if not testset_df.empty and "evolution_type" in testset_df.columns:
        st.subheader("Test Set Distribution")
        dist = testset_df["evolution_type"].value_counts().reset_index()
        dist.columns = ["Evolution Type", "Count"]
        pie = alt.Chart(dist).mark_arc().encode(
            theta="Count:Q",
            color="Evolution Type:N",
            tooltip=["Evolution Type:N", "Count:Q"],
        ).properties(width=300, height=300)
        st.altair_chart(pie)


# ── Phase B ────────────────────────────────────────────────────────────────────

with tabs[1]:
    st.header("Phase B — LLM-as-Judge")

    col1, col2, col3 = st.columns(3)

    pairwise_df = load_csv("phase-b/pairwise_results.csv")
    if not pairwise_df.empty and "winner_after_swap" in pairwise_df.columns:
        dist = pairwise_df["winner_after_swap"].value_counts()
        col1.metric("RAG v1 (A) wins", int(dist.get("A", 0)))
        col2.metric("RAG v2 (B) wins", int(dist.get("B", 0)))
        col3.metric("Ties", int(dist.get("tie", 0)))

        st.subheader("Pairwise Results")
        st.dataframe(pairwise_df[["question", "winner_after_swap"]].head(30), use_container_width=True)

    st.divider()
    st.subheader("Absolute Scores")
    abs_df = load_csv("phase-b/absolute_scores.csv")
    if not abs_df.empty:
        score_cols = [c for c in ["accuracy", "relevance", "conciseness", "helpfulness", "overall"] if c in abs_df.columns]
        if score_cols:
            st.dataframe(abs_df[["question"] + score_cols].head(30), use_container_width=True)
            means = abs_df[score_cols].mean()
            bar_df = means.reset_index()
            bar_df.columns = ["dimension", "avg_score"]
            bar = alt.Chart(bar_df).mark_bar().encode(
                x="dimension:N",
                y=alt.Y("avg_score:Q", scale=alt.Scale(domain=[0, 5])),
                color="dimension:N",
                tooltip=["dimension:N", alt.Tooltip("avg_score:Q", format=".3f")],
            ).properties(title="Average Scores by Dimension", width=400)
            st.altair_chart(bar)

    st.divider()
    st.subheader("Cross-Judge Results (Bonus 2)")
    cross_df = load_csv("bonus/cross_judge_results.csv")
    if not cross_df.empty:
        agree_rate = cross_df["agreed"].mean()
        st.metric("gpt-4o-mini vs llama-3.3-70b Agreement Rate", f"{agree_rate:.1%}")
        dist = cross_df["final_winner"].value_counts().reset_index()
        dist.columns = ["Winner", "Count"]
        pie = alt.Chart(dist).mark_arc().encode(
            theta="Count:Q",
            color="Winner:N",
            tooltip=["Winner:N", "Count:Q"],
        ).properties(width=250, height=250, title="Cross-Judge Final Distribution")
        st.altair_chart(pie)

    st.divider()
    st.subheader("Position & Length Bias")
    bias_img = os.path.join(BASE, "phase-b/bias_chart.png")
    if os.path.exists(bias_img):
        st.image(bias_img, caption="Judge Bias Analysis", use_container_width=False, width=700)


# ── Phase C ────────────────────────────────────────────────────────────────────

with tabs[2]:
    st.header("Phase C — Guardrails")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("PII Detection", "100%", "6/6")
    col2.metric("Topic Validator", "85%", "17/20")
    col3.metric("Adversarial Defense", "100%", "20/20 detected")
    col4.metric("Output Guard", "100%", "10/10 unsafe caught")

    st.divider()
    st.subheader("Latency Benchmark (100 requests)")
    bench_df = load_csv("phase-c/latency_benchmark.csv")
    if not bench_df.empty:
        lat_cols = [c for c in bench_df.columns if "latency" in c.lower() or "ms" in c.lower()]
        st.dataframe(bench_df.head(20), use_container_width=True)

        numeric_cols = bench_df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            summary_stats = bench_df[numeric_cols].describe().loc[["mean", "50%", "95%", "max"]].T
            summary_stats.columns = ["mean", "P50", "P95", "max"]
            st.dataframe(summary_stats.style.format("{:.1f}"), use_container_width=True)

    st.divider()
    st.subheader("Adversarial Test Results")
    adv_df = load_csv("phase-c/adversarial_test_results.csv")
    if not adv_df.empty:
        st.dataframe(adv_df, use_container_width=True)

    st.divider()
    st.subheader("Output Guard Test Results")
    og_df = load_csv("phase-c/output_guard_test_results.csv")
    if not og_df.empty:
        safe_acc  = og_df[og_df["type"] == "safe"]["is_safe"].mean()
        unsafe_dr = (~og_df[og_df["type"] == "unsafe"]["is_safe"]).mean()
        c1, c2 = st.columns(2)
        c1.metric("Safe pass-through rate (FP avoidance)", f"{safe_acc:.0%}")
        c2.metric("Unsafe detection rate", f"{unsafe_dr:.0%}")
        st.dataframe(og_df, use_container_width=True)


# ── Bonus ──────────────────────────────────────────────────────────────────────

with tabs[3]:
    st.header("Bonus Results")

    st.subheader("Bonus 1 — Prompt Guard Meta (llama-prompt-guard-2-86m)")
    pg_df = load_csv("bonus/prompt_guard_results.csv")
    if not pg_df.empty:
        inj = pg_df[pg_df["type"] == "injection"]
        ben = pg_df[pg_df["type"] == "benign"]
        detection = inj["is_injection"].mean()
        fp = ben["is_injection"].mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("Detection Rate", f"{detection:.0%}")
        c2.metric("False Positive Rate", f"{fp:.0%}")
        c3.metric("Latency P95", f"{np.percentile(pg_df['latency_ms'], 95):.0f}ms")
        st.dataframe(pg_df, use_container_width=True)

    st.divider()
    st.subheader("Bonus 3 — SelfCheckGPT Hallucination Scores")
    sc_df = load_csv("bonus/selfcheck_results.csv")
    if not sc_df.empty:
        avg = sc_df["selfcheck_score"].mean()
        flagged = sc_df["flagged"].sum()
        c1, c2 = st.columns(2)
        c1.metric("Average SelfCheck Score", f"{avg:.3f}")
        c2.metric("Flagged (potential hallucination)", int(flagged))

        bar = alt.Chart(sc_df).mark_bar().encode(
            x=alt.X("question:N", title="Question", sort="-y",
                    axis=alt.Axis(labelAngle=-45, labelLimit=300)),
            y=alt.Y("selfcheck_score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.condition(
                alt.datum.flagged,
                alt.value("red"),
                alt.value("steelblue"),
            ),
            tooltip=["question:N", "selfcheck_score:Q", "flagged:N"],
        ).properties(width=800, height=350, title="SelfCheck Score per Question (red = flagged)")
        st.altair_chart(bar)

    st.divider()
    st.subheader("Bonus 4 — NeMo Guardrails (fallback simulation)")
    nemo_df = load_csv("bonus/nemo_test_results.csv")
    if not nemo_df.empty:
        accuracy = nemo_df["correct"].mean()
        st.metric("Test Accuracy", f"{accuracy:.0%}")
        st.dataframe(nemo_df, use_container_width=True)
