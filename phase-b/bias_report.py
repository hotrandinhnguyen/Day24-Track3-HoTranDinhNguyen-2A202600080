# encoding: utf-8
"""
Task B.4 — Bias Observations Report
Quantifies position bias and length bias, generates judge_bias_report.md
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIRWISE = os.path.join(os.path.dirname(__file__), "pairwise_results.csv")
REPORT   = os.path.join(os.path.dirname(__file__), "judge_bias_report.md")
CHART    = os.path.join(os.path.dirname(__file__), "bias_chart.png")


def main():
    df = pd.read_csv(PAIRWISE)

    # ── Bias 1: Position bias ─────────────────────────────────────────────────
    total = len(df)
    a_wins_first = (df["run1_winner"] == "A").sum()
    b_wins_first = (df["run1_winner"] == "B").sum()
    pos_bias_pct = a_wins_first / total

    # ── Bias 2: Length bias ───────────────────────────────────────────────────
    df["len_a"] = df["answer_a"].str.len()
    df["len_b"] = df["answer_b"].str.len()
    df["len_diff"] = df["len_b"] - df["len_a"]

    b_wins_when_longer = ((df["winner_after_swap"] == "B") & (df["len_diff"] > 0)).sum()
    b_total_longer     = (df["len_diff"] > 0).sum()
    length_bias_pct    = b_wins_when_longer / b_total_longer if b_total_longer > 0 else 0.0

    # ── Chart ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Position bias bar
    axes[0].bar(["A wins (first)", "B wins (first)", "Tie (first)"],
                [(df["run1_winner"] == "A").sum(),
                 (df["run1_winner"] == "B").sum(),
                 (df["run1_winner"] == "tie").sum()],
                color=["#4c8bf5", "#ea4335", "#fbbc04"])
    axes[0].axhline(total / 2, color="gray", linestyle="--", label=f"Expected 50% ({total//2})")
    axes[0].set_title("Position Bias (Run 1 winners)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    # Length bias scatter
    axes[1].scatter(df["len_diff"], (df["winner_after_swap"] == "B").astype(int),
                    alpha=0.5, color="#4c8bf5")
    axes[1].set_xlabel("Length diff (B - A chars)")
    axes[1].set_ylabel("B wins (1=yes)")
    axes[1].set_title("Length Bias")

    plt.tight_layout()
    plt.savefig(CHART, dpi=120)
    plt.close()

    # ── Report ────────────────────────────────────────────────────────────────
    pos_bias_flag = pos_bias_pct > 0.55 or pos_bias_pct < 0.45
    length_bias_flag = length_bias_pct > 0.60

    lines = [
        "# LLM Judge Bias Observations Report\n",
        "## Bias 1: Position Bias\n",
        "Position bias occurs when the judge systematically favors the answer placed first (Answer A).",
        "",
        "**Analysis:**",
        f"- Total pairs evaluated: {total}",
        f"- A wins when listed first: {a_wins_first}/{total} = {pos_bias_pct:.1%}",
        f"- B wins when listed first: {b_wins_first}/{total} = {b_wins_first/total:.1%}",
        f"- Expected (no bias): ~50%",
        f"- **Verdict:** {'Position bias DETECTED' if pos_bias_flag else 'No significant position bias'} "
          f"({'>' if pos_bias_pct > 0.55 else '<'} 55% threshold)",
        "",
        "**Mitigation applied:** Swap-and-average technique — each pair is evaluated twice with reversed order. "
        "Only consistent winners are declared; disagreements become ties. "
        f"This reduced positional influence: final winner distribution is "
        f"A={( df['winner_after_swap']=='A').sum()}, B={(df['winner_after_swap']=='B').sum()}, "
        f"tie={(df['winner_after_swap']=='tie').sum()}.",
        "",
        "## Bias 2: Length Bias\n",
        "Length bias occurs when longer answers are systematically preferred regardless of quality.",
        "",
        "**Analysis:**",
        f"- Pairs where B answer is longer: {b_total_longer}/{total}",
        f"- B wins when B is longer: {b_wins_when_longer}/{b_total_longer} = {length_bias_pct:.1%}",
        f"- Expected (no bias): ~50%",
        f"- **Verdict:** {'Length bias DETECTED' if length_bias_flag else 'No significant length bias'} "
          f"({'>' if length_bias_pct > 0.60 else '<='} 60% threshold)",
        "",
        "**Root cause:** LLMs often associate longer, more detailed responses with higher quality. "
        "This can lead to preference for verbose answers even when conciseness is valued.",
        "",
        "## Summary & Mitigation Strategy\n",
        "| Bias | Detected | Magnitude | Mitigation |",
        "|------|----------|-----------|------------|",
        f"| Position | {'Yes' if pos_bias_flag else 'No'} | {pos_bias_pct:.0%} A-first wins | Swap-and-average (applied) |",
        f"| Length   | {'Yes' if length_bias_flag else 'No'} | {length_bias_pct:.0%} longer-wins rate | Add conciseness rubric dimension |",
        "",
        "**Additional mitigations to apply in production:**",
        "1. Use multiple judge models (cross-judge protocol) and aggregate scores",
        "2. Include conciseness as an explicit scoring dimension in the rubric",
        "3. Truncate answers to equal length before comparison when testing for quality alone",
        "4. Use calibrated human labels to detect and correct systematic biases",
        "",
        f"![Bias Chart](bias_chart.png)",
    ]

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved: {REPORT}")
    print(f"Saved: {CHART}")
    print(f"\nPosition bias: {pos_bias_pct:.1%} (flag={pos_bias_flag})")
    print(f"Length bias:   {length_bias_pct:.1%} (flag={length_bias_flag})")


if __name__ == "__main__":
    main()
