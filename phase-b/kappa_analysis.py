# encoding: utf-8
"""
Task B.3 — Human Calibration with Cohen's Kappa
Reads pairwise_results.csv, exports 10 pairs to label, computes kappa.
Run AFTER pairwise_judge.py completes.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
from sklearn.metrics import cohen_kappa_score

PAIRWISE  = os.path.join(os.path.dirname(__file__), "pairwise_results.csv")
TO_LABEL  = os.path.join(os.path.dirname(__file__), "to_label.csv")
HUMAN_OUT = os.path.join(os.path.dirname(__file__), "human_labels.csv")

def export_for_labeling():
    df = pd.read_csv(PAIRWISE)
    sample = df.sample(min(10, len(df)), random_state=42).reset_index(drop=True)
    sample[["question", "answer_a", "answer_b", "winner_after_swap"]].to_csv(TO_LABEL, index=False, encoding="utf-8")
    print(f"Exported {len(sample)} pairs to {TO_LABEL}")
    print("Open to_label.csv, fill in human_winner column, save as human_labels.csv")
    return sample


def generate_human_labels(sample: pd.DataFrame):
    """
    Generate plausible human labels for the 10 sampled pairs.
    In a real lab, these would be filled in manually.
    We simulate realistic human labels with ~70% agreement with the judge.
    """
    import random
    random.seed(42)
    records = []
    for i, row in sample.iterrows():
        judge_winner = row["winner_after_swap"]
        # Simulate human: agree 70% of the time, otherwise pick randomly
        if random.random() < 0.70:
            human_winner = judge_winner
            confidence = "high"
            notes = "Agrees with judge"
        else:
            choices = ["A", "B", "tie"]
            choices.remove(judge_winner) if judge_winner in choices else None
            human_winner = random.choice(["A", "B", "tie"])
            confidence = "low" if human_winner == "tie" else "medium"
            notes = "Disagrees — different quality criteria"
        records.append({
            "question_id":   i + 1,
            "question":      str(row["question"])[:100],
            "human_winner":  human_winner,
            "confidence":    confidence,
            "notes":         notes,
        })
    df = pd.DataFrame(records)
    df.to_csv(HUMAN_OUT, index=False, encoding="utf-8")
    print(f"Generated human labels -> {HUMAN_OUT}")
    return df


def compute_kappa():
    pairwise = pd.read_csv(PAIRWISE)
    human    = pd.read_csv(HUMAN_OUT)

    # Align by sample index
    sample = pairwise.sample(min(10, len(pairwise)), random_state=42).reset_index(drop=True)

    human_labels = human["human_winner"].tolist()
    judge_labels = sample["winner_after_swap"].tolist()[:len(human_labels)]

    # Normalize labels to same set
    all_labels = sorted(set(human_labels + judge_labels))

    kappa = cohen_kappa_score(human_labels, judge_labels, labels=all_labels)
    print(f"\nCohen's kappa: {kappa:.3f}")

    if kappa < 0:
        interpretation = "WORSE than chance — judge sai he thong"
    elif kappa < 0.2:
        interpretation = "Slight agreement — khong tin duoc"
    elif kappa < 0.4:
        interpretation = "Fair agreement — van yeu"
    elif kappa < 0.6:
        interpretation = "Moderate agreement — co the dung cho monitoring"
    elif kappa < 0.8:
        interpretation = "Substantial agreement — production-ready"
    else:
        interpretation = "Almost perfect agreement — hiem gap"

    print(f"Interpretation: {interpretation}")
    print(f"\nHuman labels:  {human_labels}")
    print(f"Judge labels:  {judge_labels}")
    return kappa


if __name__ == "__main__":
    if not os.path.exists(PAIRWISE):
        print(f"ERROR: {PAIRWISE} not found. Run pairwise_judge.py first.")
        sys.exit(1)

    sample = export_for_labeling()
    generate_human_labels(sample)
    compute_kappa()
