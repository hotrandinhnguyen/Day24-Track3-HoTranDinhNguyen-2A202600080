# encoding: utf-8
"""
CI/CD eval gate script — exits with code 1 if any metric is below threshold.
Usage: python scripts/run_eval.py --faithfulness 0.70 --answer_relevancy 0.65 ...
"""

import sys, os, json, argparse

SUMMARY = os.path.join(os.path.dirname(__file__), "..", "phase-a", "ragas_summary.json")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--faithfulness",      type=float, default=0.70)
    parser.add_argument("--answer_relevancy",  type=float, default=0.65)
    parser.add_argument("--context_precision", type=float, default=0.55)
    parser.add_argument("--context_recall",    type=float, default=0.60)
    args = parser.parse_args()

    thresholds = {
        "faithfulness":      args.faithfulness,
        "answer_relevancy":  args.answer_relevancy,
        "context_precision": args.context_precision,
        "context_recall":    args.context_recall,
    }

    if not os.path.exists(SUMMARY):
        # Run eval first if summary not present
        import subprocess
        subprocess.run([sys.executable, "phase-a/run_ragas.py"], check=True)

    with open(SUMMARY, encoding="utf-8") as f:
        summary = json.load(f)

    print("=== RAGAS Eval Gate ===")
    failed = []
    for metric, threshold in thresholds.items():
        score = summary.get(metric, 0.0)
        status = "PASS" if score >= threshold else "FAIL"
        print(f"  {metric:<22} score={score:.4f}  threshold={threshold:.2f}  [{status}]")
        if score < threshold:
            failed.append(metric)

    if failed:
        print(f"\nEval gate FAILED for: {', '.join(failed)}")
        sys.exit(1)
    else:
        print("\nAll metrics passed eval gate.")
        sys.exit(0)

if __name__ == "__main__":
    main()
