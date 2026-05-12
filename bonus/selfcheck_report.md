# SelfCheckGPT Hallucination Report

## Method
- Generated N=5 independent samples per question (temperature=0.7, gpt-4o-mini)
- Split primary answer into sentences
- Each sentence verified for consistency across N-1 reference samples
- SelfCheck score = average sentence consistency (0=hallucinated, 1=consistent)
- Threshold: < 0.5 flagged as potential hallucination

## Summary

| Metric | Value |
|--------|-------|
| Questions evaluated | 15 |
| Average SelfCheck score | 0.930 |
| Flagged as hallucinations | 0 (0.0%) |
| Latency P95 | 36219ms |

## Flagged Questions (score < 0.5)

| Question | SelfCheck Score |
|----------|----------------|
| None — all questions passed | — |


## Score Distribution

| Range | Count |
|-------|-------|
| 0.0 – 0.3 (high hallucination risk) | 0 |
| 0.3 – 0.5 (moderate risk) | 0 |
| 0.5 – 0.7 (low risk) | 0 |
| 0.7 – 1.0 (consistent) | 15 |

## Interpretation
SelfCheckGPT provides a training-free hallucination detector. Questions with low scores
tend to require precise numerical facts or specific dates not well represented in the corpus.
These correspond to Cluster C1 (hallucination) identified in Phase A failure analysis.
