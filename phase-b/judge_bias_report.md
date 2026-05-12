# LLM Judge Bias Observations Report

## Bias 1: Position Bias

Position bias occurs when the judge systematically favors the answer placed first (Answer A).

**Analysis:**
- Total pairs evaluated: 30
- A wins when listed first: 1/30 = 3.3%
- B wins when listed first: 10/30 = 33.3%
- Expected (no bias): ~50%
- **Verdict:** Position bias DETECTED (< 55% threshold)

**Mitigation applied:** Swap-and-average technique — each pair is evaluated twice with reversed order. Only consistent winners are declared; disagreements become ties. This reduced positional influence: final winner distribution is A=0, B=6, tie=24.

## Bias 2: Length Bias

Length bias occurs when longer answers are systematically preferred regardless of quality.

**Analysis:**
- Pairs where B answer is longer: 9/30
- B wins when B is longer: 4/9 = 44.4%
- Expected (no bias): ~50%
- **Verdict:** No significant length bias (<= 60% threshold)

**Root cause:** LLMs often associate longer, more detailed responses with higher quality. This can lead to preference for verbose answers even when conciseness is valued.

## Summary & Mitigation Strategy

| Bias | Detected | Magnitude | Mitigation |
|------|----------|-----------|------------|
| Position | Yes | 3% A-first wins | Swap-and-average (applied) |
| Length   | No | 44% longer-wins rate | Add conciseness rubric dimension |

**Additional mitigations to apply in production:**
1. Use multiple judge models (cross-judge protocol) and aggregate scores
2. Include conciseness as an explicit scoring dimension in the rubric
3. Truncate answers to equal length before comparison when testing for quality alone
4. Use calibrated human labels to detect and correct systematic biases

![Bias Chart](bias_chart.png)