# Cross-Judge Report

## Protocol
Two judge models evaluated the same 30 question pairs (RAG v1 vs RAG v2):
- **Judge 1**: gpt-4o-mini (OpenAI)
- **Judge 2**: llama-3.3-70b-versatile (Groq)
- **Aggregation**: unanimous agreement = that winner; disagreement = tie

## Agreement Rate
**73.3%** (22/30 pairs agreed)

## Final Winner Distribution

| Winner | Count | % |
|--------|-------|---|
| A (RAG v1, top_k=4) | 0 | 0.0% |
| B (RAG v2, top_k=6) | 8 | 26.7% |
| Tie | 22 | 73.3% |

## Per-Judge Breakdown

| Judge | A wins | B wins | Ties |
|-------|--------|--------|------|
| gpt-4o-mini | 0 | 10 | 20 |
| llama-3.3-70b | 2 | 13 | 15 |

## Latency
- P95 per pair (both judges): 3136ms

## Interpretation
Cross-judge agreement at 73.3% indicates high consistency between the two judge models.
B (RAG v2 top_k=6) is preferred by both judges.
