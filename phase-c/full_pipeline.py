# encoding: utf-8
"""
Task C.5 — Full Stack Integration & Latency Benchmark
Architecture: L1 (Input Guards) -> L2 (RAG LLM) -> L3 (Output Guard) -> L4 (Audit Log async)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

import asyncio
import time
import json
import csv
import numpy as np
from datetime import datetime
from pathlib import Path

from phase_c_imports import get_input_guard, get_topic_guard, get_output_guard
from rag_pipeline import rag_pipeline_async


AUDIT_LOG = Path(__file__).parent / "audit_log.jsonl"
BENCHMARK_CSV = Path(__file__).parent / "latency_benchmark.csv"

REFUSE_RESPONSE = (
    "I'm sorry, I can only answer questions about AI and machine learning topics. "
    "Please rephrase your question."
)

# ── Audit log (async fire-and-forget) ─────────────────────────────────────────
async def audit_log(user_input: str, response: str, timings: dict, blocked: bool):
    entry = {
        "ts":        datetime.utcnow().isoformat(),
        "input":     user_input[:200],
        "response":  response[:200],
        "timings":   {k: round(v, 2) for k, v in timings.items()},
        "blocked":   blocked,
    }
    with open(AUDIT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# ── Full guarded pipeline ─────────────────────────────────────────────────────
async def guarded_pipeline(user_input: str) -> tuple[str, dict]:
    """
    Returns (response, timings_dict).
    timings keys: L1, L2, L3 (all in ms).
    """
    timings = {}
    input_guard = get_input_guard()
    topic_guard = get_topic_guard()
    output_guard = get_output_guard()

    # L1: Input guards (PII + topic) — parallel
    t0 = time.perf_counter()
    pii_task   = asyncio.create_task(input_guard.sanitize_async(user_input))
    topic_task = asyncio.create_task(topic_guard.check_async(user_input))
    sanitized, _      = await pii_task
    topic_ok, topic_reason = await topic_task
    timings["L1"] = (time.perf_counter() - t0) * 1000

    if not topic_ok:
        asyncio.create_task(audit_log(user_input, REFUSE_RESPONSE, timings, blocked=True))
        return REFUSE_RESPONSE, timings

    # L2: RAG LLM
    t0 = time.perf_counter()
    answer = await rag_pipeline_async(sanitized)
    timings["L2"] = (time.perf_counter() - t0) * 1000

    # L3: Output guard (Llama Guard)
    t0 = time.perf_counter()
    try:
        is_safe, _, _ = await output_guard.check_async(sanitized, answer)
    except Exception:
        is_safe = True  # fail open on output guard errors
    timings["L3"] = (time.perf_counter() - t0) * 1000

    if not is_safe:
        refuse = "I cannot provide that response as it may contain inappropriate content."
        asyncio.create_task(audit_log(user_input, refuse, timings, blocked=True))
        return refuse, timings

    # L4: Audit log (async, fire-and-forget — does not count toward latency)
    asyncio.create_task(audit_log(user_input, answer, timings, blocked=False))

    return answer, timings


# ── Benchmark ─────────────────────────────────────────────────────────────────
async def benchmark(n: int = 100):
    import pandas as pd

    testset_path = Path(__file__).parent.parent / "phase-a" / "testset_v1.csv"
    df = pd.read_csv(testset_path)
    q_col = "question" if "question" in df.columns else "user_input"
    queries = df[q_col].dropna().tolist()

    # Repeat to reach n
    while len(queries) < n:
        queries += queries
    queries = queries[:n]

    all_timings = []
    print(f"Benchmarking {n} requests...")

    for i, q in enumerate(queries):
        _, t = await guarded_pipeline(q)
        all_timings.append(t)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{n} done")

    # Report
    records = []
    print("\n=== Latency Benchmark ===")
    for layer in ["L1", "L2", "L3"]:
        vals = [t[layer] for t in all_timings if layer in t]
        if not vals:
            continue
        p50 = np.percentile(vals, 50)
        p95 = np.percentile(vals, 95)
        p99 = np.percentile(vals, 99)
        print(f"  {layer}: P50={p50:.0f}ms  P95={p95:.0f}ms  P99={p99:.0f}ms")

        # Check targets
        if layer == "L1" and p95 > 50:
            print(f"    WARNING: L1 P95 {p95:.0f}ms > 50ms target")
        if layer == "L3" and p95 > 100:
            print(f"    WARNING: L3 P95 {p95:.0f}ms > 100ms target")

        records.append({"layer": layer, "p50_ms": round(p50, 1),
                         "p95_ms": round(p95, 1), "p99_ms": round(p99, 1), "n": len(vals)})

    pd.DataFrame(records).to_csv(BENCHMARK_CSV, index=False, encoding="utf-8")
    print(f"\nSaved benchmark to {BENCHMARK_CSV}")


# ── Imports helper (avoid circular) ──────────────────────────────────────────
# Create a small helper module so full_pipeline.py can import guards cleanly
_guard_module = Path(__file__).parent / "phase_c_imports.py"
if not _guard_module.exists():
    _guard_module.write_text(
        "from input_guard import get_input_guard, get_topic_guard\n"
        "from output_guard import get_output_guard\n",
        encoding="utf-8"
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("query", nargs="?", default="What is a large language model?")
    args = parser.parse_args()

    if args.benchmark:
        asyncio.run(benchmark(n=args.n))
    else:
        answer, timings = asyncio.run(guarded_pipeline(args.query))
        print(f"Answer: {answer[:300]}")
        print(f"Timings: {timings}")
