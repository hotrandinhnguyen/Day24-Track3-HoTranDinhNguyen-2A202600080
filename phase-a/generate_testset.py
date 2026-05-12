# encoding: utf-8
"""
Task A.1 — Synthetic Test Set Generation (RAGAS 0.2.x API)
Generates 50 questions from the docs/ corpus.
Distribution: 50% single-hop, 25% multi-hop specific, 25% multi-hop abstract
Output: phase-a/testset_v1.csv
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers import (
    SingleHopSpecificQuerySynthesizer,
    MultiHopSpecificQuerySynthesizer,
    MultiHopAbstractQuerySynthesizer,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from rag_pipeline import get_documents
import pandas as pd

OUTPUT = os.path.join(os.path.dirname(__file__), "testset_v1.csv")

def main():
    print("Loading documents...")
    documents = get_documents()
    print(f"Loaded {len(documents)} documents")

    print("Setting up TestsetGenerator (RAGAS 0.2.x)...")
    generator = TestsetGenerator.from_langchain(
        llm=ChatOpenAI(model="gpt-4o-mini", temperature=0.3),
        embedding_model=OpenAIEmbeddings(model="text-embedding-3-small"),
    )

    # Query distribution: (synthesizer_class, weight)
    query_distribution = [
        (SingleHopSpecificQuerySynthesizer(llm=generator.llm), 0.5),
        (MultiHopSpecificQuerySynthesizer(llm=generator.llm), 0.25),
        (MultiHopAbstractQuerySynthesizer(llm=generator.llm), 0.25),
    ]

    print("Generating test set (50 questions — this takes ~5-10 min)...")
    testset = generator.generate_with_langchain_docs(
        documents=documents,
        testset_size=50,
        query_distribution=query_distribution,
        raise_exceptions=False,
    )

    df = testset.to_pandas()
    print(f"\nRaw columns: {df.columns.tolist()}")

    # Normalize column names for RAGAS evaluate() compatibility
    rename_map = {}
    if "user_input" in df.columns and "question" not in df.columns:
        rename_map["user_input"] = "question"
    if "reference" in df.columns and "ground_truth" not in df.columns:
        rename_map["reference"] = "ground_truth"
    if "reference_contexts" in df.columns and "contexts" not in df.columns:
        rename_map["reference_contexts"] = "contexts"
    if "synthesizer_name" in df.columns and "evolution_type" not in df.columns:
        rename_map["synthesizer_name"] = "evolution_type"
    if rename_map:
        df = df.rename(columns=rename_map)
        print(f"Renamed columns: {rename_map}")

    df.to_csv(OUTPUT, index=False, encoding="utf-8")
    print(f"\nSaved {len(df)} rows to {OUTPUT}")

    # Distribution check
    if "evolution_type" in df.columns:
        print("\nDistribution:")
        print(df["evolution_type"].value_counts().to_string())

    # Required columns check
    required = ["question", "ground_truth", "contexts", "evolution_type"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"\nWARNING: Missing columns: {missing}")
    else:
        print("\nAll required columns present.")

    print("\nPreview (first 3 questions):")
    for i, row in df.head(3).iterrows():
        q = str(row.get("question", ""))[:120]
        t = str(row.get("evolution_type", "?"))
        print(f"  [{i}] [{t}] {q}...")


if __name__ == "__main__":
    main()
