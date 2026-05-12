"""Crawl Wikipedia articles about AI/ML topics via Wikipedia REST API."""
# encoding: utf-8

import sys
import os
import re
import time
import requests

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding="utf-8")

TOPICS = [
    "Large language model",
    "Retrieval-augmented generation",
    "Transformer (deep learning architecture)",
    "Prompt engineering",
    "Hallucination (artificial intelligence)",
    "Vector database",
    "Fine-tuning (deep learning)",
    "AI safety",
    "Reinforcement learning from human feedback",
    "Sentence embedding",
    "Named-entity recognition",
    "Evaluation of language models",
]

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")
os.makedirs(DOCS_DIR, exist_ok=True)

# Clean up old placeholder files
for f in os.listdir(DOCS_DIR):
    if f.endswith(".md"):
        os.remove(os.path.join(DOCS_DIR, f))
        print(f"Removed: {f}")

API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "lab24-rag-corpus/1.0 (educational project)"}

def fetch_wikipedia(title: str, max_chars: int = 15000) -> tuple[str, str]:
    params = {
        "action": "query",
        "prop": "extracts",
        "titles": title,
        "explaintext": True,
        "exsectionformat": "plain",
        "redirects": True,
        "format": "json",
    }
    resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    pages = resp.json()["query"]["pages"]
    page = next(iter(pages.values()))
    real_title = page.get("title", title)
    extract = page.get("extract", "")
    # Remove == References == and below
    extract = re.split(r"\n==\s*(References|See also|Notes|External links)", extract)[0]
    extract = extract[:max_chars].strip()
    return real_title, extract


total_chars = 0
saved = 0

for i, topic in enumerate(TOPICS, 1):
    print(f"[{i}/{len(TOPICS)}] {topic} ...", end=" ", flush=True)
    try:
        real_title, content = fetch_wikipedia(topic)
        if len(content) < 500:
            print("SKIP (too short)")
            continue

        safe_name = re.sub(r"[^\w\s-]", "", real_title).strip().replace(" ", "_").lower()
        filename = f"{i:02d}_{safe_name}.md"
        filepath = os.path.join(DOCS_DIR, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {real_title}\n\n")
            f.write(content)

        chars = len(content)
        total_chars += chars
        saved += 1
        print(f"OK  {chars:,} chars (~{chars/2000:.1f} pages)  ->  {filename}")
        time.sleep(0.3)  # be polite to Wikipedia API

    except Exception as e:
        print(f"ERROR: {e}")

print(f"\nDone: {saved} files, ~{total_chars/2000:.0f} pages total")
