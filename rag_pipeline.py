# encoding: utf-8
"""
RAG Pipeline for Lab 24.
- Loads docs from ./docs/
- Chunks + embeds with OpenAI
- Stores in FAISS
- Exposes sync and async interfaces used by Phase A, B, C
"""

import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ── Config ─────────────────────────────────────────────────────────────────────
DOCS_DIR = Path(__file__).parent / "docs"
INDEX_DIR = Path(__file__).parent / "faiss_index"
EMBED_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4

RAG_PROMPT = PromptTemplate.from_template(
    "You are a helpful AI assistant. Answer the question based ONLY on the "
    "provided context. If the context does not contain enough information, say "
    "'I don't have enough information to answer this question.'\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

# ── Module-level singletons (lazy init) ────────────────────────────────────────
_vectorstore = None
_qa_chain = None


def _build_index() -> FAISS:
    """Load docs, chunk, embed, return FAISS index."""
    print("Loading documents...")
    loader = DirectoryLoader(
        str(DOCS_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} documents")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    print("Building FAISS index (this may take ~1 min)...")
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(str(INDEX_DIR))
    print(f"Index saved to {INDEX_DIR}")
    return vs


def get_vectorstore() -> FAISS:
    """Return (cached) FAISS vectorstore, building it if needed."""
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    if INDEX_DIR.exists():
        print("Loading existing FAISS index...")
        _vectorstore = FAISS.load_local(
            str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
        )
    else:
        _vectorstore = _build_index()
    return _vectorstore


def get_qa_chain() -> RetrievalQA:
    """Return (cached) RetrievalQA chain."""
    global _qa_chain
    if _qa_chain is not None:
        return _qa_chain

    vs = get_vectorstore()
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
    _qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vs.as_retriever(search_kwargs={"k": TOP_K}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    return _qa_chain


def my_rag_pipeline(question: str) -> tuple[str, list[str]]:
    """
    Sync RAG call.
    Returns (answer, list_of_context_strings).
    Used by Phase A (RAGAS evaluation).
    """
    chain = get_qa_chain()
    result = chain.invoke({"query": question})
    answer = result["result"]
    contexts = [doc.page_content for doc in result["source_documents"]]
    return answer, contexts


async def rag_pipeline_async(question: str) -> str:
    """
    Async RAG call — used by Phase C full_pipeline.py.
    Returns answer string only.
    """
    loop = asyncio.get_event_loop()
    answer, _ = await loop.run_in_executor(None, my_rag_pipeline, question)
    return answer


def get_documents():
    """Return raw LangChain Document objects (used by RAGAS TestsetGenerator)."""
    loader = DirectoryLoader(
        str(DOCS_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    return loader.load()


# ── CLI test ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What is a large language model?"
    print(f"\nQuestion: {question}\n")
    answer, contexts = my_rag_pipeline(question)
    print(f"Answer:\n{answer}\n")
    print(f"Retrieved {len(contexts)} context chunks.")
    print(f"First chunk preview:\n{contexts[0][:300]}...")
