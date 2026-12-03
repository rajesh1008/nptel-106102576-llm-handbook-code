#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 16: Open-Book QA & Retrieval-Augmented Generation (RAG)."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 16: Open-Book QA & Retrieval-Augmented Generation (RAG)")
    print("Focus: BM25 Sparse Retrieval, Dense SVD Retrieval & Reciprocal Rank Fusion (RRF)")
    print("Core Module: src/08_rag_and_kg_embeddings.py")
    print("=" * 72)
    mod = importlib.import_module("src.08_rag_and_kg_embeddings")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
