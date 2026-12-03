#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 17: Knowledge Graphs, Completion & Translation/Rotation Models."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 17: Knowledge Graphs, Completion & Translation/Rotation Models")
    print("Focus: TransE, RotatE Complex Rotation & Filtered MRR / Hits@1,3,10 Evaluation")
    print("Core Module: src/08_rag_and_kg_embeddings.py")
    print("=" * 72)
    mod = importlib.import_module("src.08_rag_and_kg_embeddings")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
