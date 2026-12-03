#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 18: Multiplicative, Hierarchical & Temporal Knowledge Graphs."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 18: Multiplicative, Hierarchical & Temporal Knowledge Graphs")
    print("Focus: DistMult, ComplEx Hermitian Scoring, Poincaré Distance & TimePlex Temporal Gaps")
    print("Core Module: src/08_rag_and_kg_embeddings.py")
    print("=" * 72)
    mod = importlib.import_module("src.08_rag_and_kg_embeddings")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
