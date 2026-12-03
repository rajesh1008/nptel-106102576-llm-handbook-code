#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 1: LLM Landscape & NLP Foundations."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 1: LLM Landscape & NLP Foundations")
    print("Focus: Zipf's Law, Heaps' Law, NLP Pipeline & Distributional Similarity Foundations")
    print("Core Module: src/01_statistical_lm.py")
    print("=" * 72)
    mod = importlib.import_module("src.01_statistical_lm")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
