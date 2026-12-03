#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 3: Statistical Language Models, Smoothing & Perplexity."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 3: Statistical Language Models, Smoothing & Perplexity")
    print("Focus: N-gram LMs, Laplace, Add-k, Good-Turing, Linear Interpolation & Modified Kneser-Ney")
    print("Core Module: src/01_statistical_lm.py")
    print("=" * 72)
    mod = importlib.import_module("src.01_statistical_lm")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
