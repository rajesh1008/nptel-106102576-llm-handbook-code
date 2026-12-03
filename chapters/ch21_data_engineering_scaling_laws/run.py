#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 21: Data Engineering, Curation & Scaling Laws."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 21: Data Engineering, Curation & Scaling Laws")
    print("Focus: MinHash LSH Deduplication S-Curve, Compute-Optimal Chinchilla 6ND Solver & Data Mixing")
    print("Core Module: src/01_statistical_lm.py")
    print("=" * 72)
    mod = importlib.import_module("src.01_statistical_lm")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
