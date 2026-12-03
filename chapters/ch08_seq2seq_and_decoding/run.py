#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 8: Sequence-to-Sequence Models & Decoding Strategies."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 8: Sequence-to-Sequence Models & Decoding Strategies")
    print("Focus: Greedy, Beam Search (Length Penalty), Temperature, Top-k & Top-p Nucleus Sampling")
    print("Core Module: src/04_seq2seq_attention_decoding.py")
    print("=" * 72)
    mod = importlib.import_module("src.04_seq2seq_attention_decoding")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
