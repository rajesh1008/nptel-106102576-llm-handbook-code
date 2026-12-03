#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 6: Subword Tokenization — BPE, WordPiece, Unigram & SentencePiece."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 6: Subword Tokenization — BPE, WordPiece, Unigram & SentencePiece")
    print("Focus: Byte-Pair Encoding (BPE), WordPiece Likelihood Merging, Fertility & OOV Round-Trip")
    print("Core Module: src/03_tokenization.py")
    print("=" * 72)
    mod = importlib.import_module("src.03_tokenization")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
