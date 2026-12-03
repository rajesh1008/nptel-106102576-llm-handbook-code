#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 4: Deep Learning Foundations & PyTorch Mastery."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 4: Deep Learning Foundations & PyTorch Mastery")
    print("Focus: Perceptrons, MLPs, Backpropagation, Autograd, Conv1D & PyTorch Training Loops")
    print("Core Module: src/02_word_embeddings.py")
    print("=" * 72)
    mod = importlib.import_module("src.02_word_embeddings")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
