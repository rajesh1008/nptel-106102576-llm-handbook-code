#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 11: Building a Transformer from Scratch in PyTorch."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 11: Building a Transformer from Scratch in PyTorch")
    print("Focus: Complete GPTModel (RoPE+RMSNorm+SwiGLU) & EncoderDecoderTransformer Training")
    print("Core Module: src/05_transformer_from_scratch.py")
    print("=" * 72)
    mod = importlib.import_module("src.05_transformer_from_scratch")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
