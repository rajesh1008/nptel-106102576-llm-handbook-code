#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 15: PEFT (LoRA/QLoRA) & Compression (Quantization, Pruning, KD)."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 15: PEFT (LoRA/QLoRA) & Compression (Quantization, Pruning, KD)")
    print("Focus: LoRA Lossless Merging, INT8 Absmax, INT4 Group-Wise, 2:4 Pruning & Knowledge Distillation")
    print("Core Module: src/06_peft_lora_compression.py")
    print("=" * 72)
    mod = importlib.import_module("src.06_peft_lora_compression")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
