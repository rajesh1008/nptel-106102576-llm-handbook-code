#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 13: Instruction Tuning, Prompting & POSIX Sensitivity."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 13: Instruction Tuning, Prompting & POSIX Sensitivity")
    print("Focus: SFT Loss Masking, Self-Instruct ROUGE-L Filtering, CoT Self-Consistency & POSIX Metric")
    print("Core Module: src/07_rlhf_dpo_alignment.py")
    print("=" * 72)
    mod = importlib.import_module("src.07_rlhf_dpo_alignment")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
