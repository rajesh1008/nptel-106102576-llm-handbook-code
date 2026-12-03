#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 32: Enterprise LLMOps, Economics & Governance."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 32: Enterprise LLMOps, Economics & Governance")
    print("Focus: Unit Token Economics, Cascaded Model Routing & Statistical Watermarking Verification")
    print("Core Module: src/14_eval_judge_and_redteam.py")
    print("=" * 72)
    mod = importlib.import_module("src.14_eval_judge_and_redteam")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
