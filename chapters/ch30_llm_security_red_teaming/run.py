#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 30: LLM Security, Adversarial Attacks & Red-Teaming."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 30: LLM Security, Adversarial Attacks & Red-Teaming")
    print("Focus: Delimiter Isolation, Canary Token Leak Detector & Windowed Perplexity GCG Guard")
    print("Core Module: src/14_eval_judge_and_redteam.py")
    print("=" * 72)
    mod = importlib.import_module("src.14_eval_judge_and_redteam")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
