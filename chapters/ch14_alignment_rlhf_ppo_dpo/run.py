#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 14: LLM Alignment — RLHF, Bradley-Terry, PPO & DPO."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 14: LLM Alignment — RLHF, Bradley-Terry, PPO & DPO")
    print("Focus: Bradley-Terry Reward Model, KL-Regularized PPO-Clip & Closed-Form DPO Loss")
    print("Core Module: src/07_rlhf_dpo_alignment.py")
    print("=" * 72)
    mod = importlib.import_module("src.07_rlhf_dpo_alignment")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
