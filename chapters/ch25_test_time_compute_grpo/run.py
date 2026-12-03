#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 25: Test-Time Compute, Reasoning & GRPO."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 25: Test-Time Compute, Reasoning & GRPO")
    print("Focus: Critic-Free GRPO with Unbiased k3 KL & Best-of-N vs Majority-Voting Scaling Simulator")
    print("Core Module: src/11_grpo_and_test_time_compute.py")
    print("=" * 72)
    mod = importlib.import_module("src.11_grpo_and_test_time_compute")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
