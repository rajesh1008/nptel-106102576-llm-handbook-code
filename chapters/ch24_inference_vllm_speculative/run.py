#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 24: High-Throughput Inference, KV Cache, PagedAttention & Speculative Decoding."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 24: High-Throughput Inference, KV Cache, PagedAttention & Speculative Decoding")
    print("Focus: Incremental KV Cache Speedup/Exactness, PagedAttention Block Math & Speculative Acceptance")
    print("Core Module: src/10_moe_flash_kvcache.py")
    print("=" * 72)
    mod = importlib.import_module("src.10_moe_flash_kvcache")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
