#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 28: Multimodal Foundation Models (Vision, Audio & Video)."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 28: Multimodal Foundation Models (Vision, Audio & Video)")
    print("Focus: Patchified Dual-Encoder TinyCLIP with Symmetric InfoNCE & Learnable Temperature")
    print("Core Module: src/13_multimodal_clip_and_ssm.py")
    print("=" * 72)
    mod = importlib.import_module("src.13_multimodal_clip_and_ssm")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
