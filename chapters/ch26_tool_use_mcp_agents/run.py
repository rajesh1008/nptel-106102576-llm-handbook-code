#!/usr/bin/env python3
"""Runnable companion code entrypoint for Chapter 26: Tool Use, Function Calling, MCP & Autonomous Agents."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    print("=" * 72)
    print("Chapter 26: Tool Use, Function Calling, MCP & Autonomous Agents")
    print("Focus: Deterministic ReAct Tool Agent with JSON Schema Validation & Error Self-Repair")
    print("Core Module: src/12_agent_tools_and_graphrag.py")
    print("=" * 72)
    mod = importlib.import_module("src.12_agent_tools_and_graphrag")
    if hasattr(mod, "demo"):
        mod.demo()

if __name__ == "__main__":
    main()
