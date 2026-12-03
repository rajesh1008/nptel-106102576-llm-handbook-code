"""Run advanced modules (10-14) demos and write exact verbatim outputs to VERIFIED_OUTPUTS_PART2.md."""

from __future__ import annotations

import contextlib
import importlib
import io
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import ADVANCED_MODULE_NAMES


def main() -> int:
    sections = []
    total_start = time.perf_counter()

    header = [
        "# Verified Execution Outputs (Part 2: Advanced Modules 10–14) — NPTEL 106102576 Code Suite",
        "",
        "Every output below was captured verbatim by running `09_Code/run_advanced_demos.py`",
        "offline with deterministic seeds (no external network requests or API keys).",
        "",
        "## Runtime Environment",
        "",
        f"- **Python:** `{platform.python_version()}`",
        f"- **PyTorch:** `{torch.__version__}`",
        f"- **NumPy:** `{np.__version__}`",
        f"- **Platform:** `{platform.platform()}`",
        f"- **Device:** `cpu` (deterministic offline verification)",
        "",
        "## Summary Table",
        "",
        "| # | Module | Status | Elapsed (s) |",
        "|---|--------|--------|-------------|",
    ]

    summary_rows = []
    for idx, mod_name in enumerate(ADVANCED_MODULE_NAMES, start=10):
        mod = importlib.import_module(f"src.{mod_name}")
        buf = io.StringIO()
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(buf):
            mod.demo()
        elapsed = time.perf_counter() - t0
        output_text = buf.getvalue().rstrip()
        print(output_text)
        print(f"[Elapsed: {elapsed:.2f}s]\n")

        summary_rows.append(f"| {idx} | `src/{mod_name}.py` | PASS | {elapsed:.2f} |")
        sections.append(
            f"## {idx}. `src/{mod_name}.py` ({elapsed:.2f}s)\n\n```text\n{output_text}\n```\n"
        )

    total_elapsed = time.perf_counter() - total_start
    summary_rows.append(
        f"| — | **Total (All {len(ADVANCED_MODULE_NAMES)} Advanced Modules)** | "
        f"**{len(ADVANCED_MODULE_NAMES)}/{len(ADVANCED_MODULE_NAMES)} PASS** | **{total_elapsed:.2f}** |"
    )

    md_content = "\n".join(header + summary_rows + ["", "---", ""] + sections)
    out_path = ROOT_DIR / "VERIFIED_OUTPUTS_PART2.md"
    out_path.write_text(md_content, encoding="utf-8")
    print(f"Wrote verified outputs to: {out_path} (total time: {total_elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
