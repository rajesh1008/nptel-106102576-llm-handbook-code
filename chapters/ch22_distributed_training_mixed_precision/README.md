# Chapter 22: Distributed Training, ZeRO/FSDP & Mixed Precision

**Topics Covered:** ZeRO-1/2/3 VRAM Accounting, Megatron Column/Row Parallel Linear & Pipeline Bubble Math

## Quick Run
```bash
python chapters/ch22_distributed_training_mixed_precision/run.py
```

## Linked Resources
- **Core Verified Implementation:** [`../../src/05_transformer_from_scratch.py`](../../src/05_transformer_from_scratch.py)
- **Automated Tests:** Run `pytest -v tests/` from the repository root (64 verified unit tests).
