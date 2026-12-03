# Chapter 24: High-Throughput Inference, KV Cache, PagedAttention & Speculative Decoding

**Topics Covered:** Incremental KV Cache Speedup/Exactness, PagedAttention Block Math & Speculative Acceptance

## Quick Run
```bash
python chapters/ch24_inference_vllm_speculative/run.py
```

## Linked Resources
- **Core Verified Implementation:** [`../../src/10_moe_flash_kvcache.py`](../../src/10_moe_flash_kvcache.py)
- **Automated Tests:** Run `pytest -v tests/` from the repository root (64 verified unit tests).
