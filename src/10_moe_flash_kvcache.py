"""Module 10: Sparse Mixture-of-Experts (MoE), Tiled Online FlashAttention & KV Cache.

Implements from scratch in PyTorch:
  - SparseMoELayer: Top-2 router with Mixtral-style gate renormalization,
    optional expert capacity enforcement, and Switch/Mixtral load-balancing
    auxiliary loss L_aux = E * sum_i (f_i * P_i)
  - tiled_online_flash_attention(Q, K, V, block_size=8): Exact IO-aware tiled
    online softmax FlashAttention maintaining running max m_i and normalizer l_i,
    numerically verified against full-matrix scaled dot-product attention
  - CachedCausalSelfAttention & TinyCachedCausalLM: Autoregressive decoding WITH
    vs. WITHOUT KV cache on a 128-token rollout, proving logit exactness and
    measuring FLOP and wall-clock speedup
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================================
# Part 1: Sparse Mixture-of-Experts (Top-2 Router + Load-Balancing Aux Loss)
# =========================================================================


class ExpertFFN(nn.Module):
    """Standard 2-layer feed-forward expert network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))


class SparseMoELayer(nn.Module):
    """Sparse Top-k Mixture-of-Experts FFN with Switch/Mixtral load-balancing loss.

    For N = B * T tokens and E experts with top-k routing:
      - Router probabilities: P(x) = softmax(W_g x) in R^E
      - Top-k selection & Mixtral gate renormalization:
            g_i(x) = P_i(x) / sum_{j in TopK(x)} P_j(x)
      - Switch/Mixtral load-balancing auxiliary loss:
            f_i = (1 / (k * N)) * sum_{n=1}^N sum_{r=1}^k 1[i in TopK(x_n)]
            P_i = (1 / N) * sum_{n=1}^N P_i(x_n)
            L_aux = E * sum_{i=1}^E (f_i * P_i)
        Notice that sum_i f_i = 1 and sum_i P_i = 1. Under perfectly uniform
        routing (f_i = P_i = 1/E), L_aux attains its global minimum of 1.0;
        under complete collapse to one expert (f_0 = 1, P_0 -> 1), L_aux -> E.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 4,
        top_k: int = 2,
        capacity_factor: Optional[float] = None,
    ) -> None:
        super().__init__()
        if not (1 <= top_k <= num_experts):
            raise ValueError(f"top_k ({top_k}) must be in [1, num_experts={num_experts}]")
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor

        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(d_model, d_ff) for _ in range(num_experts)])

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        """Route tokens through top-k experts.

        Args:
            x: Input tensor of shape [B, T, d_model].

        Returns:
            output: Routed FFN output of shape [B, T, d_model].
            aux_loss: Scalar differentiable Switch/Mixtral auxiliary loss.
            stats: Dictionary with expert counts, f_i, P_i, dropped_tokens, load_cv.
        """
        B, T, D = x.shape
        N = B * T
        flat_x = x.reshape(N, D)

        router_logits = self.router(flat_x)  # [N, E]
        router_probs = F.softmax(router_logits, dim=-1)  # [N, E]

        topk_probs, topk_indices = torch.topk(router_probs, k=self.top_k, dim=-1)  # [N, k]
        # Renormalize top-k gating weights (Mixtral formulation)
        topk_gates = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9)

        # Compute f_i (fraction of token-expert assignments per expert) and P_i (mean router prob)
        dispatch_one_hot = F.one_hot(topk_indices, num_classes=self.num_experts).float()  # [N, k, E]
        expert_assignments = dispatch_one_hot.sum(dim=(0, 1))  # [E], sums to N * k
        f_i = expert_assignments / (N * self.top_k)  # [E], sums to 1.0 (detached discrete counts)
        P_i = router_probs.mean(dim=0)  # [E], differentiable w.r.t. router weights
        aux_loss = self.num_experts * torch.sum(f_i.detach() * P_i)

        # Optional per-expert token capacity enforcement
        capacity: Optional[int] = None
        if self.capacity_factor is not None:
            capacity = max(1, int(math.ceil(self.capacity_factor * (N * self.top_k / self.num_experts))))

        output = torch.zeros_like(flat_x)
        dropped_tokens = 0
        routed_counts = torch.zeros(self.num_experts, dtype=torch.long, device=x.device)

        for e_idx, expert in enumerate(self.experts):
            # Find all (token_idx, k_slot) pairs assigned to expert e_idx
            token_indices, slot_indices = torch.where(topk_indices == e_idx)
            n_assigned = token_indices.numel()
            if n_assigned == 0:
                continue

            if capacity is not None and n_assigned > capacity:
                # Prioritize tokens with highest gate score for this expert
                gates_for_e = topk_gates[token_indices, slot_indices]
                keep_order = torch.topk(gates_for_e, k=capacity, largest=True).indices
                dropped_tokens += int(n_assigned - capacity)
                token_indices = token_indices[keep_order]
                slot_indices = slot_indices[keep_order]

            routed_counts[e_idx] = token_indices.numel()
            expert_in = flat_x[token_indices]  # [n_e, D]
            expert_out = expert(expert_in)  # [n_e, D]
            gate_weights = topk_gates[token_indices, slot_indices].unsqueeze(-1)  # [n_e, 1]
            output.index_add_(0, token_indices, expert_out * gate_weights)

        counts_f = expert_assignments.detach().float()
        load_cv = float((counts_f.std(unbiased=False) / (counts_f.mean() + 1e-9)).item())

        stats: Dict[str, object] = {
            "expert_counts": [int(c) for c in expert_assignments.detach().tolist()],
            "routed_counts": [int(c) for c in routed_counts.detach().tolist()],
            "f_i": [round(float(v), 4) for v in f_i.detach().tolist()],
            "P_i": [round(float(v), 4) for v in P_i.detach().tolist()],
            "aux_loss": float(aux_loss.detach().item()),
            "capacity": capacity,
            "dropped_tokens": dropped_tokens,
            "load_cv": load_cv,
        }
        return output.view(B, T, D), aux_loss, stats


# =========================================================================
# Part 2: Tiled Online FlashAttention (Exact Running Max & Normalizer)
# =========================================================================


def standard_scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    causal: bool = False,
) -> torch.Tensor:
    """Reference full-matrix scaled dot-product attention O(T^2) memory."""
    orig_ndim = Q.ndim
    if orig_ndim == 2:
        Q, K, V = Q.unsqueeze(0).unsqueeze(0), K.unsqueeze(0).unsqueeze(0), V.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 3:
        Q, K, V = Q.unsqueeze(1), K.unsqueeze(1), V.unsqueeze(1)

    T_q = Q.size(-2)
    T_k = K.size(-2)
    d = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d)

    if causal:
        mask = torch.triu(torch.ones(T_q, T_k, device=Q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))

    attn = F.softmax(scores, dim=-1)
    out = torch.matmul(attn, V)

    if orig_ndim == 2:
        return out.squeeze(0).squeeze(0)
    if orig_ndim == 3:
        return out.squeeze(1)
    return out


def tiled_online_flash_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    block_size: int = 8,
    causal: bool = False,
) -> torch.Tensor:
    """Exact FlashAttention tiled online-softmax algorithm (Dao et al., 2022/2023).

    Computes exact scaled dot-product attention without ever materializing the
    full T x T attention score matrix in HBM. Instead, processes query tiles of
    size B_r = block_size and key/value tiles of size B_c = block_size, updating:
        m_new   = max(m_i, rowmax(S_ij))
        alpha   = exp(m_i - m_new)
        P_tilde = exp(S_ij - m_new)
        l_new   = alpha * l_i + rowsum(P_tilde)
        O_i     = alpha * O_i + P_tilde @ V_j
    and normalizing O_i <- O_i / l_i once all K/V tiles finish.

    Args:
        Q: Query tensor of shape [B, H, T_q, d] (or [B, T_q, d] or [T_q, d]).
        K: Key tensor of shape [B, H, T_k, d] (or matching rank).
        V: Value tensor of shape [B, H, T_k, d] (or matching rank).
        block_size: Tile size B_r = B_c for online tiled computation.
        causal: Whether to apply causal upper-triangular masking (with block skipping).

    Returns:
        Attention output tensor with the exact same shape as Q.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    orig_ndim = Q.ndim
    if orig_ndim == 2:
        Q = Q.unsqueeze(0).unsqueeze(0)
        K = K.unsqueeze(0).unsqueeze(0)
        V = V.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 3:
        Q = Q.unsqueeze(1)
        K = K.unsqueeze(1)
        V = V.unsqueeze(1)
    elif orig_ndim != 4:
        raise ValueError(f"Expected 2D, 3D, or 4D tensors, got {orig_ndim}D")

    B, H, T_q, d = Q.shape
    T_k = K.size(-2)
    scale = 1.0 / math.sqrt(d)

    out_blocks: List[torch.Tensor] = []

    for i_start in range(0, T_q, block_size):
        i_end = min(i_start + block_size, T_q)
        B_r = i_end - i_start
        Q_i = Q[:, :, i_start:i_end, :]  # [B, H, B_r, d]

        # On-chip SRAM tile accumulators
        O_i = torch.zeros((B, H, B_r, d), dtype=Q.dtype, device=Q.device)
        l_i = torch.zeros((B, H, B_r, 1), dtype=Q.dtype, device=Q.device)
        m_i = torch.full((B, H, B_r, 1), float("-inf"), dtype=Q.dtype, device=Q.device)

        q_positions = torch.arange(i_start, i_end, device=Q.device).unsqueeze(1)  # [B_r, 1]

        for j_start in range(0, T_k, block_size):
            j_end = min(j_start + block_size, T_k)

            # Causal block skipping: every key in this tile is strictly after every query
            if causal and j_start > (i_end - 1):
                break

            K_j = K[:, :, j_start:j_end, :]  # [B, H, B_c, d]
            V_j = V[:, :, j_start:j_end, :]  # [B, H, B_c, d]

            S_ij = torch.matmul(Q_i, K_j.transpose(-2, -1)) * scale  # [B, H, B_r, B_c]

            if causal and j_end - 1 > i_start:
                k_positions = torch.arange(j_start, j_end, device=Q.device).unsqueeze(0)  # [1, B_c]
                causal_mask = k_positions > q_positions  # [B_r, B_c]
                S_ij = S_ij.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

            # Online softmax recurrence
            m_ij = S_ij.max(dim=-1, keepdim=True).values  # [B, H, B_r, 1]
            m_new = torch.maximum(m_i, m_ij)

            # Handle -inf - (-inf) safely when a row has not seen any valid key yet
            valid_new = torch.isfinite(m_new)
            safe_m_new = torch.where(valid_new, m_new, torch.zeros_like(m_new))
            alpha = torch.where(
                torch.isfinite(m_i) & valid_new,
                torch.exp(m_i - safe_m_new),
                torch.zeros_like(m_i),
            )
            P_tilde = torch.where(
                valid_new,
                torch.exp(S_ij - safe_m_new),
                torch.zeros_like(S_ij),
            )

            l_i = alpha * l_i + P_tilde.sum(dim=-1, keepdim=True)
            O_i = alpha * O_i + torch.matmul(P_tilde, V_j)
            m_i = m_new

        O_i = O_i / (l_i + 1e-12)
        out_blocks.append(O_i)

    out = torch.cat(out_blocks, dim=-2)  # [B, H, T_q, d]
    if orig_ndim == 2:
        return out.squeeze(0).squeeze(0)
    if orig_ndim == 3:
        return out.squeeze(1)
    return out


# =========================================================================
# Part 3: Cached Causal Self-Attention & 128-Token Rollout Benchmark
# =========================================================================


class CachedCausalSelfAttention(nn.Module):
    """Multi-head causal self-attention supporting incremental KV caching."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, T, d_h]

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Compute causal self-attention with optional KV cache reuse.

        Args:
            x: Token representations [B, T_new, d_model].
            kv_cache: Optional tuple (K_past, V_past) each [B, H, T_past, d_head].
            use_cache: Whether to return the updated (K, V) cache.

        Returns:
            out: Output tensor [B, T_new, d_model].
            new_cache: Updated (K, V) tuple if use_cache else None.
        """
        B, T_new, _ = x.shape
        q = self._split_heads(self.w_q(x))
        k = self._split_heads(self.w_k(x))
        v = self._split_heads(self.w_v(x))

        T_past = 0
        if kv_cache is not None:
            k_past, v_past = kv_cache
            T_past = k_past.size(2)
            k = torch.cat([k_past, k], dim=2)
            v = torch.cat([v_past, v], dim=2)

        T_total = k.size(2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B, H, T_new, T_total]

        if T_new > 1:
            q_pos = torch.arange(T_past, T_past + T_new, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, T_total, device=x.device).unsqueeze(0)
            mask = k_pos > q_pos
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v)  # [B, H, T_new, d_head]
        ctx = ctx.transpose(1, 2).contiguous().view(B, T_new, self.d_model)
        out = self.w_o(ctx)
        return out, ((k, v) if use_cache else None)


class CachedTransformerBlock(nn.Module):
    """Pre-LN causal Transformer block with KV cache forwarding."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CachedCausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, new_cache = self.attn(self.ln1(x), kv_cache=kv_cache, use_cache=use_cache)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, new_cache


class TinyCachedCausalLM(nn.Module):
    """Compact causal LM demonstrating exact KV-cached vs uncached autoregressive decoding."""

    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [CachedTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        B, T_new = input_ids.shape
        T_past = 0 if past_key_values is None else past_key_values[0][0].size(2)
        pos = torch.arange(T_past, T_past + T_new, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)

        new_caches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            layer_cache = None if past_key_values is None else past_key_values[idx]
            x, updated = block(x, kv_cache=layer_cache, use_cache=use_cache)
            if use_cache and updated is not None:
                new_caches.append(updated)

        logits = self.lm_head(self.ln_f(x))
        return logits, (new_caches if use_cache else None)

    @torch.no_grad()
    def generate_compare_kv_cache(
        self, prompt_ids: torch.Tensor, max_new_tokens: int = 128
    ) -> Dict[str, object]:
        """Run greedy decoding WITHOUT vs WITH KV cache and compare logits, FLOPs & speed."""
        self.eval()
        B, P = prompt_ids.shape
        assert B == 1, "Benchmark expects batch size 1"

        # 1. Decoding WITHOUT KV cache (recompute entire prefix every step)
        seq_no_cache = prompt_ids.clone()
        logits_no_cache: List[torch.Tensor] = []
        t0 = time.perf_counter()
        for _ in range(max_new_tokens):
            logits, _ = self(seq_no_cache, past_key_values=None, use_cache=False)
            next_logits = logits[:, -1, :]
            logits_no_cache.append(next_logits)
            next_tok = next_logits.argmax(dim=-1, keepdim=True)
            seq_no_cache = torch.cat([seq_no_cache, next_tok], dim=1)
        time_no_cache = time.perf_counter() - t0

        # 2. Decoding WITH KV cache (prefill once, then 1 token per step)
        t1 = time.perf_counter()
        logits, past_kv = self(prompt_ids, past_key_values=None, use_cache=True)
        next_logits = logits[:, -1, :]
        logits_cached: List[torch.Tensor] = [next_logits]
        next_tok = next_logits.argmax(dim=-1, keepdim=True)
        generated_cached = [prompt_ids, next_tok]
        for _ in range(max_new_tokens - 1):
            logits, past_kv = self(next_tok, past_key_values=past_kv, use_cache=True)
            next_logits = logits[:, -1, :]
            logits_cached.append(next_logits)
            next_tok = next_logits.argmax(dim=-1, keepdim=True)
            generated_cached.append(next_tok)
        time_cached = time.perf_counter() - t1
        seq_cached = torch.cat(generated_cached, dim=1)

        stacked_no = torch.stack(logits_no_cache, dim=1)  # [1, N, V]
        stacked_kv = torch.stack(logits_cached, dim=1)  # [1, N, V]
        max_logit_diff = float((stacked_no - stacked_kv).abs().max().item())
        exact_token_match = bool(torch.equal(seq_no_cache, seq_cached))

        # Exact analytical matmul FLOPs (2 * M * K * N per matmul) across all layers
        # Per-token linear projections (Q, K, V, O + 2 FFN layers):
        #   4 * (2 * d^2) + 2 * (2 * d * d_ff) = 8 d^2 + 4 d d_ff
        linear_flops_per_tok = 8 * self.d_model * self.d_model + 4 * self.d_model * self.d_ff
        no_cache_flops = 0
        cached_flops = 0
        for step in range(max_new_tokens):
            L = P + step
            # Uncached: processes all L tokens through projections + L x L attention
            attn_no = 4 * L * L * self.d_model  # QK^T (2 L^2 d) + AV (2 L^2 d)
            no_cache_flops += self.n_layers * (L * linear_flops_per_tok + attn_no)
            # Cached: step 0 prefills P tokens; subsequent steps process 1 query against L keys
            if step == 0:
                cached_flops += self.n_layers * (P * linear_flops_per_tok + 4 * P * P * self.d_model)
            else:
                cached_flops += self.n_layers * (1 * linear_flops_per_tok + 4 * L * self.d_model)

        return {
            "prompt_len": P,
            "generated_tokens": max_new_tokens,
            "max_logit_diff": max_logit_diff,
            "exact_token_match": exact_token_match,
            "time_no_cache_ms": time_no_cache * 1000.0,
            "time_cached_ms": time_cached * 1000.0,
            "wall_clock_speedup": time_no_cache / max(time_cached, 1e-9),
            "flops_no_cache": no_cache_flops,
            "flops_cached": cached_flops,
            "flops_reduction": no_cache_flops / max(cached_flops, 1),
        }


# =========================================================================
# Demo Entrypoint
# =========================================================================


def demo() -> None:
    print("=" * 72)
    print("MODULE 10: SPARSE MoE, TILED ONLINE FLASHATTENTION & KV CACHE")
    print("=" * 72)

    torch.manual_seed(42)

    # --- 1. Sparse MoE Layer ---
    print("\n--- 1. SparseMoELayer (Top-2 Router + Switch/Mixtral Aux Loss) ---")
    moe = SparseMoELayer(d_model=32, d_ff=64, num_experts=4, top_k=2, capacity_factor=1.25)
    # Create structured token embeddings and intentionally skew router toward experts 0 & 1
    base_dir = F.normalize(torch.ones(32), dim=0)
    x_batch = torch.randn(4, 16, 32) * 0.6 + 1.2 * base_dir  # 64 tokens, 128 top-2 assignments
    target = torch.randn(4, 16, 32)
    with torch.no_grad():
        moe.router.weight[0] += 2.2 * base_dir
        moe.router.weight[1] += 1.6 * base_dir

    out_init, aux_init, stats_init = moe(x_batch)
    print(
        f"Initial (skewed)  | counts={stats_init['expert_counts']} "
        f"| L_aux={stats_init['aux_loss']:.4f} (optimal=1.0000) "
        f"| load_CV={stats_init['load_cv']:.4f} | dropped={stats_init['dropped_tokens']}"
    )

    opt = torch.optim.Adam(moe.parameters(), lr=0.05)
    for _ in range(60):
        opt.zero_grad()
        out, aux_loss, _ = moe(x_batch)
        task_loss = F.mse_loss(out, target)
        total_loss = task_loss + 2.0 * aux_loss
        total_loss.backward()
        opt.step()

    out_final, aux_final, stats_final = moe(x_batch)
    router_grad_norm = float(moe.router.weight.grad.norm().item())
    expert_grad_norms = [round(float(e.w1.weight.grad.norm().item()), 4) for e in moe.experts]
    print(
        f"After 60 steps    | counts={stats_final['expert_counts']} "
        f"| L_aux={stats_final['aux_loss']:.4f} "
        f"| load_CV={stats_final['load_cv']:.4f} | dropped={stats_final['dropped_tokens']}"
    )
    print(f"Gradient check    | ||grad(router)||={router_grad_norm:.4f} | expert w1 grad norms={expert_grad_norms}")

    # --- 2. Tiled Online FlashAttention ---
    print("\n--- 2. Tiled Online FlashAttention vs Full-Matrix Attention ---")
    B, H, T, d = 2, 4, 37, 16  # Non-divisible sequence length T=37 with block_size=8
    Q = torch.randn(B, H, T, d)
    K = torch.randn(B, H, T, d)
    V = torch.randn(B, H, T, d)

    for causal in (False, True):
        o_std = standard_scaled_dot_product_attention(Q, K, V, causal=causal)
        o_flash = tiled_online_flash_attention(Q, K, V, block_size=8, causal=causal)
        max_diff = float((o_std - o_flash).abs().max().item())
        mode = "Causal    " if causal else "Non-Causal"
        print(
            f"{mode} (T={T}, block_size=8) | max |O_flash - O_std| = {max_diff:.2e} "
            f"| tile_elems={8*8} vs full_matrix_elems={T*T} ({(T*T)/(8*8):.1f}x smaller tile)"
        )

    # --- 3. KV Cache Autoregressive Decoding Benchmark (128 tokens) ---
    print("\n--- 3. KV Cache Autoregressive Decoding (128-Token Rollout) ---")
    lm = TinyCachedCausalLM(vocab_size=128, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=256)
    prompt = torch.randint(0, 128, (1, 16))
    # Warmup once so timing reflects steady-state PyTorch dispatch
    _ = lm.generate_compare_kv_cache(prompt, max_new_tokens=8)
    bench = lm.generate_compare_kv_cache(prompt, max_new_tokens=128)
    print(
        f"Prompt len={bench['prompt_len']}, Generated={bench['generated_tokens']} tokens | "
        f"exact_token_match={bench['exact_token_match']} | max_logit_diff={bench['max_logit_diff']:.2e}"
    )
    print(
        f"Analytical FLOPs  | No-Cache: {bench['flops_no_cache']:,} vs KV-Cache: {bench['flops_cached']:,} "
        f"({bench['flops_reduction']:.2f}x FLOP reduction)"
    )
    print(
        f"Wall-clock (CPU)  | No-Cache: {bench['time_no_cache_ms']:.2f} ms vs KV-Cache: {bench['time_cached_ms']:.2f} ms "
        f"({bench['wall_clock_speedup']:.2f}x speedup)"
    )


if __name__ == "__main__":
    demo()
