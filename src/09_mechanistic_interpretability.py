"""Module 09: Mechanistic Interpretability — Circuits, Logit Lens & Activation Patching.

Implements from scratch on a transparent 2-layer causal Transformer trained on
Associative Recall ([k1, v1, k2, v2, k3, v3, query_k] -> query_v):
  - Residual stream additive decomposition (embed + pos + per-head attn + per-layer MLP)
  - Explicit W_QK and W_OV circuit matrices (Elhage et al., 2021) with exact algebraic verification
  - Logit Lens (nostalgebraist, 2020): layer-by-layer projection to vocabulary logits/probabilities
  - Activation Patching / Causal Tracing (Meng et al., 2022) measuring logit-difference recovery
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransparentAttention(nn.Module):
    """Multi-head causal self-attention exposing explicit per-head W_Q, W_K, W_V, W_O matrices."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Explicit per-head parameter tensors for clean circuit analysis (no bias)
        scale = 1.0 / math.sqrt(d_model)
        self.W_Q = nn.Parameter(torch.randn(n_heads, d_model, self.head_dim) * scale)
        self.W_K = nn.Parameter(torch.randn(n_heads, d_model, self.head_dim) * scale)
        self.W_V = nn.Parameter(torch.randn(n_heads, d_model, self.head_dim) * scale)
        self.W_O = nn.Parameter(torch.randn(n_heads, self.head_dim, d_model) * scale)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (summed_attn_out [B, T, D], per_head_out [B, H, T, D], attn_pattern [B, H, T, T])."""
        bsz, seq_len, _ = x.shape
        # Project per head using row-vector convention: [B, H, T, d_head]
        q = torch.einsum("btd,hdk->bhtk", x, self.W_Q)
        k = torch.einsum("btd,hdk->bhtk", x, self.W_K)
        v = torch.einsum("btd,hdk->bhtk", x, self.W_V)

        scores = torch.einsum("bhtk,bhsk->bhts", q, k) / math.sqrt(self.head_dim)
        causal = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal[None, None, :, :], -1e9)
        attn_pattern = F.softmax(scores, dim=-1)  # [B, H, T, T]

        z = torch.einsum("bhts,bhsk->bhtk", attn_pattern, v)  # [B, H, T, d_head]
        per_head_out = torch.einsum("bhtk,hkd->bhtd", z, self.W_O)  # [B, H, T, D]
        summed_out = per_head_out.sum(dim=1)  # [B, T, D]
        return summed_out, per_head_out, attn_pattern


class TransparentBlock(nn.Module):
    """Pre-LN Transformer block exposing attention head outputs and MLP output separately."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = TransparentAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        attn_sum, head_outs, attn_pat = self.attn(self.ln1(x))
        resid_mid = x + attn_sum
        mlp_out = self.mlp(self.ln2(resid_mid))
        resid_post = resid_mid + mlp_out
        info = {
            "attn_out": attn_sum,
            "head_outs": head_outs,
            "attn_pattern": attn_pat,
            "resid_mid": resid_mid,
            "mlp_out": mlp_out,
            "resid_post": resid_post,
        }
        return resid_post, info


class TinyInterpTransformer(nn.Module):
    """2-layer transparent causal Transformer built for mechanistic interpretability."""

    def __init__(
        self,
        vocab_size: int = 20,
        d_model: int = 32,
        n_heads: int = 2,
        n_layers: int = 2,
        d_ff: int = 64,
        max_len: int = 16,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers

        self.W_E = nn.Embedding(vocab_size, d_model)
        self.W_pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [TransparentBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.ln_final = nn.LayerNorm(d_model)
        self.W_U = nn.Linear(d_model, vocab_size, bias=False)

    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        patch: Optional[Tuple[int, int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward pass caching every residual stream stage; optional residual patching.

        Args:
            input_ids: [B, T]
            patch: Optional tuple (layer_idx, pos_idx, replacement_vec [B, D])
                   applied to resid_post of layer_idx (use layer_idx=-1 for embed+pos).
        """
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)

        tok_e = self.W_E(input_ids)
        pos_e = self.W_pos(pos_ids)
        resid = tok_e + pos_e

        cache: Dict[str, torch.Tensor] = {
            "tok_embed": tok_e,
            "pos_embed": pos_e,
            "resid_embed": resid,
        }
        if patch is not None and patch[0] == -1:
            _, pos_idx, repl = patch
            resid = resid.clone()
            resid[:, pos_idx, :] = repl
            cache["resid_embed"] = resid

        for l_idx, blk in enumerate(self.blocks):
            resid, info = blk(resid)
            if patch is not None and patch[0] == l_idx:
                _, pos_idx, repl = patch
                resid = resid.clone()
                resid[:, pos_idx, :] = repl
                info["resid_post"] = resid
            for k, v in info.items():
                cache[f"layer_{l_idx}_{k}"] = v

        logits = self.W_U(self.ln_final(resid))
        return logits, cache

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_cache(input_ids)
        return logits


def compute_qk_ov_circuits(
    model: TinyInterpTransformer, layer_idx: int, head_idx: int
) -> Dict[str, torch.Tensor]:
    """Extract W_QK and W_OV circuit matrices (both residual-space and full token-space).

    Row-vector convention:
      - Attention score from query x to key y: x @ W_QK @ y^T / sqrt(d_head)
        where W_QK = W_Q @ W_K^T  [D, D]
      - Value-to-output linear map: v @ W_OV
        where W_OV = W_V @ W_O    [D, D]
      - Full token-level circuits:
        full_QK = W_E @ W_QK @ W_E^T  [V, V]
        full_OV = W_E @ W_OV @ W_U^T  [V, V]  (W_U.weight is [V, D])
    """
    attn = model.blocks[layer_idx].attn
    w_q = attn.W_Q[head_idx]  # [D, d_head]
    w_k = attn.W_K[head_idx]  # [D, d_head]
    w_v = attn.W_V[head_idx]  # [D, d_head]
    w_o = attn.W_O[head_idx]  # [d_head, D]

    w_qk = w_q @ w_k.T  # [D, D]
    w_ov = w_v @ w_o  # [D, D]

    w_e = model.W_E.weight  # [V, D]
    w_u = model.W_U.weight  # [V, D]
    full_qk = w_e @ w_qk @ w_e.T  # [V, V]
    full_ov = w_e @ w_ov @ w_u.T  # [V, V]

    return {
        "W_QK": w_qk,
        "W_OV": w_ov,
        "full_QK": full_qk,
        "full_OV": full_ov,
    }


@torch.no_grad()
def decompose_residual_stream(
    model: TinyInterpTransformer, input_ids: torch.Tensor
) -> Tuple[Dict[str, torch.Tensor], float]:
    """Decompose final residual stream into additive embedding, per-head, and MLP terms."""
    _, cache = model.forward_with_cache(input_ids)
    components: Dict[str, torch.Tensor] = {
        "tok_embed": cache["tok_embed"],
        "pos_embed": cache["pos_embed"],
    }
    for l_idx in range(model.n_layers):
        head_outs = cache[f"layer_{l_idx}_head_outs"]  # [B, H, T, D]
        for h_idx in range(model.n_heads):
            components[f"L{l_idx}_H{h_idx}"] = head_outs[:, h_idx, :, :]
        components[f"L{l_idx}_MLP"] = cache[f"layer_{l_idx}_mlp_out"]

    reconstructed = sum(components.values())
    final_resid = cache[f"layer_{model.n_layers - 1}_resid_post"]
    max_recon_err = float((reconstructed - final_resid).abs().max().item())
    return components, max_recon_err


@torch.no_grad()
def logit_lens(
    model: TinyInterpTransformer, input_ids: torch.Tensor
) -> Dict[str, object]:
    """Project each intermediate residual stream state directly into vocabulary space."""
    _, cache = model.forward_with_cache(input_ids)
    stage_names = ["embed"] + [f"layer_{l}" for l in range(model.n_layers)]
    stage_resids = [cache["resid_embed"]] + [
        cache[f"layer_{l}_resid_post"] for l in range(model.n_layers)
    ]

    logits_per_stage = torch.stack(
        [model.W_U(model.ln_final(r)) for r in stage_resids], dim=0
    )  # [S, B, T, V]
    probs_per_stage = F.softmax(logits_per_stage, dim=-1)
    return {
        "stages": stage_names,
        "logits": logits_per_stage,
        "probs": probs_per_stage,
    }


@torch.no_grad()
def activation_patching(
    model: TinyInterpTransformer,
    clean_ids: torch.Tensor,
    corrupt_ids: torch.Tensor,
    target_id: int,
    foil_id: int,
) -> Dict[str, object]:
    """Causal tracing: patch residual stream at every (stage, pos) from clean into corrupt."""
    clean_logits, clean_cache = model.forward_with_cache(clean_ids)
    corrupt_logits, _ = model.forward_with_cache(corrupt_ids)

    def logit_diff(logits: torch.Tensor) -> float:
        last = logits[0, -1, :]
        return float((last[target_id] - last[foil_id]).item())

    clean_diff = logit_diff(clean_logits)
    corrupt_diff = logit_diff(corrupt_logits)
    denom = clean_diff - corrupt_diff
    if abs(denom) < 1e-6:
        denom = 1e-6

    seq_len = clean_ids.size(1)
    stages = [-1] + list(range(model.n_layers))  # -1 = embed, 0..L-1 = post-block
    recovery = torch.zeros(len(stages), seq_len)

    for s_i, layer_idx in enumerate(stages):
        cache_key = "resid_embed" if layer_idx == -1 else f"layer_{layer_idx}_resid_post"
        clean_act = clean_cache[cache_key]
        for pos in range(seq_len):
            patched_logits, _ = model.forward_with_cache(
                corrupt_ids, patch=(layer_idx, pos, clean_act[:, pos, :])
            )
            p_diff = logit_diff(patched_logits)
            recovery[s_i, pos] = (p_diff - corrupt_diff) / denom

    return {
        "stage_labels": ["embed"] + [f"layer_{l}" for l in range(model.n_layers)],
        "clean_logit_diff": clean_diff,
        "corrupt_logit_diff": corrupt_diff,
        "recovery_matrix": recovery,  # [n_stages, seq_len]
    }


def make_associative_recall_batch(
    num_samples: int = 320, seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build associative recall examples: [k0, v0, k1, v1, k2, v2, query_k] -> query_v.

    Keys live in [0..9], values live in [10..19]. All 3 keys in a sequence are distinct.
    """
    g = torch.Generator().manual_seed(seed)
    seqs = torch.zeros(num_samples, 7, dtype=torch.long)
    targets = torch.zeros(num_samples, dtype=torch.long)
    for i in range(num_samples):
        keys = torch.randperm(10, generator=g)[:3]
        vals = torch.randperm(10, generator=g)[:3] + 10
        pick = int(torch.randint(0, 3, (1,), generator=g).item())
        seqs[i, 0], seqs[i, 1] = keys[0], vals[0]
        seqs[i, 2], seqs[i, 3] = keys[1], vals[1]
        seqs[i, 4], seqs[i, 5] = keys[2], vals[2]
        seqs[i, 6] = keys[pick]
        targets[i] = vals[pick]
    return seqs, targets


def train_associative_recall_model(
    steps: int = 260, batch_size: int = 64, seed: int = 42
) -> Tuple[TinyInterpTransformer, List[float], float]:
    """Train TinyInterpTransformer on online associative recall batches to learn an induction circuit."""
    torch.manual_seed(seed)
    x_te, y_te = make_associative_recall_batch(128, seed=seed + 999)

    model = TinyInterpTransformer(
        vocab_size=20, d_model=32, n_heads=2, n_layers=2, d_ff=64, max_len=16
    )
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-3)
    losses: List[float] = []

    for step in range(steps):
        x_tr, y_tr = make_associative_recall_batch(batch_size, seed=seed + step)
        opt.zero_grad()
        logits = model(x_tr)
        loss = F.cross_entropy(logits[:, -1, :], y_tr)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        preds = model(x_te)[:, -1, :].argmax(dim=-1)
        acc = float((preds == y_te).float().mean().item())
    return model, losses, acc


def demo() -> Dict[str, object]:
    """Train tiny Transformer on Associative Recall and run Circuits, Logit Lens, Patching."""
    print("=" * 72)
    print("Module 09: Mechanistic Interpretability — Circuits, Logit Lens & Patching")
    print("=" * 72)

    model, losses, acc = train_associative_recall_model(steps=260, batch_size=64, seed=42)
    print(
        f"Associative Recall 2-layer Transformer: loss {losses[0]:.4f} -> {losses[-1]:.4f}, "
        f"held-out accuracy = {acc * 100:.1f}%"
    )

    # Clean vs. Corrupt example: query key=4 sits at pos 2, value sits at pos 3 (clean=17, corrupt=12)
    clean_ids = torch.tensor([[1, 15, 4, 17, 8, 11, 4]], dtype=torch.long)
    corrupt_ids = torch.tensor([[1, 15, 4, 12, 8, 11, 4]], dtype=torch.long)
    target_id, foil_id = 17, 12

    # 1. Residual stream decomposition & QK/OV circuit matrices
    components, recon_err = decompose_residual_stream(model, clean_ids)
    circuits = compute_qk_ov_circuits(model, layer_idx=1, head_idx=0)
    print(
        f"Residual stream decomposition: {len(components)} additive terms, "
        f"max exactness error = {recon_err:.2e}"
    )
    print(
        f"Layer-1 Head-0 circuit shapes: W_QK={tuple(circuits['W_QK'].shape)}, "
        f"W_OV={tuple(circuits['W_OV'].shape)}, full_OV={tuple(circuits['full_OV'].shape)}"
    )

    # 2. Logit Lens at final query position (pos=6)
    ll = logit_lens(model, clean_ids)
    print("\nLogit Lens at final query position (expected target token = 17):")
    stage_probs: Dict[str, float] = {}
    for s_i, name in enumerate(ll["stages"]):
        probs_last = ll["probs"][s_i, 0, -1, :]
        top_tok = int(probs_last.argmax().item())
        top_p = float(probs_last[top_tok].item())
        target_p = float(probs_last[target_id].item())
        stage_probs[name] = target_p
        print(
            f"  Stage {name:<8}: top_pred={top_tok:2d} (p={top_p:.3f}) | "
            f"P(target=17) = {target_p:.4f}"
        )

    # 3. Activation Patching (Causal Tracing)
    patch_res = activation_patching(model, clean_ids, corrupt_ids, target_id, foil_id)
    rec = patch_res["recovery_matrix"]
    print(
        f"\nActivation Patching (clean logit_diff={patch_res['clean_logit_diff']:+.2f}, "
        f"corrupt logit_diff={patch_res['corrupt_logit_diff']:+.2f}):"
    )
    print("  Stage     pos0   pos1   pos2   pos3*  pos4   pos5   pos6(query)")
    for s_i, label in enumerate(patch_res["stage_labels"]):
        vals = " ".join(f"{float(rec[s_i, p]):+6.2f}" for p in range(7))
        print(f"  {label:<8} {vals}")

    return {
        "test_acc": acc,
        "recon_err": recon_err,
        "logit_lens_target_probs": stage_probs,
        "clean_logit_diff": patch_res["clean_logit_diff"],
        "corrupt_logit_diff": patch_res["corrupt_logit_diff"],
        "max_recovery": float(rec.max().item()),
    }


if __name__ == "__main__":
    demo()
