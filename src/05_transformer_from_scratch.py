"""Module 05: Transformer Architecture from Scratch in PyTorch.

Implements both Decoder-Only (GPT/LLaMA-style) and Encoder-Decoder Transformers:
  - Scaled Dot-Product Attention & Multi-Head Attention
  - Sinusoidal Positional Encoding (Vaswani et al., 2017)
  - Rotary Position Embeddings — RoPE (Su et al., 2021)
  - Pre-LN LayerNorm & RMSNorm (Zhang & Sennrich, 2019)
  - Standard GELU FFN & SwiGLU FFN (Shazeer, 2020)
  - Causal Attention Masking
  - Verified end-to-end training of GPTModel on a sequence reversal task
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization: x * g / sqrt(mean(x^2) + eps)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encodings PE(pos, 2i) = sin(pos / 10000^(2i/d))."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Position Embeddings (RoPE) operating on head-dimension pairs."""

    def __init__(self, head_dim: int, max_len: int = 512, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim")
        self.head_dim = head_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [max_len, head_dim // 2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_len, head_dim]
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])  # [1, 1, T, D]
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.size(-1) // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    def apply(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to q, k of shape [B, H, T, head_dim]."""
        seq_len_q = q.size(2)
        seq_len_k = k.size(2)
        cos_q = self.cos_cached[:, :, :seq_len_q, :]
        sin_q = self.sin_cached[:, :, :seq_len_q, :]
        cos_k = self.cos_cached[:, :, :seq_len_k, :]
        sin_k = self.sin_cached[:, :, :seq_len_k, :]
        q_rot = (q * cos_q) + (self._rotate_half(q) * sin_q)
        k_rot = (k * cos_k) + (self._rotate_half(k) * sin_k)
        return q_rot, k_rot


class ScaledDotProductAttention(nn.Module):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + mask) V."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, v)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention with optional RoPE and causal/padding masks."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        use_rope: bool = False,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.attn = ScaledDotProductAttention(dropout=dropout)
        self.rope = RotaryPositionalEmbedding(self.head_dim, max_len=max_len) if use_rope else None

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, t_q, _ = q_in.shape
        t_k = k_in.size(1)

        q = self.w_q(q_in).view(bsz, t_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(k_in).view(bsz, t_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(v_in).view(bsz, t_k, self.n_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q, k = self.rope.apply(q, k)

        out, attn_weights = self.attn(q, k, v, mask=mask)
        out = out.transpose(1, 2).contiguous().view(bsz, t_q, self.d_model)
        return self.w_o(out), attn_weights


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: W_down (SiLU(W_gate x) * W_up x)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class GELUFFN(nn.Module):
    """Standard 2-layer Transformer FFN with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Lower-triangular causal mask of shape [1, 1, T, T] (1 = keep, 0 = mask)."""
    return torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)


class GPTDecoderBlock(nn.Module):
    """Pre-LN Decoder-Only Transformer Block (supports RMSNorm/LayerNorm & SwiGLU/GELU)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        use_rmsnorm: bool = True,
        use_swiglu: bool = True,
        use_rope: bool = True,
        max_len: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        norm_cls = RMSNorm if use_rmsnorm else nn.LayerNorm
        self.norm1 = norm_cls(d_model)
        self.attn = MultiHeadAttention(
            d_model, n_heads, dropout=dropout, use_rope=use_rope, max_len=max_len
        )
        self.norm2 = norm_cls(d_model)
        self.ffn = SwiGLU(d_model, d_ff) if use_swiglu else GELUFFN(d_model, d_ff, dropout)

    def forward(
        self, x: torch.Tensor, causal_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.norm1(x)
        attn_out, attn_w = self.attn(h, h, h, mask=causal_mask)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_w


class GPTModel(nn.Module):
    """Decoder-only Causal Language Model (GPT / LLaMA style)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        max_len: int = 128,
        use_rmsnorm: bool = True,
        use_swiglu: bool = True,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.use_rope = use_rope

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = None if use_rope else SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.blocks = nn.ModuleList(
            [
                GPTDecoderBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    use_rmsnorm=use_rmsnorm,
                    use_swiglu=use_swiglu,
                    use_rope=use_rope,
                    max_len=max_len,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model) if use_rmsnorm else nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self, input_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = self.tok_emb(input_ids)
        if self.pos_enc is not None:
            x = self.pos_enc(x)
        mask = make_causal_mask(input_ids.size(1), input_ids.device)
        attns: List[torch.Tensor] = []
        for blk in self.blocks:
            x, attn_w = blk(x, mask)
            attns.append(attn_w)
        logits = self.lm_head(self.final_norm(x))
        return logits, attns

    @torch.no_grad()
    def generate_greedy(self, prompt_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        ids = prompt_ids.clone()
        for _ in range(max_new_tokens):
            logits, _ = self.forward(ids[:, -self.max_len :])
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, next_tok], dim=1)
        return ids


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer Encoder Block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, use_rope=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = GELUFFN(d_model, d_ff)

    def forward(
        self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.self_attn(h, h, h, mask=src_mask)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerDecoderBlock(nn.Module):
    """Pre-LN Transformer Encoder-Decoder Block (Causal Self-Attn + Cross-Attn + FFN)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, use_rope=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, use_rope=False)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = GELUFFN(d_model, d_ff)

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm1(y)
        sa_out, _ = self.self_attn(h, h, h, mask=tgt_mask)
        y = y + sa_out
        ca_out, _ = self.cross_attn(self.norm2(y), memory, memory, mask=src_mask)
        y = y + ca_out
        y = y + self.ffn(self.norm3(y))
        return y


class EncoderDecoderTransformer(nn.Module):
    """Full Encoder-Decoder Transformer (Vaswani et al., 2017, Pre-LN variant)."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_enc_layers: int = 2,
        n_dec_layers: int = 2,
        d_ff: int = 128,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.src_emb = nn.Embedding(src_vocab_size, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.encoder = nn.ModuleList(
            [TransformerEncoderBlock(d_model, n_heads, d_ff) for _ in range(n_enc_layers)]
        )
        self.decoder = nn.ModuleList(
            [TransformerDecoderBlock(d_model, n_heads, d_ff) for _ in range(n_dec_layers)]
        )
        self.enc_norm = nn.LayerNorm(d_model)
        self.dec_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, tgt_vocab_size)

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        memory = self.pos_enc(self.src_emb(src_ids))
        for enc_blk in self.encoder:
            memory = enc_blk(memory, src_mask=src_mask)
        memory = self.enc_norm(memory)

        y = self.pos_enc(self.tgt_emb(tgt_ids))
        tgt_mask = make_causal_mask(tgt_ids.size(1), tgt_ids.device)
        for dec_blk in self.decoder:
            y = dec_blk(y, memory, tgt_mask=tgt_mask, src_mask=src_mask)
        return self.out_proj(self.dec_norm(y))


def make_gpt_reversal_batch(
    num_samples: int, seq_len: int = 4, vocab_size: int = 12, sep_id: int = 1, seed: int = 42
) -> torch.Tensor:
    """Build sequences [x_0, ..., x_{L-1}, SEP, x_{L-1}, ..., x_0] for causal GPT training."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(2, vocab_size, (num_samples, seq_len), generator=g)
    sep = torch.full((num_samples, 1), sep_id, dtype=torch.long)
    rev = torch.flip(x, dims=[1])
    return torch.cat([x, sep, rev], dim=1)


def train_gpt_reversal(
    seq_len: int = 4, steps: int = 240, batch_size: int = 64, seed: int = 42
) -> Tuple[GPTModel, List[float], float]:
    """Train GPTModel (RoPE + RMSNorm + SwiGLU) end-to-end on online sequence reversal batches."""
    torch.manual_seed(seed)
    vocab_size = 12
    sep_id = 1
    test_seqs = make_gpt_reversal_batch(100, seq_len=seq_len, vocab_size=vocab_size, sep_id=sep_id, seed=seed + 999)

    model = GPTModel(
        vocab_size=vocab_size,
        d_model=48,
        n_heads=4,
        n_layers=2,
        d_ff=96,
        max_len=32,
        use_rmsnorm=True,
        use_swiglu=True,
        use_rope=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-2)
    losses: List[float] = []

    for step in range(steps):
        train_seqs = make_gpt_reversal_batch(
            batch_size, seq_len=seq_len, vocab_size=vocab_size, sep_id=sep_id, seed=seed + step
        )
        opt.zero_grad()
        inp = train_seqs[:, :-1]
        tgt = train_seqs[:, 1:]
        logits, _ = model(inp)
        # Compute loss strictly on the post-SEP target tokens (indices seq_len .. end)
        pred_logits = logits[:, seq_len:, :].reshape(-1, vocab_size)
        gold_tokens = tgt[:, seq_len:].reshape(-1)
        loss = F.cross_entropy(pred_logits, gold_tokens)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    model.eval()
    prompts = test_seqs[:, : seq_len + 1]  # [x_0..x_{L-1}, SEP]
    generated = model.generate_greedy(prompts, max_new_tokens=seq_len)
    pred_rev = generated[:, seq_len + 1 :]
    gold_rev = test_seqs[:, seq_len + 1 :]
    exact_match = float((pred_rev == gold_rev).all(dim=1).float().mean().item())
    return model, losses, exact_match


def demo() -> Dict[str, object]:
    """Train GPTModel on sequence reversal and verify EncoderDecoderTransformer."""
    print("=" * 72)
    print("Module 05: Transformer Architecture from Scratch (GPT & Enc-Dec)")
    print("=" * 72)

    gpt, losses, exact_acc = train_gpt_reversal(seq_len=4, steps=240, batch_size=64, seed=42)
    n_params = sum(p.numel() for p in gpt.parameters())
    print(f"GPTModel (RoPE + RMSNorm + SwiGLU): {n_params:,} parameters")
    print(f"Reversal training loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"Held-out 4-token sequence reversal exact-match accuracy: {exact_acc * 100:.1f}%")

    sample_prompt = torch.tensor([[2, 9, 4, 7, 1]], dtype=torch.long)  # 1 = SEP
    sample_gen = gpt.generate_greedy(sample_prompt, max_new_tokens=4)[0].tolist()
    print(f"Sample prompt [2, 9, 4, 7, SEP] -> generated: {sample_gen} (target suffix: [7, 4, 9, 2])")

    # Verify Encoder-Decoder Transformer forward + gradient flow
    torch.manual_seed(42)
    enc_dec = EncoderDecoderTransformer(
        src_vocab_size=20, tgt_vocab_size=20, d_model=32, n_heads=4, n_enc_layers=2, n_dec_layers=2, d_ff=64
    )
    src = torch.randint(0, 20, (2, 6))
    tgt = torch.randint(0, 20, (2, 5))
    ed_logits = enc_dec(src, tgt)
    ed_loss = ed_logits.pow(2).mean()
    ed_loss.backward()
    grad_norm = math.sqrt(sum(p.grad.pow(2).sum().item() for p in enc_dec.parameters() if p.grad is not None))
    print(
        f"EncoderDecoderTransformer verified: logits shape={tuple(ed_logits.shape)}, "
        f"backward grad L2 norm={grad_norm:.4f}"
    )

    return {
        "gpt_params": n_params,
        "start_loss": losses[0],
        "end_loss": losses[-1],
        "reversal_exact_acc": exact_acc,
        "sample_gen": sample_gen,
        "enc_dec_logits_shape": tuple(ed_logits.shape),
    }


if __name__ == "__main__":
    demo()
