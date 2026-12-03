"""Module 04: RNN/LSTM/GRU Cells, Bahdanau & Luong Attention, and Decoding Strategies.

Implements from scratch in PyTorch:
  - VanillaRNNCell, LSTMCellFromScratch, GRUCellFromScratch
  - Bahdanau (Additive) Attention & Luong (Multiplicative: dot, general, concat) Attention
  - Seq2SeqWithAttention Encoder-Decoder trained on a deterministic sequence reversal task
  - Decoding algorithms: Greedy, Beam Search (with Wu et al. length penalty),
    Temperature sampling, Top-k filtering, and Top-p (Nucleus) sampling
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2


class VanillaRNNCell(nn.Module):
    """Elman RNN cell: h_t = tanh(W_ih x_t + W_hh h_{t-1} + b)."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.w_ih = nn.Linear(input_size, hidden_size)
        self.w_hh = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self, x: torch.Tensor, h_prev: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if h_prev is None:
            h_prev = torch.zeros(x.size(0), self.hidden_size, device=x.device, dtype=x.dtype)
        return torch.tanh(self.w_ih(x) + self.w_hh(h_prev))


class LSTMCellFromScratch(nn.Module):
    """Explicit 4-gate LSTM cell (input, forget, cell-candidate, output)."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.w_ih = nn.Linear(input_size, 4 * hidden_size)
        self.w_hh = nn.Linear(hidden_size, 4 * hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if state is None:
            h_prev = torch.zeros(x.size(0), self.hidden_size, device=x.device, dtype=x.dtype)
            c_prev = torch.zeros(x.size(0), self.hidden_size, device=x.device, dtype=x.dtype)
        else:
            h_prev, c_prev = state

        gates = self.w_ih(x) + self.w_hh(h_prev)
        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=-1)
        i = torch.sigmoid(i_gate)
        f = torch.sigmoid(f_gate)
        g = torch.tanh(g_gate)
        o = torch.sigmoid(o_gate)

        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)
        return h_t, c_t


class GRUCellFromScratch(nn.Module):
    """Explicit 2-gate GRU cell (reset r_t, update z_t, candidate n_t)."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.w_ir = nn.Linear(input_size, hidden_size)
        self.w_hr = nn.Linear(hidden_size, hidden_size)
        self.w_iz = nn.Linear(input_size, hidden_size)
        self.w_hz = nn.Linear(hidden_size, hidden_size)
        self.w_in = nn.Linear(input_size, hidden_size)
        self.w_hn = nn.Linear(hidden_size, hidden_size)

    def forward(
        self, x: torch.Tensor, h_prev: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if h_prev is None:
            h_prev = torch.zeros(x.size(0), self.hidden_size, device=x.device, dtype=x.dtype)
        r_t = torch.sigmoid(self.w_ir(x) + self.w_hr(h_prev))
        z_t = torch.sigmoid(self.w_iz(x) + self.w_hz(h_prev))
        n_t = torch.tanh(self.w_in(x) + r_t * self.w_hn(h_prev))
        h_t = (1.0 - z_t) * n_t + z_t * h_prev
        return h_t


class BahdanauAttention(nn.Module):
    """Bahdanau (2015) Additive Attention: e_ti = v^T tanh(W_s s_t + W_h h_i)."""

    def __init__(self, enc_dim: int, dec_dim: int, attn_dim: int) -> None:
        super().__init__()
        self.w_s = nn.Linear(dec_dim, attn_dim, bias=False)
        self.w_h = nn.Linear(enc_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        dec_hidden: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute context vector [B, enc_dim] and attention weights [B, S]."""
        # dec_hidden: [B, dec_dim], enc_outputs: [B, S, enc_dim]
        proj_s = self.w_s(dec_hidden).unsqueeze(1)  # [B, 1, attn_dim]
        proj_h = self.w_h(enc_outputs)  # [B, S, attn_dim]
        scores = self.v(torch.tanh(proj_s + proj_h)).squeeze(-1)  # [B, S]
        if src_mask is not None:
            scores = scores.masked_fill(~src_mask, -1e9)
        attn_weights = F.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)
        return context, attn_weights


class LuongAttention(nn.Module):
    """Luong (2015) Multiplicative Attention supporting dot, general, and concat."""

    def __init__(self, enc_dim: int, dec_dim: int, mode: str = "general") -> None:
        super().__init__()
        if mode not in {"dot", "general", "concat"}:
            raise ValueError("mode must be 'dot', 'general', or 'concat'")
        self.mode = mode
        if mode == "dot" and enc_dim != dec_dim:
            raise ValueError("dot mode requires enc_dim == dec_dim")
        if mode == "general":
            self.w_a = nn.Linear(enc_dim, dec_dim, bias=False)
        elif mode == "concat":
            self.w_a = nn.Linear(enc_dim + dec_dim, dec_dim, bias=False)
            self.v = nn.Linear(dec_dim, 1, bias=False)

    def forward(
        self,
        dec_hidden: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "dot":
            scores = torch.bmm(enc_outputs, dec_hidden.unsqueeze(-1)).squeeze(-1)
        elif self.mode == "general":
            proj = self.w_a(enc_outputs)  # [B, S, dec_dim]
            scores = torch.bmm(proj, dec_hidden.unsqueeze(-1)).squeeze(-1)
        else:
            s_exp = dec_hidden.unsqueeze(1).expand(-1, enc_outputs.size(1), -1)
            scores = self.v(torch.tanh(self.w_a(torch.cat([s_exp, enc_outputs], dim=-1)))).squeeze(-1)

        if src_mask is not None:
            scores = scores.masked_fill(~src_mask, -1e9)
        attn_weights = F.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)
        return context, attn_weights


class Seq2SeqAttention(nn.Module):
    """GRU-based Seq2Seq with pluggable Bahdanau or Luong attention."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        hidden_dim: int = 64,
        attn_type: str = "bahdanau",
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.attn_type = attn_type

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.enc_cell = GRUCellFromScratch(embed_dim, hidden_dim)
        self.dec_cell = GRUCellFromScratch(embed_dim + hidden_dim, hidden_dim)

        if attn_type == "bahdanau":
            self.attention: nn.Module = BahdanauAttention(hidden_dim, hidden_dim, hidden_dim)
        elif attn_type == "luong":
            self.attention = LuongAttention(hidden_dim, hidden_dim, mode="general")
        else:
            raise ValueError("attn_type must be 'bahdanau' or 'luong'")

        self.out_proj = nn.Linear(hidden_dim * 2, vocab_size)

    def encode(self, src_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode source sequence [B, S] into encoder states [B, S, H] and final hidden [B, H]."""
        bsz, src_len = src_ids.shape
        src_mask = src_ids != PAD_ID
        emb = self.embedding(src_ids)
        h = torch.zeros(bsz, self.hidden_dim, device=src_ids.device, dtype=emb.dtype)
        enc_states = []
        for t in range(src_len):
            h_next = self.enc_cell(emb[:, t, :], h)
            mask_t = src_mask[:, t].unsqueeze(-1).float()
            h = mask_t * h_next + (1.0 - mask_t) * h
            enc_states.append(h)
        enc_outputs = torch.stack(enc_states, dim=1)
        return enc_outputs, h, src_mask

    def decode_step(
        self,
        prev_token: torch.Tensor,
        dec_hidden: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one decoder step returning (logits [B, V], next_hidden [B, H], attn [B, S])."""
        emb = self.embedding(prev_token)
        if self.attn_type == "bahdanau":
            context, attn = self.attention(dec_hidden, enc_outputs, src_mask)
            dec_in = torch.cat([emb, context], dim=-1)
            next_hidden = self.dec_cell(dec_in, dec_hidden)
            logits = self.out_proj(torch.cat([next_hidden, context], dim=-1))
        else:
            # Luong computes attention using current decoder hidden state
            zero_ctx = torch.zeros(
                emb.size(0), self.hidden_dim, device=emb.device, dtype=emb.dtype
            )
            next_hidden = self.dec_cell(torch.cat([emb, zero_ctx], dim=-1), dec_hidden)
            context, attn = self.attention(next_hidden, enc_outputs, src_mask)
            logits = self.out_proj(torch.cat([next_hidden, context], dim=-1))
        return logits, next_hidden, attn

    def forward(
        self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced forward pass returning logits [B, T, V] and attn_map [B, T, S]."""
        enc_outputs, dec_h, src_mask = self.encode(src_ids)
        tgt_len = tgt_in_ids.size(1)
        logits_list = []
        attn_list = []
        for t in range(tgt_len):
            logits_t, dec_h, attn_t = self.decode_step(
                tgt_in_ids[:, t], dec_h, enc_outputs, src_mask
            )
            logits_list.append(logits_t)
            attn_list.append(attn_t)
        return torch.stack(logits_list, dim=1), torch.stack(attn_list, dim=1)


# ---------------------------------------------------------------------------
# Decoding Strategies (Greedy, Beam Search, Temperature, Top-k, Top-p)
# ---------------------------------------------------------------------------


def filter_top_k_top_p(
    logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0
) -> torch.Tensor:
    """Apply Top-k and/or Top-p (Nucleus) filtering to a 1-D logits vector."""
    filtered = logits.clone()
    vocab_size = filtered.size(-1)

    if top_k > 0 and top_k < vocab_size:
        kth_val = torch.topk(filtered, top_k).values[..., -1, None]
        filtered = filtered.masked_fill(filtered < kth_val, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Keep first token exceeding top_p so at least 1 token remains valid
        remove_mask = cumulative_probs > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False

        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        filtered = torch.full_like(filtered, float("-inf"))
        filtered.scatter_(-1, sorted_indices, sorted_logits)

    return filtered


@torch.no_grad()
def greedy_decode(
    model: Seq2SeqAttention,
    src_ids: torch.Tensor,
    max_len: int = 12,
) -> Tuple[List[int], torch.Tensor]:
    """Greedy decoding for a single example [1, S]."""
    enc_outputs, dec_h, src_mask = model.encode(src_ids)
    token = torch.tensor([BOS_ID], dtype=torch.long, device=src_ids.device)
    generated: List[int] = []
    attns: List[torch.Tensor] = []

    for _ in range(max_len):
        logits, dec_h, attn = model.decode_step(token, dec_h, enc_outputs, src_mask)
        next_id = int(torch.argmax(logits[0]).item())
        attns.append(attn[0])
        if next_id == EOS_ID:
            break
        generated.append(next_id)
        token = torch.tensor([next_id], dtype=torch.long, device=src_ids.device)

    attn_matrix = torch.stack(attns, dim=0) if attns else torch.zeros(0, src_ids.size(1))
    return generated, attn_matrix


@torch.no_grad()
def beam_search_decode(
    model: Seq2SeqAttention,
    src_ids: torch.Tensor,
    beam_size: int = 4,
    max_len: int = 12,
    length_penalty_alpha: float = 0.6,
) -> Tuple[List[int], float]:
    """Beam search decoding with Wu et al. (2016) length penalty ((5 + |y|) / 6)^alpha."""
    enc_outputs, dec_h, src_mask = model.encode(src_ids)

    def length_penalty(length: int) -> float:
        return ((5.0 + max(length, 1)) / 6.0) ** length_penalty_alpha

    # Each hypothesis: (raw_logprob, token_list, hidden_state, is_finished)
    beams: List[Tuple[float, List[int], torch.Tensor, bool]] = [
        (0.0, [BOS_ID], dec_h, False)
    ]

    for _ in range(max_len):
        candidates: List[Tuple[float, List[int], torch.Tensor, bool]] = []
        all_finished = True

        for logp, seq, h_state, finished in beams:
            if finished:
                candidates.append((logp, seq, h_state, True))
                continue
            all_finished = False
            prev_tok = torch.tensor([seq[-1]], dtype=torch.long, device=src_ids.device)
            logits, next_h, _ = model.decode_step(prev_tok, h_state, enc_outputs, src_mask)
            log_probs = F.log_softmax(logits[0], dim=-1)
            top_lp, top_ids = torch.topk(log_probs, k=beam_size)
            for lp, tid in zip(top_lp.tolist(), top_ids.tolist()):
                is_end = tid == EOS_ID
                candidates.append((logp + lp, seq + [tid], next_h, is_end))

        if all_finished:
            break

        # Rank by length-normalized score
        candidates.sort(
            key=lambda c: c[0] / length_penalty(len(c[1]) - 1),
            reverse=True,
        )
        beams = candidates[:beam_size]

    best_logp, best_seq, _, _ = max(
        beams, key=lambda c: c[0] / length_penalty(len(c[1]) - 1)
    )
    cleaned = [t for t in best_seq[1:] if t != EOS_ID]
    norm_score = best_logp / length_penalty(len(cleaned))
    return cleaned, norm_score


@torch.no_grad()
def sample_decode(
    model: Seq2SeqAttention,
    src_ids: torch.Tensor,
    max_len: int = 12,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 42,
) -> List[int]:
    """Stochastic decoding supporting Temperature, Top-k, and Top-p (Nucleus) sampling."""
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    gen = torch.Generator(device=src_ids.device).manual_seed(seed)

    enc_outputs, dec_h, src_mask = model.encode(src_ids)
    token = torch.tensor([BOS_ID], dtype=torch.long, device=src_ids.device)
    generated: List[int] = []

    for _ in range(max_len):
        logits, dec_h, _ = model.decode_step(token, dec_h, enc_outputs, src_mask)
        scaled = logits[0] / temperature
        filtered = filter_top_k_top_p(scaled, top_k=top_k, top_p=top_p)
        probs = F.softmax(filtered, dim=-1)
        next_id = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
        if next_id == EOS_ID:
            break
        generated.append(next_id)
        token = torch.tensor([next_id], dtype=torch.long, device=src_ids.device)

    return generated


def make_reversal_dataset(
    num_samples: int = 240, seq_len: int = 5, vocab_size: int = 13, seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create synthetic sequence reversal dataset (tokens in 3..vocab_size-1)."""
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(3, vocab_size, (num_samples, seq_len), generator=g)
    rev = torch.flip(src, dims=[1])
    bos = torch.full((num_samples, 1), BOS_ID, dtype=torch.long)
    eos = torch.full((num_samples, 1), EOS_ID, dtype=torch.long)
    tgt_in = torch.cat([bos, rev], dim=1)
    tgt_out = torch.cat([rev, eos], dim=1)
    return src, tgt_in, tgt_out


def train_seq2seq_reversal(
    attn_type: str = "bahdanau", epochs: int = 110, seed: int = 42
) -> Tuple[Seq2SeqAttention, List[float], float]:
    """Train Seq2SeqAttention on 5-token reversal and return model, loss curve, test accuracy."""
    torch.manual_seed(seed)
    vocab_size = 13
    src_tr, tin_tr, tout_tr = make_reversal_dataset(360, seq_len=5, vocab_size=vocab_size, seed=seed)
    src_te, _, tout_te = make_reversal_dataset(50, seq_len=5, vocab_size=vocab_size, seed=seed + 100)

    model = Seq2SeqAttention(vocab_size=vocab_size, embed_dim=24, hidden_dim=48, attn_type=attn_type)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    losses: List[float] = []

    for _ in range(epochs):
        opt.zero_grad()
        logits, _ = model(src_tr, tin_tr)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), tout_tr.reshape(-1), ignore_index=PAD_ID)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    # Evaluate exact-match greedy accuracy on held-out sequences
    model.eval()
    correct = 0
    for i in range(src_te.size(0)):
        pred, _ = greedy_decode(model, src_te[i : i + 1], max_len=8)
        gold = tout_te[i, :-1].tolist()
        if pred == gold:
            correct += 1
    acc = correct / src_te.size(0)
    return model, losses, acc


def demo() -> Dict[str, object]:
    """Verify RNN/LSTM/GRU cells, train Bahdanau & Luong Seq2Seq, and compare decoders."""
    print("=" * 72)
    print("Module 04: RNN/LSTM/GRU Cells, Bahdanau/Luong Attention & Decoding")
    print("=" * 72)

    torch.manual_seed(42)
    x = torch.randn(2, 16)
    rnn_h = VanillaRNNCell(16, 32)(x)
    lstm_h, lstm_c = LSTMCellFromScratch(16, 32)(x)
    gru_h = GRUCellFromScratch(16, 32)(x)
    print(
        f"Custom cell output shapes: RNN={tuple(rnn_h.shape)}, "
        f"LSTM=(h:{tuple(lstm_h.shape)}, c:{tuple(lstm_c.shape)}), GRU={tuple(gru_h.shape)}"
    )

    bah_model, bah_losses, bah_acc = train_seq2seq_reversal("bahdanau", epochs=90, seed=42)
    luo_model, luo_losses, luo_acc = train_seq2seq_reversal("luong", epochs=90, seed=42)
    print(
        f"Bahdanau Seq2Seq reversal: loss {bah_losses[0]:.4f} -> {bah_losses[-1]:.4f} | "
        f"held-out exact-match = {bah_acc * 100:.1f}%"
    )
    print(
        f"Luong    Seq2Seq reversal: loss {luo_losses[0]:.4f} -> {luo_losses[-1]:.4f} | "
        f"held-out exact-match = {luo_acc * 100:.1f}%"
    )

    sample_src = torch.tensor([[3, 7, 11, 5, 9]], dtype=torch.long)
    greedy_out, attn_mat = greedy_decode(bah_model, sample_src, max_len=8)
    beam_out, beam_score = beam_search_decode(
        bah_model, sample_src, beam_size=4, max_len=8, length_penalty_alpha=0.6
    )
    temp_low = sample_decode(bah_model, sample_src, max_len=8, temperature=0.3, seed=7)
    topk_out = sample_decode(bah_model, sample_src, max_len=8, temperature=1.0, top_k=2, seed=7)
    topp_out = sample_decode(bah_model, sample_src, max_len=8, temperature=1.0, top_p=0.9, seed=7)

    peak_src_positions = attn_mat[:5].argmax(dim=-1).tolist()
    print(f"\nSample source sequence:      {sample_src[0].tolist()} (expected reverse: [9, 5, 11, 7, 3])")
    print(f"  Greedy decode:             {greedy_out}")
    print(f"  Beam search (k=4, a=0.6):  {beam_out} (norm_score={beam_score:.4f})")
    print(f"  Temperature sampling (0.3):{temp_low}")
    print(f"  Top-k sampling (k=2):      {topk_out}")
    print(f"  Top-p nucleus (p=0.9):     {topp_out}")
    print(f"  Bahdanau peak src alignment (steps 0..4): {peak_src_positions}")

    return {
        "bahdanau_acc": bah_acc,
        "luong_acc": luo_acc,
        "bahdanau_end_loss": bah_losses[-1],
        "luong_end_loss": luo_losses[-1],
        "greedy_out": greedy_out,
        "beam_out": beam_out,
        "peak_alignment": peak_src_positions,
    }


if __name__ == "__main__":
    demo()
