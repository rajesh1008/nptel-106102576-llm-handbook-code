"""Module 02: Dense Word Embeddings — Word2Vec (SGNS) & GloVe from Scratch.

Implements:
  - Skip-gram with Negative Sampling (Word2Vec SGNS) in PyTorch with unigram^0.75 noise
  - GloVe weighted least-squares co-occurrence matrix factorization in PyTorch
  - Cosine similarity, nearest-neighbor lookup, and 3CosAdd analogy arithmetic

Runs deterministically offline on an embedded semantic mini-corpus with clear
royalty/gender and country/capital structure.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEMANTIC_CORPUS: List[str] = [
    # Royalty & gender cluster
    "king rules the royal palace with crown",
    "queen rules the royal palace with crown",
    "king is a royal man in the palace",
    "queen is a royal woman in the palace",
    "prince is a young royal man in the palace",
    "princess is a young royal woman in the palace",
    "man and woman live near the royal kingdom",
    "king and queen lead the ancient kingdom",
    "prince and princess belong to the royal family",
    "the royal crown belongs to the king and queen",
    "man works in the kingdom while king governs",
    "woman works in the kingdom while queen governs",
    # Geography: countries & capitals cluster
    "paris is the capital city of france in europe",
    "berlin is the capital city of germany in europe",
    "rome is the capital city of italy in europe",
    "tokyo is the capital city of japan in asia",
    "delhi is the capital city of india in asia",
    "france germany and italy are nations in europe",
    "japan and india are nations in asia",
    "paris berlin and rome are european capital cities",
    "tokyo and delhi are asian capital cities",
    # Machine learning & NLP cluster
    "transformer neural network uses multi head attention",
    "language model trains neural embeddings on text corpus",
    "attention computes query key value vectors in transformer",
    "embeddings represent dense semantic vectors for words",
    "neural network learns word vectors from context windows",
] * 8  # Repeat to strengthen co-occurrence statistics cleanly


def build_vocab_and_tokens(
    sentences: Sequence[str],
) -> Tuple[Dict[str, int], Dict[int, str], List[List[int]], Counter[int]]:
    """Build word<->id mappings and integer-encoded corpus."""
    word_counts: Counter[str] = Counter()
    tokenized = [s.strip().lower().split() for s in sentences]
    for toks in tokenized:
        word_counts.update(toks)

    # Sort deterministically by (-freq, word)
    sorted_words = sorted(word_counts.keys(), key=lambda w: (-word_counts[w], w))
    word2idx = {w: i for i, w in enumerate(sorted_words)}
    idx2word = {i: w for w, i in word2idx.items()}
    encoded = [[word2idx[w] for w in toks] for toks in tokenized]
    id_counts = Counter(idx for seq in encoded for idx in seq)
    return word2idx, idx2word, encoded, id_counts


def generate_skipgram_pairs(
    encoded_corpus: Sequence[Sequence[int]], window_size: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (center, context) training pairs within +/- window_size."""
    centers: List[int] = []
    contexts: List[int] = []
    for seq in encoded_corpus:
        n = len(seq)
        for i, c in enumerate(seq):
            left = max(0, i - window_size)
            right = min(n, i + window_size + 1)
            for j in range(left, right):
                if i != j:
                    centers.append(c)
                    contexts.append(seq[j])
    return np.array(centers, dtype=np.int64), np.array(contexts, dtype=np.int64)


def build_cooccurrence_matrix(
    encoded_corpus: Sequence[Sequence[int]], window_size: int = 3
) -> List[Tuple[int, int, float]]:
    """Build symmetric distance-weighted co-occurrence entries (i, j, X_ij)."""
    cooc: Dict[Tuple[int, int], float] = defaultdict(float)
    for seq in encoded_corpus:
        n = len(seq)
        for i, wi in enumerate(seq):
            left = max(0, i - window_size)
            right = min(n, i + window_size + 1)
            for j in range(left, right):
                if i == j:
                    continue
                dist = abs(i - j)
                cooc[(wi, seq[j])] += 1.0 / dist
    return sorted((i, j, val) for (i, j), val in cooc.items())


class SkipGramNS(nn.Module):
    """Word2Vec Skip-gram with Negative Sampling (Mikolov et al., 2013)."""

    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.in_embed = nn.Embedding(vocab_size, embed_dim)
        self.out_embed = nn.Embedding(vocab_size, embed_dim)
        bound = 0.5 / embed_dim
        nn.init.uniform_(self.in_embed.weight, -bound, bound)
        nn.init.zeros_(self.out_embed.weight)

    def forward(
        self,
        center_ids: torch.Tensor,
        pos_context_ids: torch.Tensor,
        neg_context_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mean SGNS negative log-likelihood loss.

        Args:
            center_ids: [B]
            pos_context_ids: [B]
            neg_context_ids: [B, K]
        """
        v_c = self.in_embed(center_ids)  # [B, D]
        u_o = self.out_embed(pos_context_ids)  # [B, D]
        u_neg = self.out_embed(neg_context_ids)  # [B, K, D]

        pos_dot = (v_c * u_o).sum(dim=-1)  # [B]
        pos_loss = -F.logsigmoid(pos_dot)

        neg_dot = torch.bmm(u_neg, v_c.unsqueeze(-1)).squeeze(-1)  # [B, K]
        neg_loss = -F.logsigmoid(-neg_dot).sum(dim=-1)  # [B]
        return (pos_loss + neg_loss).mean()

    @torch.no_grad()
    def get_embeddings(self) -> torch.Tensor:
        """Return combined (input + output) word embeddings."""
        return (self.in_embed.weight + self.out_embed.weight).detach().clone()


class GloVe(nn.Module):
    """Global Vectors for Word Representation (Pennington et al., 2014)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        x_max: float = 20.0,
        alpha: float = 0.75,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.x_max = x_max
        self.alpha = alpha

        self.w_embed = nn.Embedding(vocab_size, embed_dim)
        self.c_embed = nn.Embedding(vocab_size, embed_dim)
        self.w_bias = nn.Embedding(vocab_size, 1)
        self.c_bias = nn.Embedding(vocab_size, 1)

        bound = 0.5 / math.sqrt(embed_dim)
        nn.init.uniform_(self.w_embed.weight, -bound, bound)
        nn.init.uniform_(self.c_embed.weight, -bound, bound)
        nn.init.zeros_(self.w_bias.weight)
        nn.init.zeros_(self.c_bias.weight)

    def weighting(self, x_ij: torch.Tensor) -> torch.Tensor:
        """GloVe weighting function f(X_ij) = min(1, (X_ij / x_max)^alpha)."""
        return torch.clamp((x_ij / self.x_max) ** self.alpha, max=1.0)

    def forward(
        self, i_ids: torch.Tensor, j_ids: torch.Tensor, x_ij: torch.Tensor
    ) -> torch.Tensor:
        """Compute GloVe weighted least-squares loss."""
        w_i = self.w_embed(i_ids)
        c_j = self.c_embed(j_ids)
        b_i = self.w_bias(i_ids).squeeze(-1)
        b_j = self.c_bias(j_ids).squeeze(-1)

        dot = (w_i * c_j).sum(dim=-1)
        diff = dot + b_i + b_j - torch.log(x_ij)
        weights = self.weighting(x_ij)
        return (weights * (diff ** 2)).mean()

    @torch.no_grad()
    def get_embeddings(self) -> torch.Tensor:
        """Standard GloVe practice: W + W_tilde."""
        return (self.w_embed.weight + self.c_embed.weight).detach().clone()


def train_skipgram_ns(
    encoded_corpus: Sequence[Sequence[int]],
    id_counts: Counter[int],
    vocab_size: int,
    embed_dim: int = 32,
    window_size: int = 3,
    num_negatives: int = 5,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 0.02,
    seed: int = 42,
) -> Tuple[SkipGramNS, List[float]]:
    """Train Word2Vec SGNS deterministically and return model + epoch loss history."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    centers, contexts = generate_skipgram_pairs(encoded_corpus, window_size=window_size)
    freqs = np.array([id_counts[i] for i in range(vocab_size)], dtype=np.float64)
    noise_probs = freqs ** 0.75
    noise_probs /= noise_probs.sum()

    model = SkipGramNS(vocab_size, embed_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history: List[float] = []

    n_pairs = len(centers)
    for _ in range(epochs):
        perm = rng.permutation(n_pairs)
        c_shuf = centers[perm]
        o_shuf = contexts[perm]
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_pairs, batch_size):
            end = min(start + batch_size, n_pairs)
            bc = torch.from_numpy(c_shuf[start:end])
            bo = torch.from_numpy(o_shuf[start:end])
            negs = rng.choice(vocab_size, size=(end - start, num_negatives), p=noise_probs)
            bneg = torch.from_numpy(negs.astype(np.int64))

            optimizer.zero_grad()
            loss = model(bc, bo, bneg)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        loss_history.append(epoch_loss / max(n_batches, 1))

    return model, loss_history


def train_glove(
    encoded_corpus: Sequence[Sequence[int]],
    vocab_size: int,
    embed_dim: int = 32,
    window_size: int = 3,
    epochs: int = 120,
    lr: float = 0.05,
    seed: int = 42,
) -> Tuple[GloVe, List[float]]:
    """Train GloVe via full-batch Adam over non-zero co-occurrence entries."""
    torch.manual_seed(seed)
    entries = build_cooccurrence_matrix(encoded_corpus, window_size=window_size)
    i_t = torch.tensor([e[0] for e in entries], dtype=torch.long)
    j_t = torch.tensor([e[1] for e in entries], dtype=torch.long)
    x_t = torch.tensor([e[2] for e in entries], dtype=torch.float32)

    model = GloVe(vocab_size, embed_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history: List[float] = []

    for _ in range(epochs):
        optimizer.zero_grad()
        loss = model(i_t, j_t, x_t)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    return model, loss_history


def cosine_similarity(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-8) -> float:
    """Compute cosine similarity between two 1-D embedding vectors."""
    return float(torch.dot(u, v) / (u.norm() * v.norm() + eps))


def most_similar(
    word: str,
    embeddings: torch.Tensor,
    word2idx: Dict[str, int],
    idx2word: Dict[int, str],
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """Find top-k nearest neighbors by cosine similarity."""
    idx = word2idx[word]
    normed = F.normalize(embeddings, p=2, dim=-1)
    sims = normed @ normed[idx]
    sims[idx] = -2.0  # exclude self
    vals, indices = torch.topk(sims, k=min(top_k, len(word2idx) - 1))
    return [(idx2word[int(i)], float(v)) for v, i in zip(vals, indices)]


def solve_analogy(
    a: str,
    b: str,
    c: str,
    embeddings: torch.Tensor,
    word2idx: Dict[str, int],
    idx2word: Dict[int, str],
    top_k: int = 3,
) -> List[Tuple[str, float]]:
    """Solve analogy 'a is to b as c is to ?' via 3CosAdd: argmax cos(x, b - a + c)."""
    normed = F.normalize(embeddings, p=2, dim=-1)
    target = normed[word2idx[b]] - normed[word2idx[a]] + normed[word2idx[c]]
    target = F.normalize(target, p=2, dim=-1)
    sims = normed @ target
    for w in (a, b, c):
        sims[word2idx[w]] = -2.0
    vals, indices = torch.topk(sims, k=top_k)
    return [(idx2word[int(i)], float(v)) for v, i in zip(vals, indices)]


def demo() -> Dict[str, object]:
    """Train Word2Vec SGNS & GloVe on the embedded corpus and inspect similarities/analogies."""
    print("=" * 72)
    print("Module 02: Word Embeddings — Word2Vec (SGNS) & GloVe")
    print("=" * 72)

    word2idx, idx2word, encoded, id_counts = build_vocab_and_tokens(SEMANTIC_CORPUS)
    vocab_size = len(word2idx)
    print(f"Vocabulary size: {vocab_size}, Sentences: {len(encoded)}")

    sgns_model, sgns_losses = train_skipgram_ns(
        encoded, id_counts, vocab_size, embed_dim=32, epochs=50, seed=42
    )
    glove_model, glove_losses = train_glove(
        encoded, vocab_size, embed_dim=32, epochs=150, seed=42
    )

    print(
        f"Word2Vec SGNS loss: start={sgns_losses[0]:.4f} -> end={sgns_losses[-1]:.4f}"
    )
    print(
        f"GloVe WLS loss:     start={glove_losses[0]:.4f} -> end={glove_losses[-1]:.4f}"
    )

    sgns_emb = sgns_model.get_embeddings()
    glove_emb = glove_model.get_embeddings()

    print("\nNearest neighbors (GloVe embeddings):")
    for query in ("king", "paris", "transformer"):
        nbrs = most_similar(query, glove_emb, word2idx, idx2word, top_k=4)
        nbr_str = ", ".join(f"{w} ({s:.3f})" for w, s in nbrs)
        print(f"  {query:<12} -> {nbr_str}")

    print("\nCosine similarities (Word2Vec SGNS vs GloVe):")
    pairs = [("king", "queen"), ("paris", "berlin"), ("king", "transformer")]
    for w1, w2 in pairs:
        s_w2v = cosine_similarity(sgns_emb[word2idx[w1]], sgns_emb[word2idx[w2]])
        s_glv = cosine_similarity(glove_emb[word2idx[w1]], glove_emb[word2idx[w2]])
        print(f"  cos({w1:<11}, {w2:<11}) | SGNS={s_w2v:+.3f} | GloVe={s_glv:+.3f}")

    print("\nAnalogy arithmetic (GloVe 3CosAdd):")
    analogies = [
        ("man", "king", "woman"),
        ("france", "paris", "germany"),
        ("japan", "tokyo", "india"),
    ]
    analogy_out: Dict[str, List[Tuple[str, float]]] = {}
    for a, b, c in analogies:
        preds = solve_analogy(a, b, c, glove_emb, word2idx, idx2word, top_k=3)
        analogy_out[f"{a}:{b}::{c}:?"] = preds
        pred_str = ", ".join(f"{w} ({s:.3f})" for w, s in preds)
        print(f"  {a} : {b} :: {c} : ?  ->  {pred_str}")

    return {
        "vocab_size": vocab_size,
        "sgns_start_loss": sgns_losses[0],
        "sgns_end_loss": sgns_losses[-1],
        "glove_start_loss": glove_losses[0],
        "glove_end_loss": glove_losses[-1],
        "analogies": analogy_out,
    }


if __name__ == "__main__":
    demo()
