"""Module 08: Hybrid RAG (BM25 + Dense + RRF) & Knowledge Graph Completion.

Implements from scratch:
  - Okapi BM25 sparse lexical retriever
  - Dense semantic retriever via deterministic TF-IDF + Truncated SVD embeddings
  - HybridRAGRetriever combining BM25 & Dense via Reciprocal Rank Fusion (RRF)
  - Four Knowledge Graph Embedding models in PyTorch:
      * TransE   (Bordes et al., 2013):  -||h + r - t||_p
      * RotatE   (Sun et al., 2019):     -||h o r - t||_p in C^d with |r_i| = 1
      * DistMult (Yang et al., 2015):    <h, r, t>
      * ComplEx  (Trouillon et al., 2016): Re(<h, r, conj(t)>) in C^d
  - Filtered MRR, Hits@1, Hits@3, Hits@10 evaluation on a mini benchmark KG
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Part 1: Hybrid RAG (BM25 + Dense Vector + Reciprocal Rank Fusion)
# ---------------------------------------------------------------------------

RAG_DOCUMENTS: List[Tuple[str, str]] = [
    ("doc_bpe", "Byte pair encoding iteratively merges the most frequent adjacent character or subword pairs to compress text vocabulary."),
    ("doc_rope", "Rotary position embeddings rotate query and key vector pairs by position dependent angles to encode relative token distance."),
    ("doc_lora", "Low rank adaptation freezes pretrained transformer weights and injects trainable rank r matrices B and A for efficient fine tuning."),
    ("doc_quant", "Post training quantization maps floating point weights to int8 absmax or group wise int4 formats to reduce GPU memory."),
    ("doc_dpo", "Direct preference optimization removes the explicit reward model and optimizes a closed form logistic loss on chosen and rejected responses."),
    ("doc_rlhf", "Reinforcement learning from human feedback trains a Bradley Terry reward model and optimizes the language model policy with PPO and KL penalty."),
    ("doc_bm25", "Okapi BM25 scores lexical term overlap using inverse document frequency saturation and document length normalization."),
    ("doc_rrf", "Reciprocal rank fusion combines ranked retrieval lists from sparse lexical BM25 and dense semantic vector search using one over k plus rank."),
    ("doc_transe", "TransE models knowledge graph relations as vector translations where head embedding plus relation embedding approximates tail embedding."),
    ("doc_rotate", "RotatE represents each relation as a complex space phase rotation enabling modeling of symmetry antisymmetry inversion and composition."),
    ("doc_logitlens", "Logit lens projects intermediate transformer residual stream states through the final normalization and unembedding matrix to inspect early predictions."),
    ("doc_kneser", "Modified Kneser Ney smoothing discounts higher order n gram counts and backs off to continuation probabilities for unseen word sequences."),
]


def simple_tokenize(text: str) -> List[str]:
    return [tok.strip(".,!?;:()[]").lower() for tok in text.split() if tok.strip(".,!?;:()[]")]


class BM25Retriever:
    """Okapi BM25 lexical retriever."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids: List[str] = []
        self.doc_tf: List[Counter[str]] = []
        self.doc_lens: List[int] = []
        self.avg_dl: float = 0.0
        self.idf: Dict[str, float] = {}

    def fit(self, documents: Sequence[Tuple[str, str]]) -> "BM25Retriever":
        self.doc_ids = [d[0] for d in documents]
        tokenized = [simple_tokenize(d[1]) for d in documents]
        self.doc_tf = [Counter(toks) for toks in tokenized]
        self.doc_lens = [len(toks) for toks in tokenized]
        self.avg_dl = sum(self.doc_lens) / max(len(self.doc_lens), 1)

        n_docs = len(documents)
        df: Counter[str] = Counter()
        for tf in self.doc_tf:
            for term in tf:
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        return self

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        q_terms = simple_tokenize(query)
        scores: List[Tuple[str, float]] = []
        for idx, doc_id in enumerate(self.doc_ids):
            tf = self.doc_tf[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                f = tf[term]
                idf = self.idf.get(term, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1e-8)))
                score += idf * (f * (self.k1 + 1.0)) / denom
            scores.append((doc_id, score))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]


class DenseRetriever:
    """Offline deterministic dense vector retriever via TF-IDF + Truncated SVD (LSA)."""

    def __init__(self, embed_dim: int = 8) -> None:
        self.embed_dim = embed_dim
        self.doc_ids: List[str] = []
        self.vocab: Dict[str, int] = {}
        self.idf_vec: np.ndarray = np.array([])
        self.proj_matrix: np.ndarray = np.array([])
        self.doc_embeddings: np.ndarray = np.array([])

    def fit(self, documents: Sequence[Tuple[str, str]]) -> "DenseRetriever":
        self.doc_ids = [d[0] for d in documents]
        tokenized = [simple_tokenize(d[1]) for d in documents]
        terms = sorted({t for toks in tokenized for t in toks})
        self.vocab = {t: i for i, t in enumerate(terms)}
        n_docs, n_terms = len(documents), len(terms)

        tf_mat = np.zeros((n_docs, n_terms), dtype=np.float64)
        for i, toks in enumerate(tokenized):
            for t in toks:
                tf_mat[i, self.vocab[t]] += 1.0

        df = (tf_mat > 0).sum(axis=0)
        self.idf_vec = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        tfidf = tf_mat * self.idf_vec

        # Deterministic Truncated SVD
        u, s, vt = np.linalg.svd(tfidf, full_matrices=False)
        k = min(self.embed_dim, len(s))
        self.proj_matrix = vt[:k].T  # [V, k]
        raw_doc_emb = tfidf @ self.proj_matrix  # [N, k]
        norms = np.linalg.norm(raw_doc_emb, axis=1, keepdims=True) + 1e-12
        self.doc_embeddings = raw_doc_emb / norms
        return self

    def encode_query(self, query: str) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float64)
        for t in simple_tokenize(query):
            if t in self.vocab:
                vec[self.vocab[t]] += 1.0
        q_emb = (vec * self.idf_vec) @ self.proj_matrix
        norm = np.linalg.norm(q_emb) + 1e-12
        return q_emb / norm

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        q_emb = self.encode_query(query)
        sims = self.doc_embeddings @ q_emb
        ranked = [(self.doc_ids[i], float(sims[i])) for i in range(len(self.doc_ids))]
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return ranked[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Tuple[str, float]]], rrf_k: int = 60
) -> List[Tuple[str, float]]:
    """Combine multiple ranked lists via RRF(d) = sum_m 1 / (rrf_k + rank_m(d))."""
    scores: Dict[str, float] = {}
    for rlist in ranked_lists:
        for rank, (doc_id, _) in enumerate(rlist, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class HybridRAGRetriever:
    """Hybrid sparse (BM25) + dense (SVD) retriever fused via RRF."""

    def __init__(self, embed_dim: int = 8, rrf_k: int = 60) -> None:
        self.bm25 = BM25Retriever()
        self.dense = DenseRetriever(embed_dim=embed_dim)
        self.rrf_k = rrf_k

    def fit(self, documents: Sequence[Tuple[str, str]]) -> "HybridRAGRetriever":
        self.bm25.fit(documents)
        self.dense.fit(documents)
        return self

    def search(self, query: str, top_k: int = 5) -> Dict[str, List[Tuple[str, float]]]:
        n_all = len(self.bm25.doc_ids)
        bm25_res = self.bm25.search(query, top_k=n_all)
        dense_res = self.dense.search(query, top_k=n_all)
        fused = reciprocal_rank_fusion([bm25_res, dense_res], rrf_k=self.rrf_k)
        return {
            "bm25": bm25_res[:top_k],
            "dense": dense_res[:top_k],
            "hybrid_rrf": fused[:top_k],
        }


# ---------------------------------------------------------------------------
# Part 2: Knowledge Graph Embeddings (TransE, RotatE, DistMult, ComplEx)
# ---------------------------------------------------------------------------

MINI_KG_TRAIN: List[Tuple[str, str, str]] = [
    # Researchers -> Institutions -> Countries (composition & hierarchy)
    ("vaswani", "affiliated_with", "google"),
    ("radford", "affiliated_with", "openai"),
    ("touvron", "affiliated_with", "meta"),
    ("hinton", "affiliated_with", "toronto"),
    ("bengio", "affiliated_with", "montreal"),
    ("lecun", "affiliated_with", "meta"),
    ("google", "located_in", "usa"),
    ("openai", "located_in", "usa"),
    ("meta", "located_in", "usa"),
    ("toronto", "located_in", "canada"),
    ("montreal", "located_in", "canada"),
    # Models -> Creators & Architectures
    ("transformer", "created_by", "vaswani"),
    ("gpt", "created_by", "radford"),
    ("llama", "created_by", "touvron"),
    ("gpt", "uses_arch", "transformer"),
    ("llama", "uses_arch", "transformer"),
    ("bert", "uses_arch", "transformer"),
    ("bert", "developed_at", "google"),
    ("gpt", "developed_at", "openai"),
    ("llama", "developed_at", "meta"),
    # Symmetric collaboration relation
    ("hinton", "collaborates_with", "bengio"),
    ("bengio", "collaborates_with", "hinton"),
    ("hinton", "collaborates_with", "lecun"),
    ("lecun", "collaborates_with", "hinton"),
    ("bengio", "collaborates_with", "lecun"),
    ("vaswani", "collaborates_with", "shazeer"),
    ("shazeer", "collaborates_with", "vaswani"),
    ("shazeer", "affiliated_with", "google"),
    # Inverse relation: employs <-> affiliated_with
    ("google", "employs", "vaswani"),
    ("openai", "employs", "radford"),
    ("meta", "employs", "touvron"),
    ("toronto", "employs", "hinton"),
    ("montreal", "employs", "bengio"),
]

# Strictly disjoint held-out test triples probing symmetry & inverse inference
MINI_KG_TEST: List[Tuple[str, str, str]] = [
    ("lecun", "collaborates_with", "bengio"),  # unseen symmetric completion
    ("meta", "employs", "lecun"),              # unseen inverse of affiliated_with
    ("google", "employs", "shazeer"),          # unseen inverse of affiliated_with
    ("transformer", "developed_at", "google"), # unseen composition (created_by o affiliated_with)
]


class BaseKGE(nn.Module):
    """Base interface for Knowledge Graph Embedding models."""

    def __init__(self, num_entities: int, num_relations: int, dim: int) -> None:
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.dim = dim

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TransE(BaseKGE):
    """TransE: score(h, r, t) = -||h + r - t||_1."""

    def __init__(self, num_entities: int, num_relations: int, dim: int = 24) -> None:
        super().__init__(num_entities, num_relations, dim)
        self.ent = nn.Embedding(num_entities, dim)
        self.rel = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.rel.weight)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h_e = F.normalize(self.ent(h), p=2, dim=-1)
        r_e = self.rel(r)
        t_e = F.normalize(self.ent(t), p=2, dim=-1)
        return -torch.norm(h_e + r_e - t_e, p=1, dim=-1)


class RotatE(BaseKGE):
    """RotatE: complex-space rotation score(h, r, t) = -||h o exp(i * theta_r) - t||_1."""

    def __init__(self, num_entities: int, num_relations: int, dim: int = 24) -> None:
        super().__init__(num_entities, num_relations, dim)
        self.ent_re = nn.Embedding(num_entities, dim)
        self.ent_im = nn.Embedding(num_entities, dim)
        self.rel_phase = nn.Embedding(num_relations, dim)
        nn.init.uniform_(self.ent_re.weight, -0.5, 0.5)
        nn.init.uniform_(self.ent_im.weight, -0.5, 0.5)
        nn.init.uniform_(self.rel_phase.weight, -math.pi, math.pi)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h_re, h_im = self.ent_re(h), self.ent_im(h)
        t_re, t_im = self.ent_re(t), self.ent_im(t)
        phase = self.rel_phase(r)
        r_re, r_im = torch.cos(phase), torch.sin(phase)  # unit modulus |r| = 1

        # Complex multiplication h o r
        hr_re = h_re * r_re - h_im * r_im
        hr_im = h_re * r_im + h_im * r_re

        diff_re = hr_re - t_re
        diff_im = hr_im - t_im
        dist = torch.sqrt(diff_re.pow(2) + diff_im.pow(2) + 1e-9).sum(dim=-1)
        return -dist


class DistMult(BaseKGE):
    """DistMult: bilinear diagonal score(h, r, t) = sum_k h_k * r_k * t_k."""

    def __init__(self, num_entities: int, num_relations: int, dim: int = 24) -> None:
        super().__init__(num_entities, num_relations, dim)
        self.ent = nn.Embedding(num_entities, dim)
        self.rel = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.rel.weight)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return (self.ent(h) * self.rel(r) * self.ent(t)).sum(dim=-1)


class ComplEx(BaseKGE):
    """ComplEx: Hermitian dot product Re(<h, r, conj(t)>) in C^d."""

    def __init__(self, num_entities: int, num_relations: int, dim: int = 24) -> None:
        super().__init__(num_entities, num_relations, dim)
        self.ent_re = nn.Embedding(num_entities, dim)
        self.ent_im = nn.Embedding(num_entities, dim)
        self.rel_re = nn.Embedding(num_relations, dim)
        self.rel_im = nn.Embedding(num_relations, dim)
        for emb in (self.ent_re, self.ent_im, self.rel_re, self.rel_im):
            nn.init.xavier_uniform_(emb.weight)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h_re, h_im = self.ent_re(h), self.ent_im(h)
        r_re, r_im = self.rel_re(r), self.rel_im(r)
        t_re, t_im = self.ent_re(t), self.ent_im(t)
        return (
            (h_re * r_re * t_re)
            + (h_re * r_im * t_im)
            + (h_im * r_re * t_im)
            - (h_im * r_im * t_re)
        ).sum(dim=-1)


def encode_kg(
    train_triples: Sequence[Tuple[str, str, str]],
    test_triples: Sequence[Tuple[str, str, str]],
) -> Tuple[Dict[str, int], Dict[str, int], List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    all_t = list(train_triples) + list(test_triples)
    ents = sorted({h for h, _, _ in all_t} | {t for _, _, t in all_t})
    rels = sorted({r for _, r, _ in all_t})
    e2i = {e: i for i, e in enumerate(ents)}
    r2i = {r: i for i, r in enumerate(rels)}
    tr_idx = [(e2i[h], r2i[r], e2i[t]) for h, r, t in train_triples]
    te_idx = [(e2i[h], r2i[r], e2i[t]) for h, r, t in test_triples]
    return e2i, r2i, tr_idx, te_idx


def train_kge_model(
    model: BaseKGE,
    train_triples: Sequence[Tuple[int, int, int]],
    num_entities: int,
    epochs: int = 250,
    lr: float = 0.02,
    margin: float = 1.0,
    seed: int = 42,
) -> List[float]:
    """Train KGE model with negative-sampling logistic/margin ranking loss."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    h_pos = torch.tensor([x[0] for x in train_triples], dtype=torch.long)
    r_pos = torch.tensor([x[1] for x in train_triples], dtype=torch.long)
    t_pos = torch.tensor([x[2] for x in train_triples], dtype=torch.long)
    n = len(train_triples)
    losses: List[float] = []

    for _ in range(epochs):
        opt.zero_grad()
        pos_scores = model.score(h_pos, r_pos, t_pos)

        # Corrupt head or tail randomly
        corrupt_tail = torch.rand(n) < 0.5
        rand_ent = torch.randint(0, num_entities, (n,))
        h_neg = torch.where(corrupt_tail, h_pos, rand_ent)
        t_neg = torch.where(corrupt_tail, rand_ent, t_pos)
        neg_scores = model.score(h_neg, r_pos, t_neg)

        # Pairwise margin + softplus loss works cleanly for distance & bilinear models
        loss = F.softplus(margin - (pos_scores - neg_scores)).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    return losses


@torch.no_grad()
def evaluate_kg_filtered(
    model: BaseKGE,
    eval_triples: Sequence[Tuple[int, int, int]],
    all_true_triples: Set[Tuple[int, int, int]],
    num_entities: int,
) -> Dict[str, float]:
    """Compute Filtered MRR, Hits@1, Hits@3, and Hits@10 over both tail and head queries."""
    model.eval()
    all_ents = torch.arange(num_entities, dtype=torch.long)
    ranks: List[int] = []

    for h, r, t in eval_triples:
        # Tail prediction: (h, r, ?)
        h_vec = torch.full((num_entities,), h, dtype=torch.long)
        r_vec = torch.full((num_entities,), r, dtype=torch.long)
        t_scores = model.score(h_vec, r_vec, all_ents)
        target_score = float(t_scores[t].item())
        for cand in range(num_entities):
            if cand != t and (h, r, cand) in all_true_triples:
                t_scores[cand] = -1e9
        t_rank = int((t_scores > target_score).sum().item()) + 1
        ranks.append(t_rank)

        # Head prediction: (?, r, t)
        t_vec = torch.full((num_entities,), t, dtype=torch.long)
        h_scores = model.score(all_ents, r_vec, t_vec)
        target_h_score = float(h_scores[h].item())
        for cand in range(num_entities):
            if cand != h and (cand, r, t) in all_true_triples:
                h_scores[cand] = -1e9
        h_rank = int((h_scores > target_h_score).sum().item()) + 1
        ranks.append(h_rank)

    mrr = sum(1.0 / rk for rk in ranks) / len(ranks)
    hits1 = sum(1 for rk in ranks if rk <= 1) / len(ranks)
    hits3 = sum(1 for rk in ranks if rk <= 3) / len(ranks)
    hits10 = sum(1 for rk in ranks if rk <= 10) / len(ranks)
    return {"MRR": mrr, "Hits@1": hits1, "Hits@3": hits3, "Hits@10": hits10}


def demo() -> Dict[str, object]:
    """Demonstrate Hybrid RAG (BM25 + Dense + RRF) and KG Completion benchmark."""
    print("=" * 72)
    print("Module 08: Hybrid RAG (BM25 + Dense + RRF) & Knowledge Graph Embeddings")
    print("=" * 72)

    # 1. Hybrid RAG Demo
    rag = HybridRAGRetriever(embed_dim=8, rrf_k=60).fit(RAG_DOCUMENTS)
    query = "How does low rank fine tuning adapt frozen weights without reward model?"
    res = rag.search(query, top_k=3)
    print(f"RAG Query: '{query}'")
    print(f"  BM25 Top-3:       {[(d, round(s, 3)) for d, s in res['bm25']]}")
    print(f"  Dense SVD Top-3:  {[(d, round(s, 3)) for d, s in res['dense']]}")
    print(f"  Hybrid RRF Top-3: {[(d, round(s, 4)) for d, s in res['hybrid_rrf']]}")

    # 2. Knowledge Graph Embeddings Demo
    e2i, r2i, tr_idx, te_idx = encode_kg(MINI_KG_TRAIN, MINI_KG_TEST)
    all_true = set(tr_idx) | set(te_idx)
    n_ent, n_rel = len(e2i), len(r2i)
    print(
        f"\nMini-Benchmark KG: {n_ent} entities, {n_rel} relations, "
        f"{len(tr_idx)} train triples, {len(te_idx)} test triples"
    )
    print(f"{'Model':<12} {'End Loss':>10} {'MRR':>8} {'Hits@1':>8} {'Hits@3':>8} {'Hits@10':>9}")
    print("-" * 62)

    kg_models: List[Tuple[str, BaseKGE]] = [
        ("TransE", TransE(n_ent, n_rel, dim=24)),
        ("RotatE", RotatE(n_ent, n_rel, dim=24)),
        ("DistMult", DistMult(n_ent, n_rel, dim=24)),
        ("ComplEx", ComplEx(n_ent, n_rel, dim=24)),
    ]

    kg_results: Dict[str, Dict[str, float]] = {}
    for name, model in kg_models:
        losses = train_kge_model(model, tr_idx, n_ent, epochs=220, lr=0.025, seed=42)
        metrics = evaluate_kg_filtered(model, te_idx, all_true, n_ent)
        metrics["end_loss"] = losses[-1]
        kg_results[name] = metrics
        print(
            f"{name:<12} {losses[-1]:>10.4f} {metrics['MRR']:>8.3f} "
            f"{metrics['Hits@1']:>8.3f} {metrics['Hits@3']:>8.3f} {metrics['Hits@10']:>9.3f}"
        )

    return {
        "rag_top3_rrf": res["hybrid_rrf"],
        "kg_results": kg_results,
    }


if __name__ == "__main__":
    demo()
