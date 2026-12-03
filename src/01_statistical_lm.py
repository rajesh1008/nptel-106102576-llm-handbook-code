"""Module 01: Statistical Language Models & Smoothing.

Implements first-principles N-gram language models (Unigram, Bigram, Trigram)
with:
  - Maximum Likelihood Estimation (MLE)
  - Laplace (Add-1) Smoothing
  - Add-k (Lidstone) Smoothing
  - Linear Interpolation (Trigram + Bigram + Unigram)
  - Modified Kneser-Ney Smoothing (Chen & Goodman, 1998)
  - Cross-Entropy (bits & nats) and Perplexity evaluation

All probability distributions are mathematically normalized over the
closed vocabulary V (including <EOS> and <UNK>) so sum_{w in V} P(w | h) = 1.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

BOS = "<BOS>"
EOS = "<EOS>"
UNK = "<UNK>"

# Embedded deterministic mini-corpus (NLP & LLM concepts)
TRAIN_CORPUS: List[str] = [
    "the language model predicts the next word in a sequence",
    "a language model estimates the probability of a word sequence",
    "the neural language model learns dense vector representations of words",
    "the statistical language model uses n gram counts from a corpus",
    "smoothing prevents zero probability for unseen n grams in the test corpus",
    "laplace smoothing adds one to every n gram count in the vocabulary",
    "kneser ney smoothing uses continuation probabilities for lower order models",
    "interpolation combines trigram bigram and unigram probability estimates",
    "perplexity measures how well a language model predicts a test sequence",
    "lower perplexity indicates a better language model on held out text",
    "cross entropy is the average negative log probability of the test words",
    "a bigram model conditions each word on the single previous word",
    "a trigram model conditions each word on the two previous words",
    "the transformer model uses self attention to model long context sequences",
    "attention computes a weighted sum of value vectors for every query",
    "self attention allows every token in the sequence to attend to earlier tokens",
    "word embeddings place semantically similar words close in vector space",
    "the corpus contains training sentences and held out test sentences",
    "good smoothing improves generalization on unseen word sequences",
    "the next word probability depends on the preceding context words",
    "language modeling is the core objective of modern large language models",
    "large language models learn representations from massive text corpora",
    "the probability of a sentence is the product of conditional probabilities",
    "modified kneser ney smoothing outperforms laplace smoothing on test text",
    "trigram interpolation balances context specificity and statistical reliability",
    "the model assigns high probability to fluent English sentences",
    "each word in the vocabulary receives a non zero probability under smoothing",
    "tokenization splits raw text into subword units for the language model",
    "the vocabulary size controls the denominator in add k smoothing",
    "backoff and interpolation handle sparse n gram counts in natural language",
]

TEST_CORPUS: List[str] = [
    "the language model predicts the next word",
    "kneser ney smoothing prevents zero probability for unseen words",
    "lower perplexity indicates a better statistical language model",
    "a trigram model estimates the probability of a test sequence",
    "the neural model uses attention on unseen quantum sequences",
]


def tokenize_sentence(sentence: str) -> List[str]:
    """Simple whitespace lowercasing tokenizer."""
    return sentence.strip().lower().split()


def build_vocabulary(
    sentences: Sequence[str], min_freq: int = 1
) -> Tuple[set[str], List[List[str]]]:
    """Build closed vocabulary with <UNK> and <EOS>, mapping rare words to <UNK>."""
    counts = Counter()
    tokenized = [tokenize_sentence(s) for s in sentences]
    for toks in tokenized:
        counts.update(toks)

    vocab = {w for w, c in counts.items() if c >= min_freq}
    vocab.add(UNK)
    vocab.add(EOS)

    mapped = [[w if w in vocab else UNK for w in toks] for toks in tokenized]
    return vocab, mapped


def pad_sequence(tokens: Sequence[str], n: int) -> List[str]:
    """Pad a token sequence with (n-1) <BOS> markers and one <EOS> marker."""
    prefix = [BOS] * max(n - 1, 0)
    return prefix + list(tokens) + [EOS]


class NGramLanguageModel:
    """N-gram language model supporting MLE, Laplace, Add-k, Interpolation, and Modified Kneser-Ney."""

    def __init__(
        self,
        order: int = 3,
        smoothing: str = "laplace",
        k: float = 0.1,
        lambdas: Tuple[float, ...] | None = None,
    ) -> None:
        if order < 1:
            raise ValueError("order must be >= 1")
        valid_methods = {"mle", "laplace", "add_k", "interpolation", "kneser_ney"}
        if smoothing not in valid_methods:
            raise ValueError(f"smoothing must be one of {valid_methods}")

        self.order = order
        self.smoothing = smoothing
        self.k = 1.0 if smoothing == "laplace" else float(k)

        if lambdas is None:
            if order == 1:
                self.lambdas = (1.0,)
            elif order == 2:
                self.lambdas = (0.3, 0.7)
            else:
                # (lambda_1, lambda_2, ..., lambda_n)
                self.lambdas = (0.1, 0.3, 0.6)
        else:
            if len(lambdas) != order or not math.isclose(sum(lambdas), 1.0, abs_tol=1e-6):
                raise ValueError("lambdas must have length == order and sum to 1.0")
            self.lambdas = tuple(lambdas)

        self.vocab: set[str] = set()
        self.ngram_counts: Dict[int, Counter[Tuple[str, ...]]] = {
            m: Counter() for m in range(1, order + 1)
        }
        self.context_counts: Dict[int, Counter[Tuple[str, ...]]] = {
            m: Counter() for m in range(1, order + 1)
        }
        self.total_unigrams: int = 0

        # Structures for Modified Kneser-Ney
        self.discounts: Dict[int, Tuple[float, float, float]] = {}
        self.continuation_counts: Counter[str] = Counter()
        self.total_unique_bigrams: int = 0
        self.history_follower_buckets: Dict[int, Dict[Tuple[str, ...], Tuple[int, int, int]]] = {}
        self.lower_order_cont_counts: Dict[int, Counter[Tuple[str, ...]]] = {}
        self.lower_order_cont_totals: Dict[int, Counter[Tuple[str, ...]]] = {}

    def fit(self, sentences: Sequence[str], min_freq: int = 1) -> "NGramLanguageModel":
        """Fit n-gram counts and smoothing parameters on training sentences."""
        self.vocab, mapped_sents = build_vocabulary(sentences, min_freq=min_freq)

        # Reset counters
        self.ngram_counts = {m: Counter() for m in range(1, self.order + 1)}
        self.context_counts = {m: Counter() for m in range(1, self.order + 1)}

        for toks in mapped_sents:
            # Count every order m in 1..order using (m-1) BOS markers + EOS
            for m in range(1, self.order + 1):
                padded = pad_sequence(toks, m)
                for i in range(m - 1, len(padded)):
                    ngram = tuple(padded[i - m + 1 : i + 1])
                    context = ngram[:-1]
                    self.ngram_counts[m][ngram] += 1
                    self.context_counts[m][context] += 1

        self.total_unigrams = sum(self.ngram_counts[1].values())

        if self.smoothing == "kneser_ney":
            self._prepare_modified_kneser_ney()

        return self

    def _estimate_discounts(self, counts: Counter[Tuple[str, ...]]) -> Tuple[float, float, float]:
        """Estimate Modified Kneser-Ney discounts D1, D2, D3+ (Chen & Goodman 1998)."""
        n1 = sum(1 for c in counts.values() if c == 1)
        n2 = sum(1 for c in counts.values() if c == 2)
        n3 = sum(1 for c in counts.values() if c == 3)
        n4 = sum(1 for c in counts.values() if c == 4)

        if n1 == 0 or n2 == 0:
            return (0.5, 0.75, 0.9)

        y = n1 / (n1 + 2.0 * n2)
        d1 = 1.0 - 2.0 * y * (n2 / n1)
        d2 = 2.0 - 3.0 * y * (n3 / n2) if n3 > 0 else min(1.5, d1 + 0.25)
        d3 = 3.0 - 4.0 * y * (n4 / n3) if (n3 > 0 and n4 > 0) else min(2.0, d2 + 0.25)

        # Clamp strictly into valid discount bounds (0, 1), (0, 2), (0, 3)
        d1 = max(0.05, min(0.95, d1))
        d2 = max(0.05, min(1.95, d2))
        d3 = max(0.05, min(2.95, d3))
        return (d1, d2, d3)

    def _prepare_modified_kneser_ney(self) -> None:
        """Precompute continuation statistics and (N1, N2, N3+) follower buckets."""
        # Unique bigrams for unigram continuation probability P_cont(w)
        if self.order >= 2:
            bigram_set = set(self.ngram_counts[2].keys())
            self.total_unique_bigrams = len(bigram_set)
            self.continuation_counts = Counter()
            for _, w in bigram_set:
                self.continuation_counts[w] += 1
        else:
            self.total_unique_bigrams = self.total_unigrams
            self.continuation_counts = Counter({ng[0]: c for ng, c in self.ngram_counts[1].items()})

        # Precompute lower-order continuation counts N_{1+}(*, h, w) for orders 2..order-1
        self.lower_order_cont_counts = {}
        self.lower_order_cont_totals = {}
        for m in range(2, self.order):
            # Unique (m+1)-grams ending in the m-gram
            predecessors: Dict[Tuple[str, ...], set[str]] = defaultdict(set)
            for ng in self.ngram_counts[m + 1].keys():
                predecessors[ng[1:]].add(ng[0])
            c_m = Counter({sub: len(preds) for sub, preds in predecessors.items()})
            self.lower_order_cont_counts[m] = c_m
            tot_m: Counter[Tuple[str, ...]] = Counter()
            for sub, cnt in c_m.items():
                tot_m[sub[:-1]] += cnt
            self.lower_order_cont_totals[m] = tot_m

        # Discounts & follower bucket counts (N1, N2, N3+) for each order >= 2
        self.discounts = {}
        self.history_follower_buckets = {}
        for m in range(2, self.order + 1):
            counts_m = self.ngram_counts[m] if m == self.order else self.lower_order_cont_counts[m]
            self.discounts[m] = self._estimate_discounts(counts_m)

            buckets: Dict[Tuple[str, ...], List[int]] = defaultdict(lambda: [0, 0, 0])
            for ng, c in counts_m.items():
                h = ng[:-1]
                if c == 1:
                    buckets[h][0] += 1
                elif c == 2:
                    buckets[h][1] += 1
                elif c >= 3:
                    buckets[h][2] += 1
            self.history_follower_buckets[m] = {h: (b[0], b[1], b[2]) for h, b in buckets.items()}

    def _map_token(self, token: str) -> str:
        if token == BOS or token == EOS or token in self.vocab:
            return token
        return UNK

    def _mle_prob(self, word: str, context: Tuple[str, ...], order: int) -> float:
        ngram = context + (word,)
        denom = self.context_counts[order][context]
        if denom == 0:
            return 0.0
        return self.ngram_counts[order][ngram] / denom

    def _add_k_prob(self, word: str, context: Tuple[str, ...], order: int, k: float) -> float:
        ngram = context + (word,)
        denom = self.context_counts[order][context] + k * len(self.vocab)
        return (self.ngram_counts[order][ngram] + k) / denom

    def _unigram_continuation_prob(self, word: str) -> float:
        """Smooth continuation probability summing strictly to 1 over self.vocab."""
        v_size = len(self.vocab)
        if self.total_unique_bigrams == 0:
            return 1.0 / v_size
        # Small interpolation with uniform (eps=1e-3) ensures <UNK> gets non-zero mass
        eps = 1e-3
        p_cont = self.continuation_counts[word] / self.total_unique_bigrams
        return (1.0 - eps) * p_cont + eps * (1.0 / v_size)

    def _kneser_ney_prob(self, word: str, context: Tuple[str, ...], order: int) -> float:
        if order == 1:
            return self._unigram_continuation_prob(word)

        counts_m = self.ngram_counts[order] if order == self.order else self.lower_order_cont_counts[order]
        totals_m = self.context_counts[order] if order == self.order else self.lower_order_cont_totals[order]

        c_h = totals_m[context]
        lower_prob = self._kneser_ney_prob(word, context[1:], order - 1)
        if c_h == 0:
            return lower_prob

        d1, d2, d3 = self.discounts[order]
        c_hw = counts_m[context + (word,)]
        if c_hw == 0:
            discounted = 0.0
        elif c_hw == 1:
            discounted = max(c_hw - d1, 0.0)
        elif c_hw == 2:
            discounted = max(c_hw - d2, 0.0)
        else:
            discounted = max(c_hw - d3, 0.0)

        n1, n2, n3p = self.history_follower_buckets[order].get(context, (0, 0, 0))
        gamma = (d1 * n1 + d2 * n2 + d3 * n3p) / c_h
        return (discounted / c_h) + gamma * lower_prob

    def prob(self, word: str, context: Sequence[str] = ()) -> float:
        """Compute conditional probability P(word | context)."""
        w = self._map_token(word)
        ctx_list = [self._map_token(t) for t in context]
        need = self.order - 1
        if len(ctx_list) < need:
            ctx_list = [BOS] * (need - len(ctx_list)) + ctx_list
        ctx = tuple(ctx_list[-need:]) if need > 0 else ()

        if self.smoothing == "mle":
            return self._mle_prob(w, ctx, self.order)
        if self.smoothing in {"laplace", "add_k"}:
            return self._add_k_prob(w, ctx, self.order, self.k)
        if self.smoothing == "interpolation":
            total = 0.0
            for m, lam in enumerate(self.lambdas, start=1):
                sub_ctx = ctx[-(m - 1) :] if m > 1 else ()
                if m == 1:
                    # Smooth unigram floor (add-0.01) so <UNK> never yields zero probability
                    p_m = self._add_k_prob(w, (), 1, k=0.01)
                else:
                    denom = self.context_counts[m][sub_ctx]
                    if denom == 0:
                        # Back off seamlessly to smoothed unigram to preserve normalization
                        p_m = self._add_k_prob(w, (), 1, k=0.01)
                    else:
                        p_m = self.ngram_counts[m][sub_ctx + (w,)] / denom
                total += lam * p_m
            return total
        if self.smoothing == "kneser_ney":
            return self._kneser_ney_prob(w, ctx, self.order)
        raise RuntimeError(f"Unhandled smoothing: {self.smoothing}")

    def evaluate(self, sentences: Sequence[str]) -> Dict[str, float]:
        """Compute cross-entropy (bits & nats) and perplexity on held-out sentences."""
        total_log2_prob = 0.0
        total_ln_prob = 0.0
        total_tokens = 0
        zero_prob_events = 0

        for sent in sentences:
            toks = [self._map_token(t) for t in tokenize_sentence(sent)]
            padded = pad_sequence(toks, self.order)
            for i in range(self.order - 1, len(padded)):
                ctx = padded[i - self.order + 1 : i] if self.order > 1 else []
                word = padded[i]
                p = self.prob(word, ctx)
                total_tokens += 1
                if p <= 0.0:
                    zero_prob_events += 1
                    total_log2_prob += -math.inf
                    total_ln_prob += -math.inf
                else:
                    total_log2_prob += math.log2(p)
                    total_ln_prob += math.log(p)

        if zero_prob_events > 0:
            return {
                "tokens": float(total_tokens),
                "zero_prob_events": float(zero_prob_events),
                "cross_entropy_bits": math.inf,
                "cross_entropy_nats": math.inf,
                "perplexity": math.inf,
            }

        ce_bits = -total_log2_prob / total_tokens
        ce_nats = -total_ln_prob / total_tokens
        ppl = 2.0 ** ce_bits
        return {
            "tokens": float(total_tokens),
            "zero_prob_events": 0.0,
            "cross_entropy_bits": ce_bits,
            "cross_entropy_nats": ce_nats,
            "perplexity": ppl,
        }


def demo() -> Dict[str, Dict[str, float]]:
    """Run comparative benchmark across N-gram orders and smoothing methods."""
    print("=" * 72)
    print("Module 01: Statistical Language Models & Smoothing")
    print("=" * 72)

    configs: List[Tuple[str, NGramLanguageModel]] = [
        ("Unigram MLE", NGramLanguageModel(order=1, smoothing="mle")),
        ("Unigram Add-0.1", NGramLanguageModel(order=1, smoothing="add_k", k=0.1)),
        ("Bigram MLE", NGramLanguageModel(order=2, smoothing="mle")),
        ("Bigram Laplace (Add-1)", NGramLanguageModel(order=2, smoothing="laplace")),
        ("Bigram Add-0.1", NGramLanguageModel(order=2, smoothing="add_k", k=0.1)),
        ("Bigram Modified Kneser-Ney", NGramLanguageModel(order=2, smoothing="kneser_ney")),
        ("Trigram Laplace (Add-1)", NGramLanguageModel(order=3, smoothing="laplace")),
        ("Trigram Add-0.05", NGramLanguageModel(order=3, smoothing="add_k", k=0.05)),
        (
            "Trigram Linear Interpolation",
            NGramLanguageModel(order=3, smoothing="interpolation", lambdas=(0.15, 0.35, 0.50)),
        ),
        ("Trigram Modified Kneser-Ney", NGramLanguageModel(order=3, smoothing="kneser_ney")),
    ]

    results: Dict[str, Dict[str, float]] = {}
    print(f"{'Model':<32} {'Train PPL':>10} {'Test PPL':>10} {'Test H(bits)':>13}")
    print("-" * 72)
    for name, model in configs:
        model.fit(TRAIN_CORPUS)
        tr = model.evaluate(TRAIN_CORPUS)
        te = model.evaluate(TEST_CORPUS)
        results[name] = {
            "train_ppl": tr["perplexity"],
            "test_ppl": te["perplexity"],
            "test_ce_bits": te["cross_entropy_bits"],
            "test_ce_nats": te["cross_entropy_nats"],
        }
        tr_str = f"{tr['perplexity']:.2f}" if math.isfinite(tr["perplexity"]) else "inf"
        te_str = f"{te['perplexity']:.2f}" if math.isfinite(te["perplexity"]) else "inf"
        ce_str = f"{te['cross_entropy_bits']:.3f}" if math.isfinite(te["cross_entropy_bits"]) else "inf"
        print(f"{name:<32} {tr_str:>10} {te_str:>10} {ce_str:>13}")

    # Verify normalization on sample context ("language", "model")
    mkn = configs[-1][1]
    prob_sum = sum(mkn.prob(w, ("language", "model")) for w in mkn.vocab)
    top_next = sorted(
        [(w, mkn.prob(w, ("language", "model"))) for w in mkn.vocab],
        key=lambda x: x[1],
        reverse=True,
    )[:5]
    print("-" * 72)
    print(f"Vocab size |V| = {len(mkn.vocab)}, sum_w P_MKN(w | 'language', 'model') = {prob_sum:.6f}")
    print("Top-5 next-word predictions after 'language model':")
    for w, p in top_next:
        print(f"  P({w:<12} | 'language model') = {p:.4f}")
    return results


if __name__ == "__main__":
    demo()
