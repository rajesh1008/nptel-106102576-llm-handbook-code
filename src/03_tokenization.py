"""Module 03: Subword Tokenization — BPE & WordPiece from Scratch.

Implements:
  - Byte-Pair Encoding (BPE) tokenizer (Sennrich et al., 2016) with full merge history
  - WordPiece tokenizer (Schuster & Nakajima, 2012; Devlin et al., 2019) using
    likelihood-ratio pair scoring freq(ab) / (freq(a) * freq(b)), '##' continuation
    prefixes, and greedy longest-match-first encoding
  - Vocabulary compression ratios and Out-Of-Vocabulary (OOV) comparison
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple

TOKENIZER_CORPUS: List[str] = [
    "low lower lowest newer newest wider widest",
    "tokenization splits unknown subwords into frequent subword units",
    "transformers tokenize language modeling sequences efficiently",
    "unseen subword generalization lowers out of vocabulary errors",
    "pretraining large language models relies on compact subword vocabularies",
    "lower perplexity models predict subword tokens smoothly",
    "tokenizers learn frequent character merges from training corpora",
]


class BPETokenizer:
    """Byte-Pair Encoding subword tokenizer with deterministic merge history."""

    EOW = "</w>"
    UNK = "<unk>"

    def __init__(self) -> None:
        self.merges: List[Tuple[str, str]] = []
        self.merge_history: List[Dict[str, object]] = []
        self.vocab: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}

    def train(self, texts: Sequence[str], num_merges: int = 30) -> "BPETokenizer":
        """Learn BPE merge rules from whitespace-delimited words."""
        word_freqs: Counter[Tuple[str, ...]] = Counter()
        for text in texts:
            for word in text.strip().split():
                symbols = tuple(list(word) + [self.EOW])
                word_freqs[symbols] += 1

        self.merges = []
        self.merge_history = []

        for step in range(1, num_merges + 1):
            pair_freqs: Counter[Tuple[str, str]] = Counter()
            for symbols, freq in word_freqs.items():
                for i in range(len(symbols) - 1):
                    pair_freqs[(symbols[i], symbols[i + 1])] += freq

            if not pair_freqs:
                break

            # Deterministic tie-breaking: highest frequency, then lexicographically smallest pair
            best_pair, best_freq = sorted(
                pair_freqs.items(), key=lambda kv: (-kv[1], kv[0])
            )[0]
            if best_freq < 2:
                break

            merged_symbol = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            self.merge_history.append(
                {
                    "step": step,
                    "pair": best_pair,
                    "merged": merged_symbol,
                    "frequency": best_freq,
                }
            )

            # Apply merge to word inventory
            new_word_freqs: Counter[Tuple[str, ...]] = Counter()
            for symbols, freq in word_freqs.items():
                new_syms: List[str] = []
                i = 0
                while i < len(symbols):
                    if (
                        i < len(symbols) - 1
                        and symbols[i] == best_pair[0]
                        and symbols[i + 1] == best_pair[1]
                    ):
                        new_syms.append(merged_symbol)
                        i += 2
                    else:
                        new_syms.append(symbols[i])
                        i += 1
                new_word_freqs[tuple(new_syms)] += freq
            word_freqs = new_word_freqs

        # Build deterministic vocabulary (base characters + merged tokens + <unk>)
        tokens = {self.UNK}
        for text in texts:
            for word in text.strip().split():
                tokens.update(list(word))
        tokens.add(self.EOW)
        for entry in self.merge_history:
            tokens.add(str(entry["merged"]))

        sorted_tokens = [self.UNK] + sorted(t for t in tokens if t != self.UNK)
        self.vocab = {tok: idx for idx, tok in enumerate(sorted_tokens)}
        self.id2token = {idx: tok for tok, idx in self.vocab.items()}
        return self

    def tokenize_word(self, word: str) -> List[str]:
        """Apply learned BPE merges in exact training order to a single word."""
        symbols = list(word) + [self.EOW]
        for a, b in self.merges:
            merged = a + b
            i = 0
            updated: List[str] = []
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    updated.append(merged)
                    i += 2
                else:
                    updated.append(symbols[i])
                    i += 1
            symbols = updated
        return symbols

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into BPE subword strings."""
        out: List[str] = []
        for word in text.strip().split():
            out.extend(self.tokenize_word(word))
        return out

    def encode(self, text: str) -> List[int]:
        """Encode text into integer token IDs (OOV characters fall back to <unk>)."""
        unk_id = self.vocab[self.UNK]
        return [self.vocab.get(tok, unk_id) for tok in self.tokenize(text)]

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode BPE token IDs back into whitespace-delimited text."""
        pieces = [self.id2token.get(i, self.UNK) for i in token_ids]
        joined = "".join(pieces)
        words = [w for w in joined.split(self.EOW) if w != ""]
        return " ".join(words)


class WordPieceTokenizer:
    """WordPiece subword tokenizer with likelihood-ratio merging & greedy longest-match."""

    UNK = "[UNK]"
    CONT_PREFIX = "##"

    def __init__(self) -> None:
        self.vocab: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}
        self.merge_history: List[Dict[str, object]] = []

    def train(self, texts: Sequence[str], num_merges: int = 30) -> "WordPieceTokenizer":
        """Train WordPiece vocabulary using score(a, b) = freq(ab) / (freq(a) * freq(b))."""
        word_counts: Counter[str] = Counter()
        for text in texts:
            word_counts.update(text.strip().split())

        # Represent each word as [c0, ##c1, ##c2, ...]
        splits: Dict[str, List[str]] = {}
        base_vocab = {self.UNK}
        for word in word_counts:
            pieces = [word[0]] + [self.CONT_PREFIX + ch for ch in word[1:]]
            splits[word] = pieces
            base_vocab.update(pieces)

        self.merge_history = []
        learned_tokens = set(base_vocab)

        for step in range(1, num_merges + 1):
            token_freqs: Counter[str] = Counter()
            pair_freqs: Counter[Tuple[str, str]] = Counter()
            for word, freq in word_counts.items():
                pieces = splits[word]
                for p in pieces:
                    token_freqs[p] += freq
                for i in range(len(pieces) - 1):
                    pair_freqs[(pieces[i], pieces[i + 1])] += freq

            if not pair_freqs:
                break

            # WordPiece score: freq(a, b) / (freq(a) * freq(b))
            scored: List[Tuple[float, int, Tuple[str, str]]] = []
            for (a, b), pf in pair_freqs.items():
                if pf < 2:
                    continue
                score = pf / (token_freqs[a] * token_freqs[b])
                scored.append((score, pf, (a, b)))

            if not scored:
                break

            scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
            best_score, best_freq, (a, b) = scored[0]
            merged = a + (b[len(self.CONT_PREFIX) :] if b.startswith(self.CONT_PREFIX) else b)
            learned_tokens.add(merged)
            self.merge_history.append(
                {
                    "step": step,
                    "pair": (a, b),
                    "merged": merged,
                    "score": best_score,
                    "frequency": best_freq,
                }
            )

            # Update splits
            for word in splits:
                pieces = splits[word]
                updated: List[str] = []
                i = 0
                while i < len(pieces):
                    if i < len(pieces) - 1 and pieces[i] == a and pieces[i + 1] == b:
                        updated.append(merged)
                        i += 2
                    else:
                        updated.append(pieces[i])
                        i += 1
                splits[word] = updated

        sorted_vocab = [self.UNK] + sorted(t for t in learned_tokens if t != self.UNK)
        self.vocab = {tok: idx for idx, tok in enumerate(sorted_vocab)}
        self.id2token = {idx: tok for tok, idx in self.vocab.items()}
        return self

    def tokenize_word(self, word: str) -> List[str]:
        """Greedy longest-match-first WordPiece tokenization (returns [UNK] if unmatchable)."""
        tokens: List[str] = []
        start = 0
        n = len(word)
        while start < n:
            end = n
            matched: str | None = None
            while start < end:
                sub = word[start:end]
                candidate = sub if start == 0 else self.CONT_PREFIX + sub
                if candidate in self.vocab:
                    matched = candidate
                    break
                end -= 1
            if matched is None:
                return [self.UNK]
            tokens.append(matched)
            start = end
        return tokens

    def tokenize(self, text: str) -> List[str]:
        out: List[str] = []
        for word in text.strip().split():
            out.extend(self.tokenize_word(word))
        return out

    def encode(self, text: str) -> List[int]:
        unk_id = self.vocab[self.UNK]
        return [self.vocab.get(tok, unk_id) for tok in self.tokenize(text)]

    def decode(self, token_ids: Sequence[int]) -> str:
        pieces = [self.id2token.get(i, self.UNK) for i in token_ids]
        words: List[str] = []
        for p in pieces:
            if p.startswith(self.CONT_PREFIX) and words:
                words[-1] += p[len(self.CONT_PREFIX) :]
            else:
                words.append(p)
        return " ".join(words)


def compute_compression_metrics(
    tokenizer: BPETokenizer | WordPieceTokenizer, texts: Sequence[str]
) -> Dict[str, float]:
    """Compute characters-per-token, bytes-per-token, and compression vs char-level."""
    total_chars = sum(len(t.replace(" ", "")) for t in texts)
    total_bytes = sum(len(t.encode("utf-8")) for t in texts)
    total_tokens = sum(len(tokenizer.tokenize(t)) for t in texts)
    return {
        "vocab_size": float(len(tokenizer.vocab)),
        "total_tokens": float(total_tokens),
        "chars_per_token": total_chars / max(total_tokens, 1),
        "bytes_per_token": total_bytes / max(total_tokens, 1),
        "compression_ratio_vs_char": total_chars / max(total_tokens, 1),
    }


def demo() -> Dict[str, object]:
    """Train BPE & WordPiece, inspect merge histories, compression, and OOV behavior."""
    print("=" * 72)
    print("Module 03: Subword Tokenization — BPE & WordPiece")
    print("=" * 72)

    bpe = BPETokenizer().train(TOKENIZER_CORPUS, num_merges=35)
    wp = WordPieceTokenizer().train(TOKENIZER_CORPUS, num_merges=35)

    print(f"BPE merges learned: {len(bpe.merge_history)}, vocab size: {len(bpe.vocab)}")
    print("First 6 BPE merges:")
    for m in bpe.merge_history[:6]:
        print(
            f"  Step {m['step']:2d}: {m['pair']} -> '{m['merged']}' (freq={m['frequency']})"
        )

    print(f"\nWordPiece merges learned: {len(wp.merge_history)}, vocab size: {len(wp.vocab)}")
    print("First 6 WordPiece merges:")
    for m in wp.merge_history[:6]:
        print(
            f"  Step {m['step']:2d}: {m['pair']} -> '{m['merged']}' "
            f"(score={m['score']:.4f}, freq={m['frequency']})"
        )

    bpe_metrics = compute_compression_metrics(bpe, TOKENIZER_CORPUS)
    wp_metrics = compute_compression_metrics(wp, TOKENIZER_CORPUS)
    print("\nCompression Metrics on Training Corpus:")
    print(
        f"  BPE:       tokens={int(bpe_metrics['total_tokens'])}, "
        f"chars/tok={bpe_metrics['chars_per_token']:.2f}, "
        f"bytes/tok={bpe_metrics['bytes_per_token']:.2f}"
    )
    print(
        f"  WordPiece: tokens={int(wp_metrics['total_tokens'])}, "
        f"chars/tok={wp_metrics['chars_per_token']:.2f}, "
        f"bytes/tok={wp_metrics['bytes_per_token']:.2f}"
    )

    test_oov = "lowest subworded transformersize zebra9"
    bpe_toks = bpe.tokenize(test_oov)
    bpe_roundtrip = bpe.decode(bpe.encode("lowest subworded transformers"))
    wp_toks = wp.tokenize(test_oov)
    wp_roundtrip = wp.decode(wp.encode("lowest subworded transformers"))

    print(f"\nOOV Handling on '{test_oov}':")
    print(f"  BPE tokens:       {bpe_toks}")
    print(f"  WordPiece tokens: {wp_toks}")
    print(f"  BPE round-trip:   '{bpe_roundtrip}'")
    print(f"  WP  round-trip:   '{wp_roundtrip}'")

    return {
        "bpe_metrics": bpe_metrics,
        "wp_metrics": wp_metrics,
        "bpe_oov_tokens": bpe_toks,
        "wp_oov_tokens": wp_toks,
    }


if __name__ == "__main__":
    demo()
