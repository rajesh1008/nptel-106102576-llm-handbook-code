"""Comprehensive pytest verification suite for all 9 NPTEL 106102576 LLM modules."""

from __future__ import annotations

import copy
import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

m01 = importlib.import_module("src.01_statistical_lm")
m02 = importlib.import_module("src.02_word_embeddings")
m03 = importlib.import_module("src.03_tokenization")
m04 = importlib.import_module("src.04_seq2seq_attention_decoding")
m05 = importlib.import_module("src.05_transformer_from_scratch")
m06 = importlib.import_module("src.06_peft_lora_compression")
m07 = importlib.import_module("src.07_rlhf_dpo_alignment")
m08 = importlib.import_module("src.08_rag_and_kg_embeddings")
m09 = importlib.import_module("src.09_mechanistic_interpretability")


# =========================================================================
# Module 01: Statistical Language Models & Smoothing
# =========================================================================


@pytest.mark.parametrize("smoothing", ["laplace", "add_k", "interpolation", "kneser_ney"])
def test_01_probability_distributions_sum_to_one(smoothing: str) -> None:
    lm = m01.NGramLanguageModel(order=3, smoothing=smoothing, k=0.1).fit(m01.TRAIN_CORPUS)
    for ctx in [("<BOS>", "<BOS>"), ("the", "language"), ("language", "model"), ("unseen_a", "unseen_b")]:
        total_p = sum(lm.prob(w, ctx) for w in lm.vocab)
        assert math.isclose(total_p, 1.0, abs_tol=1e-6), f"{smoothing} ctx={ctx} sum={total_p}"


def test_01_mle_zero_prob_gives_infinite_test_perplexity_while_smoothed_is_finite() -> None:
    mle = m01.NGramLanguageModel(order=3, smoothing="mle").fit(m01.TRAIN_CORPUS)
    lap = m01.NGramLanguageModel(order=3, smoothing="laplace").fit(m01.TRAIN_CORPUS)
    mkn = m01.NGramLanguageModel(order=3, smoothing="kneser_ney").fit(m01.TRAIN_CORPUS)

    mle_eval = mle.evaluate(m01.TEST_CORPUS)
    lap_eval = lap.evaluate(m01.TEST_CORPUS)
    mkn_eval = mkn.evaluate(m01.TEST_CORPUS)

    assert math.isinf(mle_eval["perplexity"])
    assert math.isfinite(lap_eval["perplexity"]) and lap_eval["perplexity"] > 1.0
    assert math.isfinite(mkn_eval["perplexity"]) and mkn_eval["perplexity"] < lap_eval["perplexity"]
    assert math.isclose(mkn_eval["perplexity"], 2.0 ** mkn_eval["cross_entropy_bits"], rel_tol=1e-6)
    assert math.isclose(mkn_eval["perplexity"], math.exp(mkn_eval["cross_entropy_nats"]), rel_tol=1e-6)


def test_01_train_perplexity_monotonicity_across_mle_orders() -> None:
    """On training data, higher-order MLE models strictly achieve lower or equal perplexity."""
    ppls = []
    for order in (1, 2, 3):
        lm = m01.NGramLanguageModel(order=order, smoothing="mle").fit(m01.TRAIN_CORPUS)
        ppls.append(lm.evaluate(m01.TRAIN_CORPUS)["perplexity"])
    assert ppls[0] >= ppls[1] >= ppls[2]
    assert ppls[2] < ppls[0]


# =========================================================================
# Module 02: Word Embeddings (Word2Vec SGNS & GloVe)
# =========================================================================


def test_02_sgns_loss_decreases_and_gradients_flow() -> None:
    w2i, i2w, enc, counts = m02.build_vocab_and_tokens(m02.SEMANTIC_CORPUS)
    model, losses = m02.train_skipgram_ns(enc, counts, len(w2i), embed_dim=16, epochs=25, seed=42)
    assert losses[-1] < losses[0] * 0.7
    emb = model.get_embeddings()
    assert emb.shape == (len(w2i), 16)
    assert torch.isfinite(emb).all()


def test_02_glove_loss_decreases_and_semantic_similarity() -> None:
    w2i, i2w, enc, _ = m02.build_vocab_and_tokens(m02.SEMANTIC_CORPUS)
    model, losses = m02.train_glove(enc, len(w2i), embed_dim=32, epochs=120, seed=42)
    assert losses[-1] < losses[0] * 0.15
    emb = model.get_embeddings()
    sim_royalty = m02.cosine_similarity(emb[w2i["king"]], emb[w2i["queen"]])
    sim_unrelated = m02.cosine_similarity(emb[w2i["king"]], emb[w2i["transformer"]])
    assert sim_royalty > sim_unrelated
    preds = m02.solve_analogy("man", "king", "woman", emb, w2i, i2w, top_k=5)
    assert len(preds) == 5
    assert all(w not in {"man", "king", "woman"} for w, _ in preds)


def test_02_glove_weighting_bounds() -> None:
    g = m02.GloVe(vocab_size=10, embed_dim=8, x_max=10.0, alpha=0.75)
    w = g.weighting(torch.tensor([0.5, 5.0, 10.0, 100.0]))
    assert torch.all(w > 0) and torch.all(w <= 1.0)
    assert math.isclose(float(w[2]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(w[3]), 1.0, abs_tol=1e-6)


# =========================================================================
# Module 03: Subword Tokenization (BPE & WordPiece)
# =========================================================================


def test_03_bpe_merge_history_roundtrip_and_compression() -> None:
    bpe_0 = m03.BPETokenizer().train(m03.TOKENIZER_CORPUS, num_merges=0)
    bpe_15 = m03.BPETokenizer().train(m03.TOKENIZER_CORPUS, num_merges=15)
    bpe_35 = m03.BPETokenizer().train(m03.TOKENIZER_CORPUS, num_merges=35)
    assert len(bpe_35.merge_history) == 35
    sample = "lower lowest transformers subword"
    ids = bpe_35.encode(sample)
    assert bpe_35.decode(ids) == sample

    m0 = m03.compute_compression_metrics(bpe_0, m03.TOKENIZER_CORPUS)
    m15 = m03.compute_compression_metrics(bpe_15, m03.TOKENIZER_CORPUS)
    m35 = m03.compute_compression_metrics(bpe_35, m03.TOKENIZER_CORPUS)
    assert m0["chars_per_token"] < m15["chars_per_token"] < m35["chars_per_token"]
    assert m35["chars_per_token"] > 1.5


def test_03_wordpiece_continuation_prefix_and_oov_unk() -> None:
    wp = m03.WordPieceTokenizer().train(m03.TOKENIZER_CORPUS, num_merges=30)
    assert len(wp.merge_history) > 0
    toks = wp.tokenize("lowest")
    assert len(toks) >= 1
    assert wp.decode(wp.encode("lower lowest subwords")) == "lower lowest subwords"
    # Word containing character absent from training corpus must become [UNK]
    oov_toks = wp.tokenize("xyz999")
    assert oov_toks == [wp.UNK]


# =========================================================================
# Module 04: RNN/LSTM/GRU Cells, Attention & Decoding
# =========================================================================


def test_04_custom_rnn_lstm_gru_shapes_and_gradients() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 10, requires_grad=True)
    rnn_out = m04.VanillaRNNCell(10, 12)(x)
    lstm_h, lstm_c = m04.LSTMCellFromScratch(10, 12)(x)
    gru_out = m04.GRUCellFromScratch(10, 12)(x)
    assert rnn_out.shape == (3, 12)
    assert lstm_h.shape == (3, 12) and lstm_c.shape == (3, 12)
    assert gru_out.shape == (3, 12)
    (rnn_out.sum() + lstm_h.sum() + lstm_c.sum() + gru_out.sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("mode", ["dot", "general", "concat"])
def test_04_bahdanau_and_luong_attention_masking_and_normalization(mode: str) -> None:
    torch.manual_seed(1)
    enc = torch.randn(2, 6, 16)
    dec = torch.randn(2, 16)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)

    bah_ctx, bah_w = m04.BahdanauAttention(16, 16, 12)(dec, enc, src_mask=mask)
    luo_ctx, luo_w = m04.LuongAttention(16, 16, mode=mode)(dec, enc, src_mask=mask)
    for ctx, w in [(bah_ctx, bah_w), (luo_ctx, luo_w)]:
        assert ctx.shape == (2, 16)
        assert w.shape == (2, 6)
        assert torch.allclose(w.sum(dim=-1), torch.ones(2), atol=1e-5)
        assert torch.all(w[~mask] < 1e-6)


def test_04_decoding_filters_and_seq2seq_training() -> None:
    logits = torch.tensor([1.0, 5.0, 2.0, 0.5, 4.0, -1.0])
    f_k = m04.filter_top_k_top_p(logits, top_k=2)
    assert int(torch.isfinite(f_k).sum().item()) == 2
    f_p = m04.filter_top_k_top_p(logits, top_p=0.75)
    assert 1 <= int(torch.isfinite(f_p).sum().item()) <= 3

    model, losses, acc = m04.train_seq2seq_reversal("bahdanau", epochs=70, seed=42)
    assert losses[-1] < losses[0] * 0.25
    assert acc >= 0.70

    src = torch.tensor([[3, 5, 8, 4, 10]], dtype=torch.long)
    g_out, _ = m04.greedy_decode(model, src, max_len=8)
    b_out, _ = m04.beam_search_decode(model, src, beam_size=3, max_len=8, length_penalty_alpha=0.6)
    s_out = m04.sample_decode(model, src, max_len=8, temperature=0.5, top_k=3, top_p=0.9, seed=1)
    assert len(g_out) > 0 and len(b_out) > 0 and len(s_out) > 0


# =========================================================================
# Module 05: Transformer Architecture from Scratch
# =========================================================================


def test_05_rope_preserves_vector_norms_and_encodes_relative_position() -> None:
    torch.manual_seed(0)
    rope = m05.RotaryPositionalEmbedding(head_dim=16, max_len=32)
    q = torch.randn(2, 4, 10, 16)
    k = torch.randn(2, 4, 10, 16)
    q_rot, k_rot = rope.apply(q, k)
    # RoPE is an orthogonal rotation: L2 norm must be strictly preserved
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-5)

    # Dot product between identical vectors at positions (m, n) depends only on (m - n)
    v = torch.randn(1, 1, 1, 16).expand(1, 1, 10, 16).clone()
    v_rot, _ = rope.apply(v, v)
    dot_2_5 = float((v_rot[0, 0, 2] * v_rot[0, 0, 5]).sum())
    dot_4_7 = float((v_rot[0, 0, 4] * v_rot[0, 0, 7]).sum())
    assert math.isclose(dot_2_5, dot_4_7, abs_tol=1e-4)


def test_05_rmsnorm_and_causal_mask_invariance() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16)
    rms = m05.RMSNorm(16)
    y = rms(x)
    # With weight=1, mean(y^2) along last dim should equal ~1.0
    assert torch.allclose(y.pow(2).mean(dim=-1), torch.ones(2, 5), atol=1e-4)

    # Causal invariance: changing future token t=4 must NOT alter logits at t < 4
    gpt = m05.GPTModel(vocab_size=15, d_model=32, n_heads=4, n_layers=2, d_ff=64)
    gpt.eval()
    seq_a = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    seq_b = torch.tensor([[1, 2, 3, 4, 14]], dtype=torch.long)
    logits_a, attns_a = gpt(seq_a)
    logits_b, _ = gpt(seq_b)
    assert torch.allclose(logits_a[:, :4, :], logits_b[:, :4, :], atol=1e-5)
    # Upper triangle of causal attention must be zero
    upper = torch.triu(attns_a[0][0, 0], diagonal=1)
    assert torch.all(upper < 1e-6)


def test_05_gpt_reversal_training_and_encoder_decoder_forward() -> None:
    gpt, losses, acc = m05.train_gpt_reversal(seq_len=4, steps=220, batch_size=64, seed=42)
    assert losses[-1] < losses[0] * 0.2
    assert acc >= 0.90

    ed = m05.EncoderDecoderTransformer(src_vocab_size=16, tgt_vocab_size=18, d_model=32, n_heads=4)
    out = ed(torch.randint(0, 16, (2, 7)), torch.randint(0, 18, (2, 5)))
    assert out.shape == (2, 5, 18)
    out.sum().backward()
    assert all(p.grad is not None for p in ed.parameters() if p.requires_grad)


# =========================================================================
# Module 06: PEFT (LoRA), Quantization, Pruning & Knowledge Distillation
# =========================================================================


def test_06_lora_zero_init_frozen_base_and_exact_merge_equivalence() -> None:
    torch.manual_seed(42)
    base = nn.Linear(64, 48)
    x = torch.randn(5, 64)
    y_base = base(x).detach()

    lora = m06.LoRALinear(base, rank=4, alpha=8.0)
    # At init, B = 0 => LoRA output must exactly equal base output
    assert torch.allclose(lora(x), y_base, atol=1e-6)
    # Base parameters must be frozen, LoRA A/B must be trainable
    assert not lora.base.weight.requires_grad
    assert lora.lora_A.requires_grad and lora.lora_B.requires_grad

    # After non-zero update to B, merged and unmerged forward must match exactly
    with torch.no_grad():
        lora.lora_B.normal_(0.0, 0.1)
    y_unmerged = lora(x)
    lora.merge_weights()
    assert lora.merged is True
    y_merged = lora(x)
    assert torch.allclose(y_unmerged, y_merged, atol=1e-5)

    lora.unmerge_weights()
    assert lora.merged is False
    assert torch.allclose(lora(x), y_unmerged, atol=1e-5)

    # Parameter savings check
    stats = m06.parameter_summary(lora)
    assert stats["trainable_params"] == 4 * 64 + 48 * 4
    assert stats["trainable_pct"] < 20.0


def test_06_int8_and_int4_quantization_bounds_and_fidelity() -> None:
    torch.manual_seed(0)
    w = torch.randn(64, 64) * 0.5
    q8, s8 = m06.quantize_int8_absmax(w, per_channel=True)
    r8 = m06.dequantize_int8_absmax(q8, s8)
    m8 = m06.reconstruction_metrics(w, r8)

    q4, s4, shp = m06.quantize_int4_groupwise(w, group_size=32)
    r4 = m06.dequantize_int4_groupwise(q4, s4, shp)
    m4 = m06.reconstruction_metrics(w, r4)

    assert q8.dtype == torch.int8 and int(q8.min()) >= -127 and int(q8.max()) <= 127
    assert q4.dtype == torch.int8 and int(q4.min()) >= -7 and int(q4.max()) <= 7
    assert m8["mse"] < m4["mse"]
    assert m8["sqnr_db"] > 35.0
    assert m4["sqnr_db"] > 15.0


def test_06_unstructured_and_structured_2_4_pruning() -> None:
    torch.manual_seed(0)
    w = torch.randn(32, 64)
    w_u, m_u = m06.unstructured_magnitude_prune(w, sparsity=0.75)
    achieved = 1.0 - float(m_u.float().mean().item())
    assert math.isclose(achieved, 0.75, abs_tol=1e-3)
    assert torch.all(w_u[~m_u] == 0.0)

    w_24, m_24 = m06.structured_2_4_prune(w)
    block_nnz = m_24.reshape(-1, 4).sum(dim=-1)
    assert torch.all(block_nnz == 2)
    assert math.isclose(1.0 - float(m_24.float().mean().item()), 0.5, abs_tol=1e-6)


def test_06_knowledge_distillation_loss_decreases() -> None:
    res = m06.run_distillation_demo(seed=42)
    assert res["kd_end_loss"] < res["kd_start_loss"] * 0.5
    assert res["student_acc"] > 0.75
    assert res["student_params"] < res["teacher_params"]


# =========================================================================
# Module 07: RLHF, Bradley-Terry RM, PPO & DPO
# =========================================================================


def test_07_bradley_terry_and_kl_reward_identity() -> None:
    r_w = torch.tensor([2.0, 3.0])
    r_l = torch.tensor([1.0, 0.5])
    loss, acc = m07.bradley_terry_loss(r_w, r_l)
    assert float(loss) > 0.0 and acc == 1.0

    # When policy == ref, KL penalty must be exactly zero
    lp = torch.tensor([-4.0, -5.0])
    kl_r, mean_kl = m07.compute_kl_regularized_reward(r_w, lp, lp, beta=0.2)
    assert torch.allclose(kl_r, r_w)
    assert math.isclose(float(mean_kl), 0.0, abs_tol=1e-7)


def test_07_ppo_clipped_surrogate_clips_large_ratio() -> None:
    logp_old = torch.tensor([-2.0, -2.0])
    logp_new = torch.tensor([-1.0, -2.0])  # ratio[0] = e^1 ~= 2.718 > 1.2
    adv = torch.tensor([1.0, 1.0])
    loss, clip_frac = m07.ppo_clipped_surrogate_loss(logp_new, logp_old, adv, clip_eps=0.2)
    # Expected surrogate: min(2.718, 1.2) = 1.2 for item 0, 1.0 for item 1 => mean = 1.1 => loss = -1.1
    assert math.isclose(float(loss), -1.1, abs_tol=1e-5)
    assert math.isclose(float(clip_frac), 0.5, abs_tol=1e-5)


def test_07_dpo_gradient_direction_and_margin_increase() -> None:
    # Check analytical gradient direction: dL/d(pol_chosen_logp) < 0, dL/d(pol_rejected_logp) > 0
    pc = torch.tensor([-5.0, -4.0], requires_grad=True)
    pr = torch.tensor([-5.0, -4.0], requires_grad=True)
    rc = torch.tensor([-5.0, -4.0])
    rr = torch.tensor([-5.0, -4.0])
    out = m07.dpo_loss(pc, pr, rc, rr, beta=0.2)
    out["loss"].backward()
    assert torch.all(pc.grad < 0)  # gradient descent increases chosen logp
    assert torch.all(pr.grad > 0)  # gradient descent decreases rejected logp
    assert torch.allclose(pc.grad, -pr.grad, atol=1e-6)

    # Full DPO optimization check
    res = m07.demo()
    assert res["dpo_end_loss"] < res["dpo_start_loss"] * 0.2
    assert res["dpo_end_margin"] > res["dpo_start_margin"] + 1.0
    assert res["dpo_acc"] >= 0.95


# =========================================================================
# Module 08: Hybrid RAG (BM25 + Dense + RRF) & Knowledge Graph Embeddings
# =========================================================================


def test_08_bm25_dense_and_rrf_retrieval() -> None:
    rag = m08.HybridRAGRetriever(embed_dim=8, rrf_k=60).fit(m08.RAG_DOCUMENTS)
    res = rag.search("Byte pair encoding merges frequent character pairs", top_k=3)
    assert res["bm25"][0][0] == "doc_bpe"
    assert res["hybrid_rrf"][0][0] == "doc_bpe"

    # RRF mathematical formula check
    r1 = [("a", 10.0), ("b", 5.0)]
    r2 = [("b", 9.0), ("a", 4.0)]
    fused = dict(m08.reciprocal_rank_fusion([r1, r2], rrf_k=60))
    expected = 1.0 / 61.0 + 1.0 / 62.0
    assert math.isclose(fused["a"], expected, abs_tol=1e-9)
    assert math.isclose(fused["b"], expected, abs_tol=1e-9)


def test_08_kg_train_test_strictly_disjoint() -> None:
    assert set(m08.MINI_KG_TRAIN).isdisjoint(set(m08.MINI_KG_TEST))


@pytest.mark.parametrize("cls", [m08.TransE, m08.RotatE, m08.DistMult, m08.ComplEx])
def test_08_kg_models_train_and_filtered_ranking_bounds(cls: type) -> None:
    e2i, r2i, tr_idx, te_idx = m08.encode_kg(m08.MINI_KG_TRAIN, m08.MINI_KG_TEST)
    all_true = set(tr_idx) | set(te_idx)
    model = cls(len(e2i), len(r2i), dim=16)
    losses = m08.train_kge_model(model, tr_idx, len(e2i), epochs=150, lr=0.03, seed=42)
    assert losses[-1] < losses[0] * 0.35

    metrics = m08.evaluate_kg_filtered(model, te_idx, all_true, len(e2i))
    assert 0.0 < metrics["MRR"] <= 1.0
    assert 0.0 <= metrics["Hits@1"] <= metrics["Hits@3"] <= metrics["Hits@10"] <= 1.0


def test_08_kg_filtered_ranking_excludes_other_true_triples() -> None:
    """Verify filtered evaluation ignores other true answers when computing rank."""
    # Construct deterministic scoring model where entity 0 and 1 are both true tails for (0,0,?)
    class FixedScoreKGE(m08.BaseKGE):
        def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            # Give entity 0 score 10.0, entity 1 score 5.0, entity 2 score 1.0
            table = torch.tensor([10.0, 5.0, 1.0])
            return table[t]

    model = FixedScoreKGE(3, 1, 4)
    all_true = {(0, 0, 0), (0, 0, 1)}
    # Tail query (0, 0, 1): entity 0 has higher score (10 > 5) but is in all_true so MUST be filtered out => rank 1!
    eval_triples = [(0, 0, 1)]
    # Check tail rank directly using filtered mask logic via evaluate_kg_filtered
    # Note: for head query (?, 0, 1), score is table[t]=5.0 for all h, so none strictly greater => rank 1 too!
    metrics = m08.evaluate_kg_filtered(model, eval_triples, all_true, num_entities=3)
    assert math.isclose(metrics["MRR"], 1.0, abs_tol=1e-6)
    assert math.isclose(metrics["Hits@1"], 1.0, abs_tol=1e-6)


# =========================================================================
# Module 09: Mechanistic Interpretability
# =========================================================================


def test_09_qk_ov_circuit_algebraic_exactness() -> None:
    torch.manual_seed(42)
    model = m09.TinyInterpTransformer(vocab_size=20, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    circuits = m09.compute_qk_ov_circuits(model, layer_idx=0, head_idx=1)

    assert circuits["W_QK"].shape == (32, 32)
    assert circuits["W_OV"].shape == (32, 32)
    assert circuits["full_QK"].shape == (20, 20)
    assert circuits["full_OV"].shape == (20, 20)

    # Verify x @ W_Q @ (y @ W_K)^T == x @ W_QK @ y^T and (v @ W_V) @ W_O == v @ W_OV
    attn = model.blocks[0].attn
    x = torch.randn(5, 32)
    y = torch.randn(5, 32)
    lhs_qk = (x @ attn.W_Q[1]) @ (y @ attn.W_K[1]).T
    rhs_qk = x @ circuits["W_QK"] @ y.T
    assert torch.allclose(lhs_qk, rhs_qk, atol=1e-5)

    lhs_ov = (x @ attn.W_V[1]) @ attn.W_O[1]
    rhs_ov = x @ circuits["W_OV"]
    assert torch.allclose(lhs_ov, rhs_ov, atol=1e-5)


def test_09_residual_decomposition_and_logit_lens_exactness() -> None:
    torch.manual_seed(42)
    model = m09.TinyInterpTransformer(vocab_size=20, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    model.eval()
    ids = torch.tensor([[1, 15, 4, 17, 8, 11, 4]], dtype=torch.long)

    components, recon_err = m09.decompose_residual_stream(model, ids)
    assert recon_err < 1e-5
    assert "L0_H0" in components and "L1_MLP" in components

    ll = m09.logit_lens(model, ids)
    assert ll["logits"].shape == (3, 1, 7, 20)  # embed + layer_0 + layer_1
    assert ll["probs"].shape == (3, 1, 7, 20)
    assert torch.allclose(ll["probs"].sum(dim=-1), torch.ones(3, 1, 7), atol=1e-5)
    # Final logit lens stage must exactly match model forward logits
    assert torch.allclose(ll["logits"][-1], model(ids), atol=1e-5)


def test_09_associative_recall_and_activation_patching_recovery() -> None:
    model, losses, acc = m09.train_associative_recall_model(steps=240, batch_size=64, seed=42)
    assert losses[-1] < losses[0] * 0.15
    assert acc >= 0.90

    clean_ids = torch.tensor([[1, 15, 4, 17, 8, 11, 4]], dtype=torch.long)
    corrupt_ids = torch.tensor([[1, 15, 4, 12, 8, 11, 4]], dtype=torch.long)
    patch = m09.activation_patching(model, clean_ids, corrupt_ids, target_id=17, foil_id=12)
    rec = patch["recovery_matrix"]

    assert rec.shape == (3, 7)
    assert patch["clean_logit_diff"] > 2.0
    assert patch["corrupt_logit_diff"] < -2.0
    # Patching at the corrupted value position (pos=3) in embed stage or final query (pos=6) in layer_1 must recover ~1.0
    assert float(rec[0, 3]) > 0.85
    assert float(rec[-1, 6]) > 0.85


# =========================================================================
# Notebook Suite Schema Validation
# =========================================================================


def test_10_all_six_notebooks_exist_and_validate() -> None:
    import nbformat

    nb_dir = CODE_ROOT.parent / "10_Notebooks"
    expected = [
        "Lab01_Statistical_LMs_and_Tokenization.ipynb",
        "Lab02_Word_Embeddings_Word2Vec_GloVe.ipynb",
        "Lab03_Seq2Seq_Attention_and_Decoding.ipynb",
        "Lab04_Transformer_From_Scratch_PyTorch.ipynb",
        "Lab05_PEFT_LoRA_Quantization_and_DPO.ipynb",
        "Lab06_RAG_Knowledge_Graphs_and_MechInterp.ipynb",
    ]
    for name in expected:
        p = nb_dir / name
        assert p.exists(), f"Missing notebook: {p}"
        nb = nbformat.read(p, as_version=4)
        nbformat.validate(nb)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert len(code_cells) >= 3
        assert all(c.execution_count is not None for c in code_cells)

