# Large Language Models: From First Principles to Frontier Systems — Companion Code Repository

Complete, deterministic, offline-runnable chapter-wise Python and PyTorch companion code, Jupyter notebooks, and 64-test `pytest` verification suite accompanying the self-study monograph built upon **NPTEL 106102576 — Introduction to Large Language Models (LLMs)** (*IIT Delhi & IIT Bombay*).

> **Independent Educational Repository:** All implementations are independently authored for self-study and are not officially endorsed by NPTEL, IIT Delhi, or IIT Bombay.

## Quick Setup & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run all 14 core PyTorch/Python demos (deterministic offline CPU/MPS)
python run_all_demos.py
python run_advanced_demos.py

# Run complete 64-test verification suite
pytest -v tests/
```

## Chapter-Wise Code Directory (All 32 Chapters)

| Ch | Chapter & Runnable Entrypoint | Core PyTorch/Python Module | Jupyter Lab |
|---:|---|---|---|
| 01 | [Chapter 1: LLM Landscape & NLP Foundations](chapters/ch01_nlp_foundations/) | [`src/01_statistical_lm.py`](src/01_statistical_lm.py) | [`Lab01_Statistical_LMs_and_Tokenization.ipynb`](notebooks/Lab01_Statistical_LMs_and_Tokenization.ipynb) |
| 02 | [Chapter 2: Mathematical & ML Refresher for LLMs](chapters/ch02_math_ml_refresher/) | [`src/01_statistical_lm.py`](src/01_statistical_lm.py) | [`Lab01_Statistical_LMs_and_Tokenization.ipynb`](notebooks/Lab01_Statistical_LMs_and_Tokenization.ipynb) |
| 03 | [Chapter 3: Statistical Language Models, Smoothing & Perplexity](chapters/ch03_statistical_lms_perplexity/) | [`src/01_statistical_lm.py`](src/01_statistical_lm.py) | [`Lab01_Statistical_LMs_and_Tokenization.ipynb`](notebooks/Lab01_Statistical_LMs_and_Tokenization.ipynb) |
| 04 | [Chapter 4: Deep Learning Foundations & PyTorch Mastery](chapters/ch04_deep_learning_pytorch/) | [`src/02_word_embeddings.py`](src/02_word_embeddings.py) | [`Lab02_Word_Embeddings_Word2Vec_GloVe.ipynb`](notebooks/Lab02_Word_Embeddings_Word2Vec_GloVe.ipynb) |
| 05 | [Chapter 5: Word Representations — Word2Vec, fastText & GloVe](chapters/ch05_word_embeddings/) | [`src/02_word_embeddings.py`](src/02_word_embeddings.py) | [`Lab02_Word_Embeddings_Word2Vec_GloVe.ipynb`](notebooks/Lab02_Word_Embeddings_Word2Vec_GloVe.ipynb) |
| 06 | [Chapter 6: Subword Tokenization — BPE, WordPiece, Unigram & SentencePiece](chapters/ch06_subword_tokenization/) | [`src/03_tokenization.py`](src/03_tokenization.py) | [`Lab01_Statistical_LMs_and_Tokenization.ipynb`](notebooks/Lab01_Statistical_LMs_and_Tokenization.ipynb) |
| 07 | [Chapter 7: Neural Language Models — CNN, RNN, LSTM & GRU](chapters/ch07_neural_lms_rnn_lstm_gru/) | [`src/04_seq2seq_attention_decoding.py`](src/04_seq2seq_attention_decoding.py) | [`Lab03_Seq2Seq_Attention_and_Decoding.ipynb`](notebooks/Lab03_Seq2Seq_Attention_and_Decoding.ipynb) |
| 08 | [Chapter 8: Sequence-to-Sequence Models & Decoding Strategies](chapters/ch08_seq2seq_and_decoding/) | [`src/04_seq2seq_attention_decoding.py`](src/04_seq2seq_attention_decoding.py) | [`Lab03_Seq2Seq_Attention_and_Decoding.ipynb`](notebooks/Lab03_Seq2Seq_Attention_and_Decoding.ipynb) |
| 09 | [Chapter 9: The Attention Mechanism — Bahdanau & Luong](chapters/ch09_seq2seq_attention/) | [`src/04_seq2seq_attention_decoding.py`](src/04_seq2seq_attention_decoding.py) | [`Lab03_Seq2Seq_Attention_and_Decoding.ipynb`](notebooks/Lab03_Seq2Seq_Attention_and_Decoding.ipynb) |
| 10 | [Chapter 10: The Transformer Architecture Deep Dive](chapters/ch10_transformer_architecture/) | [`src/05_transformer_from_scratch.py`](src/05_transformer_from_scratch.py) | [`Lab04_Transformer_From_Scratch_PyTorch.ipynb`](notebooks/Lab04_Transformer_From_Scratch_PyTorch.ipynb) |
| 11 | [Chapter 11: Building a Transformer from Scratch in PyTorch](chapters/ch11_transformer_pytorch/) | [`src/05_transformer_from_scratch.py`](src/05_transformer_from_scratch.py) | [`Lab04_Transformer_From_Scratch_PyTorch.ipynb`](notebooks/Lab04_Transformer_From_Scratch_PyTorch.ipynb) |
| 12 | [Chapter 12: Pre-Training Strategies (ELMo, BERT, GPT, T5) & HuggingFace](chapters/ch12_pretraining_huggingface/) | [`src/05_transformer_from_scratch.py`](src/05_transformer_from_scratch.py) | [`Lab04_Transformer_From_Scratch_PyTorch.ipynb`](notebooks/Lab04_Transformer_From_Scratch_PyTorch.ipynb) |
| 13 | [Chapter 13: Instruction Tuning, Prompting & POSIX Sensitivity](chapters/ch13_instruction_tuning_prompting/) | [`src/07_rlhf_dpo_alignment.py`](src/07_rlhf_dpo_alignment.py) | [`Lab05_PEFT_LoRA_Quantization_and_DPO.ipynb`](notebooks/Lab05_PEFT_LoRA_Quantization_and_DPO.ipynb) |
| 14 | [Chapter 14: LLM Alignment — RLHF, Bradley-Terry, PPO & DPO](chapters/ch14_alignment_rlhf_ppo_dpo/) | [`src/07_rlhf_dpo_alignment.py`](src/07_rlhf_dpo_alignment.py) | [`Lab05_PEFT_LoRA_Quantization_and_DPO.ipynb`](notebooks/Lab05_PEFT_LoRA_Quantization_and_DPO.ipynb) |
| 15 | [Chapter 15: PEFT (LoRA/QLoRA) & Compression (Quantization, Pruning, KD)](chapters/ch15_peft_lora_compression/) | [`src/06_peft_lora_compression.py`](src/06_peft_lora_compression.py) | [`Lab05_PEFT_LoRA_Quantization_and_DPO.ipynb`](notebooks/Lab05_PEFT_LoRA_Quantization_and_DPO.ipynb) |
| 16 | [Chapter 16: Open-Book QA & Retrieval-Augmented Generation (RAG)](chapters/ch16_open_book_qa_rag/) | [`src/08_rag_and_kg_embeddings.py`](src/08_rag_and_kg_embeddings.py) | [`Lab06_RAG_Knowledge_Graphs_and_MechInterp.ipynb`](notebooks/Lab06_RAG_Knowledge_Graphs_and_MechInterp.ipynb) |
| 17 | [Chapter 17: Knowledge Graphs, Completion & Translation/Rotation Models](chapters/ch17_knowledge_graphs_transe_rotate/) | [`src/08_rag_and_kg_embeddings.py`](src/08_rag_and_kg_embeddings.py) | [`Lab06_RAG_Knowledge_Graphs_and_MechInterp.ipynb`](notebooks/Lab06_RAG_Knowledge_Graphs_and_MechInterp.ipynb) |
| 18 | [Chapter 18: Multiplicative, Hierarchical & Temporal Knowledge Graphs](chapters/ch18_multiplicative_hierarchical_temporal_kgs/) | [`src/08_rag_and_kg_embeddings.py`](src/08_rag_and_kg_embeddings.py) | [`Lab06_RAG_Knowledge_Graphs_and_MechInterp.ipynb`](notebooks/Lab06_RAG_Knowledge_Graphs_and_MechInterp.ipynb) |
| 19 | [Chapter 19: Residual Stream Perspective & Mechanistic Interpretability](chapters/ch19_residual_stream_mech_interp/) | [`src/09_mechanistic_interpretability.py`](src/09_mechanistic_interpretability.py) | [`Lab06_RAG_Knowledge_Graphs_and_MechInterp.ipynb`](notebooks/Lab06_RAG_Knowledge_Graphs_and_MechInterp.ipynb) |
| 20 | [Chapter 20: Frontier LLM Families & Responsible AI](chapters/ch20_frontier_llms_responsible_ai/) | [`src/14_eval_judge_and_redteam.py`](src/14_eval_judge_and_redteam.py) | — |
| 21 | [Chapter 21: Data Engineering, Curation & Scaling Laws](chapters/ch21_data_engineering_scaling_laws/) | [`src/01_statistical_lm.py`](src/01_statistical_lm.py) | — |
| 22 | [Chapter 22: Distributed Training, ZeRO/FSDP & Mixed Precision](chapters/ch22_distributed_training_mixed_precision/) | [`src/05_transformer_from_scratch.py`](src/05_transformer_from_scratch.py) | — |
| 23 | [Chapter 23: Modern Attention, FlashAttention, GQA/MLA & Sparse MoE](chapters/ch23_modern_attention_flash_moe/) | [`src/10_moe_flash_kvcache.py`](src/10_moe_flash_kvcache.py) | — |
| 24 | [Chapter 24: High-Throughput Inference, KV Cache, PagedAttention & Speculative Decoding](chapters/ch24_inference_vllm_speculative/) | [`src/10_moe_flash_kvcache.py`](src/10_moe_flash_kvcache.py) | — |
| 25 | [Chapter 25: Test-Time Compute, Reasoning & GRPO](chapters/ch25_test_time_compute_grpo/) | [`src/11_grpo_and_test_time_compute.py`](src/11_grpo_and_test_time_compute.py) | — |
| 26 | [Chapter 26: Tool Use, Function Calling, MCP & Autonomous Agents](chapters/ch26_tool_use_mcp_agents/) | [`src/12_agent_tools_and_graphrag.py`](src/12_agent_tools_and_graphrag.py) | — |
| 27 | [Chapter 27: Production RAG & GraphRAG Engineering](chapters/ch27_production_rag_graphrag/) | [`src/12_agent_tools_and_graphrag.py`](src/12_agent_tools_and_graphrag.py) | — |
| 28 | [Chapter 28: Multimodal Foundation Models (Vision, Audio & Video)](chapters/ch28_multimodal_vlms_audio_video/) | [`src/13_multimodal_clip_and_ssm.py`](src/13_multimodal_clip_and_ssm.py) | — |
| 29 | [Chapter 29: Comprehensive LLM Evaluation Science](chapters/ch29_llm_evaluation_science/) | [`src/14_eval_judge_and_redteam.py`](src/14_eval_judge_and_redteam.py) | — |
| 30 | [Chapter 30: LLM Security, Adversarial Attacks & Red-Teaming](chapters/ch30_llm_security_red_teaming/) | [`src/14_eval_judge_and_redteam.py`](src/14_eval_judge_and_redteam.py) | — |
| 31 | [Chapter 31: Beyond Vanilla Transformers — SSMs, Mamba & Diffusion LMs](chapters/ch31_beyond_transformers_ssm_mamba/) | [`src/13_multimodal_clip_and_ssm.py`](src/13_multimodal_clip_and_ssm.py) | — |
| 32 | [Chapter 32: Enterprise LLMOps, Economics & Governance](chapters/ch32_enterprise_llmops_governance/) | [`src/14_eval_judge_and_redteam.py`](src/14_eval_judge_and_redteam.py) | — |

## Core Modules (`src/`)
- `01_statistical_lm.py` — N-gram LMs, Laplace, Add-$k$, Linear Interpolation, Modified Kneser-Ney & Perplexity
- `02_word_embeddings.py` — Word2Vec SGNS, GloVe WLS & 3CosAdd Analogies
- `03_tokenization.py` — Byte-Pair Encoding (BPE) & WordPiece from scratch
- `04_seq2seq_attention_decoding.py` — RNN/LSTM/GRU, Bahdanau & Luong Attention, Greedy/Beam/Temperature/Top-$k$/Top-$p$
- `05_transformer_from_scratch.py` — Full `GPTModel` (RoPE + RMSNorm + SwiGLU) & `EncoderDecoderTransformer`
- `06_peft_lora_compression.py` — LoRA (lossless merge), INT8/INT4 Quantization, Unstructured & 2:4 Pruning, Knowledge Distillation
- `07_rlhf_dpo_alignment.py` — Bradley-Terry Reward Model, PPO-Clip & Closed-Form DPO
- `08_rag_and_kg_embeddings.py` — Hybrid BM25 + Dense + RRF RAG & TransE/RotatE/DistMult/ComplEx Filtered KG Evaluation
- `09_mechanistic_interpretability.py` — Additive Residual Stream Decomposition, $W_{QK}/W_{OV}$ Circuits, Logit Lens & Activation Patching
- `10_moe_flash_kvcache.py` — Sparse Top-2 MoE with Aux Load Balancing, Tiled Online Safe-Softmax FlashAttention & KV Cache
- `11_grpo_and_test_time_compute.py` — Critic-Free GRPO ($k_3$ KL) & Best-of-$N$ vs Majority-Voting Scaling Simulator
- `12_agent_tools_and_graphrag.py` — ReAct Tool-Calling Agent (JSON Schema Repair) & Multi-Hop Community GraphRAG
- `13_multimodal_clip_and_ssm.py` — Dual-Encoder Patchified `TinyCLIP` (Symmetric InfoNCE) & Selective SSM (Mamba-Style ZOH Scan)
- `14_eval_judge_and_redteam.py` — Bradley-Terry Arena Elo MLE, Paired Bootstrap CIs & Multi-Layer Prompt Injection Guard
