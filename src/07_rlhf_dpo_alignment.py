"""Module 07: RLHF, Bradley-Terry Reward Modeling, PPO & DPO Alignment.

Implements from scratch in PyTorch:
  - Bradley-Terry Reward Model & pairwise preference NLL loss
  - KL-regularized RLHF reward: r_phi(x, y) - beta * (log pi_theta - log pi_ref)
  - PPO clipped surrogate objective (Schulman et al., 2017)
  - Direct Preference Optimization (DPO, Rafailov et al., 2023) closed-form loss
  - End-to-end synthetic alignment verification demonstrating chosen/rejected
    reward margin growth and 100% preference accuracy
"""

from __future__ import annotations

import copy
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BradleyTerryRewardModel(nn.Module):
    """Sequence-level scalar reward model r_phi(x, y) trained on preference pairs."""

    def __init__(self, vocab_size: int, d_model: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1),
        )

    def forward(self, seq_ids: torch.Tensor) -> torch.Tensor:
        """Return scalar reward [B] for token sequences [B, T]."""
        pooled = self.emb(seq_ids).mean(dim=1)
        return self.net(pooled).squeeze(-1)


def bradley_terry_loss(
    chosen_rewards: torch.Tensor, rejected_rewards: torch.Tensor
) -> Tuple[torch.Tensor, float]:
    """Pairwise Bradley-Terry loss: -E[log sigmoid(r(x, y_w) - r(x, y_l))]."""
    diff = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(diff).mean()
    acc = float((diff > 0).float().mean().item())
    return loss, acc


def compute_kl_regularized_reward(
    rewards: torch.Tensor,
    policy_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    beta: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute RLHF KL-penalized reward r - beta * (log pi - log pi_ref) and mean KL."""
    kl_term = policy_logps - ref_logps
    kl_reward = rewards - beta * kl_term
    return kl_reward, kl_term.mean()


def ppo_clipped_surrogate_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """PPO clipped surrogate objective: -E[min(ratio * A, clip(ratio, 1-e, 1+e) * A)]."""
    ratios = torch.exp(logp_new - logp_old)
    unclipped = ratios * advantages
    clipped = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    loss = -torch.minimum(unclipped, clipped).mean()
    clip_frac = ((ratios - 1.0).abs() > clip_eps).float().mean()
    return loss, clip_frac


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> Dict[str, torch.Tensor]:
    """Closed-form Direct Preference Optimization (DPO) loss (Rafailov et al., 2023).

    L_DPO = -E[log sigma(beta * ((log pi(y_w|x) - log pi_ref(y_w|x))
                                - (log pi(y_l|x) - log pi_ref(y_l|x))))]
    """
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    logits = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(logits).mean()
    margin = logits.detach().mean()
    accuracy = (logits > 0).float().mean().detach()
    return {
        "loss": loss,
        "chosen_rewards": chosen_rewards.detach(),
        "rejected_rewards": rejected_rewards.detach(),
        "margin": margin,
        "accuracy": accuracy,
    }


class TinyCausalPolicy(nn.Module):
    """Lightweight causal GRU policy supporting conditional sequence log-probabilities."""

    def __init__(self, vocab_size: int, d_model: int = 32) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.emb(input_ids))
        return self.lm_head(h)

    def response_logprobs(
        self, prompt_ids: torch.Tensor, response_ids: torch.Tensor
    ) -> torch.Tensor:
        """Compute sum_{t in response} log P(y_t | x, y_{<t}) for each batch item."""
        full = torch.cat([prompt_ids, response_ids], dim=1)
        logits = self.forward(full[:, :-1])  # predicts full[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)

        prompt_len = prompt_ids.size(1)
        resp_len = response_ids.size(1)
        resp_log_probs = log_probs[:, prompt_len - 1 : prompt_len - 1 + resp_len, :]
        gathered = resp_log_probs.gather(-1, response_ids.unsqueeze(-1)).squeeze(-1)
        return gathered.sum(dim=-1)


def make_synthetic_preferences(
    num_pairs: int = 64,
    prompt_len: int = 3,
    resp_len: int = 4,
    vocab_size: int = 20,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create synthetic preference pairs where chosen tokens come from [2..10] and rejected from [11..19]."""
    g = torch.Generator().manual_seed(seed)
    prompts = torch.randint(0, vocab_size, (num_pairs, prompt_len), generator=g)
    chosen = torch.randint(2, 11, (num_pairs, resp_len), generator=g)
    rejected = torch.randint(11, vocab_size, (num_pairs, resp_len), generator=g)
    return prompts, chosen, rejected


def demo() -> Dict[str, object]:
    """Run Bradley-Terry RM training, PPO update verification, and DPO alignment."""
    print("=" * 72)
    print("Module 07: RLHF, Bradley-Terry RM, PPO & DPO Alignment")
    print("=" * 72)
    torch.manual_seed(42)

    vocab_size = 20
    prompts, chosen, rejected = make_synthetic_preferences(
        num_pairs=64, prompt_len=3, resp_len=4, vocab_size=vocab_size, seed=42
    )

    # 1. Bradley-Terry Reward Model training
    rm = BradleyTerryRewardModel(vocab_size=vocab_size, d_model=32)
    rm_opt = torch.optim.Adam(rm.parameters(), lr=0.02)
    chosen_full = torch.cat([prompts, chosen], dim=1)
    rejected_full = torch.cat([prompts, rejected], dim=1)

    rm_losses: List[float] = []
    rm_acc = 0.0
    for _ in range(60):
        rm_opt.zero_grad()
        r_w = rm(chosen_full)
        r_l = rm(rejected_full)
        loss, rm_acc = bradley_terry_loss(r_w, r_l)
        loss.backward()
        rm_opt.step()
        rm_losses.append(float(loss.item()))

    print(
        f"Bradley-Terry Reward Model: loss {rm_losses[0]:.4f} -> {rm_losses[-1]:.4f}, "
        f"pairwise acc = {rm_acc * 100:.1f}%"
    )

    # 2. KL-Regularized Reward + PPO Clipped Surrogate Step
    ppo_policy = TinyCausalPolicy(vocab_size=vocab_size, d_model=32)
    ppo_ref = copy.deepcopy(ppo_policy)
    for p in ppo_ref.parameters():
        p.requires_grad = False

    with torch.no_grad():
        old_logp = ppo_policy.response_logprobs(prompts, chosen)
        ref_logp = ppo_ref.response_logprobs(prompts, chosen)
        raw_r = rm(chosen_full)
        kl_r, mean_kl = compute_kl_regularized_reward(raw_r, old_logp, ref_logp, beta=0.1)
        advantages = (kl_r - kl_r.mean()) / (kl_r.std() + 1e-8)

    ppo_opt = torch.optim.Adam(ppo_policy.parameters(), lr=0.01)
    ppo_losses: List[float] = []
    for _ in range(10):
        ppo_opt.zero_grad()
        new_logp = ppo_policy.response_logprobs(prompts, chosen)
        p_loss, clip_frac = ppo_clipped_surrogate_loss(new_logp, old_logp, advantages, clip_eps=0.2)
        p_loss.backward()
        ppo_opt.step()
        ppo_losses.append(float(p_loss.item()))
    print(
        f"PPO Clipped Surrogate (10 steps): objective {ppo_losses[0]:+.4f} -> {ppo_losses[-1]:+.4f}, "
        f"initial KL={float(mean_kl):.4f}, final clip_frac={float(clip_frac):.2f}"
    )

    # 3. Direct Preference Optimization (DPO)
    dpo_policy = TinyCausalPolicy(vocab_size=vocab_size, d_model=32)
    dpo_ref = copy.deepcopy(dpo_policy)
    for p in dpo_ref.parameters():
        p.requires_grad = False

    with torch.no_grad():
        ref_chosen_lp = dpo_ref.response_logprobs(prompts, chosen)
        ref_rejected_lp = dpo_ref.response_logprobs(prompts, rejected)

    dpo_opt = torch.optim.Adam(dpo_policy.parameters(), lr=0.015)
    dpo_loss_hist: List[float] = []
    dpo_margin_hist: List[float] = []
    final_acc = 0.0

    for _ in range(60):
        dpo_opt.zero_grad()
        pol_chosen_lp = dpo_policy.response_logprobs(prompts, chosen)
        pol_rejected_lp = dpo_policy.response_logprobs(prompts, rejected)
        out = dpo_loss(pol_chosen_lp, pol_rejected_lp, ref_chosen_lp, ref_rejected_lp, beta=0.2)
        out["loss"].backward()
        dpo_opt.step()
        dpo_loss_hist.append(float(out["loss"].item()))
        dpo_margin_hist.append(float(out["margin"].item()))
        final_acc = float(out["accuracy"].item())

    print(
        f"DPO Alignment (beta=0.2):   loss {dpo_loss_hist[0]:.4f} -> {dpo_loss_hist[-1]:.4f} | "
        f"margin {dpo_margin_hist[0]:+.4f} -> {dpo_margin_hist[-1]:+.4f} | "
        f"pref acc = {final_acc * 100:.1f}%"
    )

    return {
        "rm_end_loss": rm_losses[-1],
        "rm_acc": rm_acc,
        "ppo_start_loss": ppo_losses[0],
        "ppo_end_loss": ppo_losses[-1],
        "dpo_start_loss": dpo_loss_hist[0],
        "dpo_end_loss": dpo_loss_hist[-1],
        "dpo_start_margin": dpo_margin_hist[0],
        "dpo_end_margin": dpo_margin_hist[-1],
        "dpo_acc": final_acc,
    }


if __name__ == "__main__":
    demo()
