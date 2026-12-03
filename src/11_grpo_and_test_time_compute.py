"""Module 11: Group Relative Policy Optimization (GRPO) & Test-Time Compute Scaling.

Implements from scratch in PyTorch and NumPy:
  - compute_group_advantages: Critic-free group-relative advantage normalization
        A_i = (r_i - mean(r_G)) / (std(r_G) + eps)
  - unbiased_kl_k3: Schulman (2020) / DeepSeekMath non-negative unbiased KL estimator
        k3 = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1 >= 0
  - grpo_loss: Complete GRPO clipped surrogate + k3 KL regularization objective
    (supports both sequence-level [B, G] and token-level [B, G, T] log-probs)
  - train_grpo_math_policy: End-to-end verifiable-math reasoning policy trained
    purely with rule-based rewards and GRPO (zero critic/value network)
  - simulate_test_time_scaling: Quantitative scaling comparison across
    N in {1, 4, 8, 16, 32} for Pass@1, Majority Voting (Self-Consistency),
    Best-of-N (Verifier-Guided), and Oracle Pass@N
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================================
# Part 1: GRPO Objective (Critic-Free Group Advantages + Clipped Ratio + k3 KL)
# =========================================================================


def compute_group_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute critic-free group-relative normalized advantages along the group axis.

    Given rewards of shape [B, G] (B prompts, G sampled completions per prompt):
        A_{b, i} = (r_{b, i} - mu_b) / (sigma_b + eps)
    where mu_b and sigma_b are the population mean and std across group G.
    """
    if rewards.ndim != 2:
        raise ValueError(f"Expected rewards of shape [B, G], got {tuple(rewards.shape)}")
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    return (rewards - mean) / (std + eps)


def unbiased_kl_k3(policy_logps: torch.Tensor, ref_logps: torch.Tensor) -> torch.Tensor:
    """Schulman (2020) / DeepSeekMath k3 KL divergence estimator.

    Let log_ratio = log pi_ref(o) - log pi_theta(o). Then:
        k3 = exp(log_ratio) - log_ratio - 1
    By convexity of exp(x), k3 >= 0 everywhere and k3 == 0 iff pi_theta == pi_ref.
    """
    log_ratio = ref_logps - policy_logps
    # Clamp exponent argument for numerical safety during extreme policy updates
    clamped = torch.clamp(log_ratio, min=-20.0, max=20.0)
    return torch.exp(clamped) - clamped - 1.0


def grpo_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    rewards: torch.Tensor,
    clip_eps: float = 0.2,
    beta: float = 0.04,
    eps: float = 1e-8,
    token_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Group Relative Policy Optimization (GRPO) loss (Shao et al., 2024; DeepSeek-R1).

    L_GRPO = -E[ min(r * A, clip(r, 1 - clip_eps, 1 + clip_eps) * A) - beta * k3(pi || pi_ref) ]

    Args:
        policy_logps: Current policy log-probs, shape [B, G] or [B, G, T].
        old_logps: Snapshot policy log-probs from sampling step, matching shape.
        ref_logps: Frozen reference policy log-probs, matching shape.
        rewards: Verifiable scalar rewards for each completion, shape [B, G].
        clip_eps: PPO clipping epsilon.
        beta: KL penalty coefficient.
        eps: Numerical stabilizer in group standard deviation.
        token_mask: Optional binary mask [B, G, T] when using token-level log-probs.

    Returns:
        Dictionary with loss, surrogate_loss, kl_penalty, advantages, mean_ratio, clip_frac.
    """
    advantages = compute_group_advantages(rewards, eps=eps)  # [B, G]
    adv_expanded = advantages.unsqueeze(-1) if policy_logps.ndim == 3 else advantages

    log_prob_diff = torch.clamp(policy_logps - old_logps.detach(), min=-20.0, max=20.0)
    ratios = torch.exp(log_prob_diff)

    unclipped = ratios * adv_expanded
    clipped = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * adv_expanded
    surrogate = torch.minimum(unclipped, clipped)

    kl = unbiased_kl_k3(policy_logps, ref_logps.detach())
    per_elem_obj = surrogate - beta * kl

    if token_mask is not None:
        denom = token_mask.sum().clamp_min(1.0)
        mean_obj = (per_elem_obj * token_mask).sum() / denom
        mean_surr = (surrogate * token_mask).sum() / denom
        mean_kl = (kl * token_mask).sum() / denom
        mean_ratio = (ratios * token_mask).sum() / denom
        clip_frac = (((ratios - 1.0).abs() > clip_eps).float() * token_mask).sum() / denom
    else:
        mean_obj = per_elem_obj.mean()
        mean_surr = surrogate.mean()
        mean_kl = kl.mean()
        mean_ratio = ratios.mean()
        clip_frac = ((ratios - 1.0).abs() > clip_eps).float().mean()

    return {
        "loss": -mean_obj,
        "surrogate_loss": -mean_surr.detach(),
        "kl_penalty": mean_kl.detach(),
        "advantages": advantages.detach(),
        "mean_ratio": mean_ratio.detach(),
        "clip_frac": clip_frac.detach(),
    }


# =========================================================================
# Part 2: Verifiable Synthetic Math Policy & GRPO Training Loop
# =========================================================================


class VerifiableMathPolicy(nn.Module):
    """Compact 2-step autoregressive reasoning policy for verifiable arithmetic.

    Prompt: (a in 0..5, b in 0..5, op in {0: (a+b)%10, 1: |a-b|}).
    Step 1: Emit reasoning strategy token z in {0: ADD_RULE, 1: SUB_RULE}.
    Step 2: Conditioned on (prompt, z), emit final answer digit y in {0..9}.
    Notice: No critic / value head exists anywhere in this architecture!
    """

    def __init__(self, d_hidden: int = 48) -> None:
        super().__init__()
        self.a_emb = nn.Embedding(6, 12)
        self.b_emb = nn.Embedding(6, 12)
        self.op_emb = nn.Embedding(2, 8)
        self.step1_emb = nn.Embedding(2, 8)

        self.encoder = nn.Sequential(
            nn.Linear(32, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
        )
        self.step1_head = nn.Linear(d_hidden, 2)
        self.step2_head = nn.Sequential(
            nn.Linear(d_hidden + 8, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 10),
        )

    def encode_prompt(self, a: torch.Tensor, b: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([self.a_emb(a), self.b_emb(b), self.op_emb(op)], dim=-1)
        return self.encoder(feat)

    def sample_group(
        self, a: torch.Tensor, b: torch.Tensor, op: torch.Tensor, group_size: int = 8
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample G two-token completions (step1, step2) per prompt and return token log-probs."""
        B = a.size(0)
        h = self.encode_prompt(a, b, op)  # [B, H]
        logits1 = self.step1_head(h)  # [B, 2]
        logp1_all = F.log_softmax(logits1, dim=-1)  # [B, 2]
        probs1 = logp1_all.exp()

        # Sample step 1 token for each of the G group completions
        step1 = torch.multinomial(probs1, num_samples=group_size, replacement=True)  # [B, G]
        lp1 = logp1_all.gather(-1, step1)  # [B, G]

        # Condition step 2 on (prompt encoding, sampled step 1 token)
        h_exp = h.unsqueeze(1).expand(B, group_size, -1)  # [B, G, H]
        s1_emb = self.step1_emb(step1)  # [B, G, 8]
        logits2 = self.step2_head(torch.cat([h_exp, s1_emb], dim=-1))  # [B, G, 10]
        logp2_all = F.log_softmax(logits2, dim=-1)  # [B, G, 10]
        probs2 = logp2_all.exp()

        step2 = torch.multinomial(probs2.reshape(B * group_size, 10), num_samples=1).view(B, group_size)
        lp2 = logp2_all.gather(-1, step2.unsqueeze(-1)).squeeze(-1)  # [B, G]

        token_logps = torch.stack([lp1, lp2], dim=-1)  # [B, G, 2]
        return step1, step2, token_logps

    def evaluate_logps(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        op: torch.Tensor,
        step1: torch.Tensor,
        step2: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact per-token log-probabilities [B, G, 2] for given completions."""
        B, G = step1.shape
        h = self.encode_prompt(a, b, op)
        logp1_all = F.log_softmax(self.step1_head(h), dim=-1)
        lp1 = logp1_all.gather(-1, step1)

        h_exp = h.unsqueeze(1).expand(B, G, -1)
        logits2 = self.step2_head(torch.cat([h_exp, self.step1_emb(step1)], dim=-1))
        logp2_all = F.log_softmax(logits2, dim=-1)
        lp2 = logp2_all.gather(-1, step2.unsqueeze(-1)).squeeze(-1)
        return torch.stack([lp1, lp2], dim=-1)

    @torch.no_grad()
    def greedy_accuracy(self, a: torch.Tensor, b: torch.Tensor, op: torch.Tensor) -> Tuple[float, float]:
        """Return (answer_accuracy, full_format_and_answer_accuracy) under greedy decoding."""
        h = self.encode_prompt(a, b, op)
        step1 = self.step1_head(h).argmax(dim=-1)
        logits2 = self.step2_head(torch.cat([h, self.step1_emb(step1)], dim=-1))
        step2 = logits2.argmax(dim=-1)
        targets = torch.where(op == 0, (a + b) % 10, (a - b).abs())
        ans_acc = float((step2 == targets).float().mean().item())
        full_acc = float(((step2 == targets) & (step1 == op)).float().mean().item())
        return ans_acc, full_acc


def build_verifiable_math_dataset() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct all 72 verifiable arithmetic prompts (a in 0..5, b in 0..5, op in {0, 1})."""
    a_list, b_list, op_list = [], [], []
    for a in range(6):
        for b in range(6):
            for op in (0, 1):
                a_list.append(a)
                b_list.append(b)
                op_list.append(op)
    return (
        torch.tensor(a_list, dtype=torch.long),
        torch.tensor(b_list, dtype=torch.long),
        torch.tensor(op_list, dtype=torch.long),
    )


def verifiable_math_reward(
    a: torch.Tensor,
    b: torch.Tensor,
    op: torch.Tensor,
    step1: torch.Tensor,
    step2: torch.Tensor,
) -> torch.Tensor:
    """Exact deterministic rule-based verifier (DeepSeek-R1 style accuracy + format reward).

    Reward breakdown:
      +0.8 for exact mathematical answer match
      +0.2 for valid reasoning strategy format (step1 == op)
    """
    targets = torch.where(op == 0, (a + b) % 10, (a - b).abs()).unsqueeze(1)  # [B, 1]
    ans_correct = (step2 == targets).float()
    fmt_correct = (step1 == op.unsqueeze(1)).float()
    return 0.8 * ans_correct + 0.2 * fmt_correct


def train_grpo_math_policy(
    steps: int = 80,
    group_size: int = 8,
    inner_epochs: int = 2,
    lr: float = 0.015,
    beta: float = 0.02,
    clip_eps: float = 0.2,
    seed: int = 42,
) -> Tuple[VerifiableMathPolicy, List[Dict[str, float]]]:
    """Train VerifiableMathPolicy end-to-end with critic-free GRPO."""
    torch.manual_seed(seed)
    a, b, op = build_verifiable_math_dataset()

    policy = VerifiableMathPolicy(d_hidden=48)
    ref_policy = copy.deepcopy(policy)
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    history: List[Dict[str, float]] = []

    for step in range(1, steps + 1):
        with torch.no_grad():
            step1, step2, old_logps = policy.sample_group(a, b, op, group_size=group_size)
            ref_logps = ref_policy.evaluate_logps(a, b, op, step1, step2)
            rewards = verifiable_math_reward(a, b, op, step1, step2)

        last_metrics: Dict[str, torch.Tensor] = {}
        for _ in range(inner_epochs):
            optimizer.zero_grad()
            new_logps = policy.evaluate_logps(a, b, op, step1, step2)
            out = grpo_loss(
                policy_logps=new_logps,
                old_logps=old_logps,
                ref_logps=ref_logps,
                rewards=rewards,
                clip_eps=clip_eps,
                beta=beta,
            )
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            last_metrics = out

        ans_acc, full_acc = policy.greedy_accuracy(a, b, op)
        history.append(
            {
                "step": float(step),
                "mean_reward": float(rewards.mean().item()),
                "greedy_ans_acc": ans_acc,
                "greedy_full_acc": full_acc,
                "kl_k3": float(last_metrics["kl_penalty"].item()),
                "loss": float(last_metrics["loss"].item()),
                "clip_frac": float(last_metrics["clip_frac"].item()),
            }
        )

    return policy, history


# =========================================================================
# Part 3: Test-Time Compute Scaling (Best-of-N vs Majority Voting vs Pass@N)
# =========================================================================


def simulate_test_time_scaling(
    n_values: Sequence[int] = (1, 4, 8, 16, 32),
    num_problems: int = 1000,
    verifier_sep: float = 1.6,
    seed: int = 42,
) -> Dict[str, object]:
    """Quantitative Test-Time Compute Scaling simulation across N in {1, 4, 8, 16, 32}.

    Models a heterogeneous benchmark of reasoning problems with per-problem base
    correctness probability p_correct drawn across easy/medium/hard tiers:
      - Correct answer has label 0 with probability p_correct.
      - Wrong answers are distributed across 5 plausible distractor answers (1..5)
        with realistic non-uniform concentration (some hard problems have a
        confidently wrong modal distractor, explaining why Majority Voting
        saturates below a strong verifier!).
      - A learned Outcome/Process Reward Model (ORM/PRM) scores correct traces
        with N(+verifier_sep, 1.0^2) and incorrect traces with N(0.0, 1.0^2).

    Returns:
        Dictionary with per-N accuracies for:
          - pass_at_1 (constant single-sample baseline)
          - majority_voting (Self-Consistency)
          - best_of_n_verifier (Verifier-Guided Best-of-N)
          - oracle_pass_at_n (Upper bound: >= 1 correct trace among N)
    """
    rng = np.random.default_rng(seed)
    max_n = max(n_values)

    # Heterogeneous problem difficulty tiers: 25% easy, 45% medium, 30% hard
    n_easy = int(0.25 * num_problems)
    n_med = int(0.45 * num_problems)
    n_hard = num_problems - n_easy - n_med

    p_correct = np.concatenate(
        [
            rng.uniform(0.55, 0.80, size=n_easy),
            rng.uniform(0.25, 0.50, size=n_med),
            rng.uniform(0.06, 0.22, size=n_hard),
        ]
    )

    # Distractor shape across 5 wrong answers (answer 0 is ground truth)
    distractor_weights = np.array([0.38, 0.24, 0.18, 0.12, 0.08], dtype=np.float64)

    # Pre-sample max_n reasoning traces & verifier scores for every problem (coupled variance reduction)
    answers = np.zeros((num_problems, max_n), dtype=np.int64)
    scores = np.zeros((num_problems, max_n), dtype=np.float64)

    for i in range(num_problems):
        probs = np.empty(6, dtype=np.float64)
        probs[0] = p_correct[i]
        probs[1:] = (1.0 - p_correct[i]) * distractor_weights
        sampled = rng.choice(6, size=max_n, p=probs)
        answers[i] = sampled
        is_correct = (sampled == 0).astype(np.float64)
        scores[i] = rng.normal(loc=verifier_sep * is_correct, scale=1.0, size=max_n)

    pass_at_1 = float((answers[:, 0] == 0).mean())
    results_per_n: Dict[int, Dict[str, float]] = {}

    for n in n_values:
        sub_ans = answers[:, :n]
        sub_scores = scores[:, :n]

        # 1. Majority Voting (Self-Consistency); ties broken by first occurrence
        maj_correct = 0
        for i in range(num_problems):
            counts = np.bincount(sub_ans[i], minlength=6)
            winner = int(np.argmax(counts))
            if winner == 0:
                maj_correct += 1
        maj_acc = maj_correct / num_problems

        # 2. Best-of-N (Verifier-Guided): select trace with highest verifier score
        best_idx = np.argmax(sub_scores, axis=1)
        bon_ans = sub_ans[np.arange(num_problems), best_idx]
        bon_acc = float((bon_ans == 0).mean())

        # 3. Oracle Pass@N (Upper bound)
        oracle_acc = float((sub_ans == 0).any(axis=1).mean())

        results_per_n[int(n)] = {
            "pass_at_1": pass_at_1,
            "majority_voting": maj_acc,
            "best_of_n_verifier": bon_acc,
            "oracle_pass_at_n": oracle_acc,
        }

    return {
        "num_problems": num_problems,
        "verifier_sep": verifier_sep,
        "pass_at_1": pass_at_1,
        "curves": results_per_n,
    }


# =========================================================================
# Demo Entrypoint
# =========================================================================


def demo() -> None:
    print("=" * 72)
    print("MODULE 11: GRPO ALIGNMENT & TEST-TIME COMPUTE SCALING")
    print("=" * 72)

    # --- 1. Critic-Free GRPO on Verifiable Math ---
    print("\n--- 1. GRPO Training (No Critic Network, Group Size G=8, k3 KL) ---")
    _, history = train_grpo_math_policy(
        steps=100, group_size=8, inner_epochs=2, lr=0.015, beta=0.02, seed=42
    )
    for row in [history[0], history[24], history[49], history[74], history[-1]]:
        print(
            f"Step {int(row['step']):3d} | mean_reward={row['mean_reward']:.3f} "
            f"| greedy_ans_acc={row['greedy_ans_acc']*100:5.1f}% "
            f"| full_acc={row['greedy_full_acc']*100:5.1f}% "
            f"| k3_KL={row['kl_k3']:.4f} | clip_frac={row['clip_frac']:.3f}"
        )

    # --- 2. Test-Time Compute Scaling ---
    print("\n--- 2. Test-Time Compute Scaling (1,000 Heterogeneous Math Problems) ---")
    scaling = simulate_test_time_scaling(
        n_values=(1, 4, 8, 16, 32), num_problems=1000, verifier_sep=1.6, seed=42
    )
    print(f"Baseline Pass@1: {scaling['pass_at_1']*100:.2f}%")
    print(f"{'N':>4} | {'Pass@1':>8} | {'Maj-Vote':>10} | {'Best-of-N':>10} | {'Oracle Pass@N':>14}")
    print("-" * 58)
    for n, metrics in scaling["curves"].items():
        print(
            f"{n:>4} | {metrics['pass_at_1']*100:7.2f}% | "
            f"{metrics['majority_voting']*100:9.2f}% | "
            f"{metrics['best_of_n_verifier']*100:9.2f}% | "
            f"{metrics['oracle_pass_at_n']*100:13.2f}%"
        )


if __name__ == "__main__":
    demo()
