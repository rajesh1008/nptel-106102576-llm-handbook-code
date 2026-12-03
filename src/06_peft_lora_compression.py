"""Module 06: Parameter-Efficient Fine-Tuning (LoRA) & Model Compression.

Implements from scratch in PyTorch:
  - LoRALinear (Hu et al., 2021): frozen base linear + trainable low-rank (alpha/r) B @ A,
    parameter savings audit, and lossless weight merging / unmerging
  - INT8 Absmax symmetric quantization (per-tensor & per-channel) with MSE & SQNR
  - INT4 group-wise symmetric quantization (range [-7, 7]) with MSE & compression ratio
  - Magnitude pruning: Unstructured sparsity & NVIDIA Ampere 2:4 semi-structured sparsity
  - Knowledge Distillation (Hinton et al., 2015) with temperature-scaled KL loss
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-Rank Adaptation (LoRA) wrapper around a frozen nn.Linear layer."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 4,
        alpha: float = 8.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be > 0")
        self.base = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.merged = False

        # Freeze base weights
        for p in self.base.parameters():
            p.requires_grad = False

        # LoRA low-rank matrices: A ~ Kaiming uniform, B = 0 (identity at init)
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        """Compute low-rank update matrix (alpha / r) * (B @ A)."""
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return self.base(x)
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge_weights(self) -> None:
        """Merge LoRA update losslessly into base.weight for zero-overhead inference."""
        if not self.merged:
            self.base.weight.add_(self.delta_weight())
            self.merged = True

    @torch.no_grad()
    def unmerge_weights(self) -> None:
        """Restore original frozen base.weight."""
        if self.merged:
            self.base.weight.sub_(self.delta_weight())
            self.merged = False


def parameter_summary(model: nn.Module) -> Dict[str, float]:
    """Compute total, trainable, frozen counts and trainable percentage."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total_params": float(total),
        "trainable_params": float(trainable),
        "frozen_params": float(frozen),
        "trainable_pct": 100.0 * trainable / max(total, 1),
    }


# ---------------------------------------------------------------------------
# Quantization (INT8 Absmax & INT4 Group-Wise Symmetric)
# ---------------------------------------------------------------------------


def quantize_int8_absmax(
    weight: torch.Tensor, per_channel: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 absmax quantization mapping max|w| -> 127."""
    if per_channel and weight.ndim >= 2:
        max_abs = weight.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    else:
        max_abs = weight.abs().max().clamp(min=1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(weight / scale), -127, 127).to(torch.int8)
    return q, scale


def dequantize_int8_absmax(q_weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q_weight.float() * scale


def quantize_int4_groupwise(
    weight: torch.Tensor, group_size: int = 32
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
    """Group-wise symmetric INT4 quantization into [-7, 7] stored in int8 container."""
    orig_shape = tuple(weight.shape)
    flat = weight.reshape(-1)
    n = flat.numel()
    pad = (group_size - (n % group_size)) % group_size
    if pad > 0:
        flat = F.pad(flat, (0, pad))

    grouped = flat.view(-1, group_size)
    max_abs = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales = max_abs / 7.0
    q = torch.clamp(torch.round(grouped / scales), -7, 7).to(torch.int8)
    return q, scales, orig_shape


def dequantize_int4_groupwise(
    q_weight: torch.Tensor, scales: torch.Tensor, orig_shape: Tuple[int, ...]
) -> torch.Tensor:
    deq = (q_weight.float() * scales).reshape(-1)
    numel = math.prod(orig_shape)
    return deq[:numel].reshape(orig_shape)


def reconstruction_metrics(orig: torch.Tensor, recon: torch.Tensor) -> Dict[str, float]:
    """Compute reconstruction MSE, max abs error, and SQNR in dB."""
    err = orig - recon
    mse = float(err.pow(2).mean().item())
    max_err = float(err.abs().max().item())
    sig_pow = float(orig.pow(2).mean().item())
    sqnr_db = 10.0 * math.log10(sig_pow / max(mse, 1e-12))
    return {"mse": mse, "max_abs_err": max_err, "sqnr_db": sqnr_db}


# ---------------------------------------------------------------------------
# Magnitude Pruning (Unstructured & 2:4 Structured)
# ---------------------------------------------------------------------------


def unstructured_magnitude_prune(
    weight: torch.Tensor, sparsity: float = 0.5
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero out the smallest |w| entries to hit target sparsity in [0, 1)."""
    if not (0.0 <= sparsity < 1.0):
        raise ValueError("sparsity must be in [0, 1)")
    n_prune = int(round(weight.numel() * sparsity))
    if n_prune == 0:
        mask = torch.ones_like(weight, dtype=torch.bool)
        return weight.clone(), mask
    flat_abs = weight.abs().reshape(-1)
    threshold = torch.kthvalue(flat_abs, n_prune).values
    mask = weight.abs() > threshold
    return weight * mask.to(weight.dtype), mask


def structured_2_4_prune(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Enforce exact 2:4 semi-structured sparsity (2 zeros per block of 4 along last dim)."""
    if weight.size(-1) % 4 != 0:
        raise ValueError("Last dimension must be divisible by 4 for 2:4 structured pruning")
    orig_shape = weight.shape
    blocks = weight.reshape(-1, 4)
    _, top2_idx = torch.topk(blocks.abs(), k=2, dim=-1)
    mask_blocks = torch.zeros_like(blocks, dtype=torch.bool)
    mask_blocks.scatter_(1, top2_idx, True)
    mask = mask_blocks.reshape(orig_shape)
    return weight * mask.to(weight.dtype), mask


# ---------------------------------------------------------------------------
# Knowledge Distillation (KL Loss with Temperature T)
# ---------------------------------------------------------------------------


class KnowledgeDistillationLoss(nn.Module):
    """Hinton et al. (2015) KD Loss: alpha * T^2 * KL(p_T || q_T) + (1-alpha) * CE(z_s, y)."""

    def __init__(self, temperature: float = 4.0, alpha: float = 0.7) -> None:
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        t = self.temperature
        soft_teacher = F.softmax(teacher_logits / t, dim=-1)
        log_soft_student = F.log_softmax(student_logits / t, dim=-1)
        kl_loss = F.kl_div(log_soft_student, soft_teacher, reduction="batchmean") * (t * t)
        ce_loss = F.cross_entropy(student_logits, targets)
        return self.alpha * kl_loss + (1.0 - self.alpha) * ce_loss


def run_distillation_demo(seed: int = 42) -> Dict[str, float]:
    """Distill a 2-layer teacher MLP into a compact student MLP on synthetic multi-class data."""
    torch.manual_seed(seed)
    n_samples, in_dim, n_classes = 300, 16, 4
    x = torch.randn(n_samples, in_dim)
    true_w = torch.randn(in_dim, n_classes)
    y = (x @ true_w + 0.3 * torch.randn(n_samples, n_classes)).argmax(dim=-1)

    teacher = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, n_classes))
    opt_t = torch.optim.Adam(teacher.parameters(), lr=0.02)
    for _ in range(80):
        opt_t.zero_grad()
        F.cross_entropy(teacher(x), y).backward()
        opt_t.step()
    teacher.eval()
    with torch.no_grad():
        t_logits = teacher(x)
        teacher_acc = float((t_logits.argmax(dim=-1) == y).float().mean().item())

    student = nn.Sequential(nn.Linear(in_dim, 12), nn.ReLU(), nn.Linear(12, n_classes))
    kd_criterion = KnowledgeDistillationLoss(temperature=3.0, alpha=0.7)
    opt_s = torch.optim.Adam(student.parameters(), lr=0.03)
    start_loss = float(kd_criterion(student(x), t_logits, y).item())
    for _ in range(100):
        opt_s.zero_grad()
        loss = kd_criterion(student(x), t_logits, y)
        loss.backward()
        opt_s.step()
    end_loss = float(kd_criterion(student(x), t_logits, y).item())
    with torch.no_grad():
        student_acc = float((student(x).argmax(dim=-1) == y).float().mean().item())

    return {
        "teacher_params": float(sum(p.numel() for p in teacher.parameters())),
        "student_params": float(sum(p.numel() for p in student.parameters())),
        "teacher_acc": teacher_acc,
        "student_acc": student_acc,
        "kd_start_loss": start_loss,
        "kd_end_loss": end_loss,
    }


def demo() -> Dict[str, object]:
    """Verify LoRA merge equivalence, INT8/INT4 quantization, 2:4 pruning, and KD."""
    print("=" * 72)
    print("Module 06: PEFT (LoRA), Quantization, Pruning & Knowledge Distillation")
    print("=" * 72)
    torch.manual_seed(42)

    # 1. LoRA parameter savings + exact weight merging
    base = nn.Linear(256, 256)
    lora_layer = LoRALinear(base, rank=8, alpha=16.0)
    # Simulate trained B weights (non-zero)
    with torch.no_grad():
        lora_layer.lora_B.normal_(0.0, 0.05)

    stats = parameter_summary(lora_layer)
    x = torch.randn(4, 256)
    out_unmerged = lora_layer(x)
    lora_layer.merge_weights()
    out_merged = lora_layer(x)
    merge_max_diff = float((out_unmerged - out_merged).abs().max().item())
    lora_layer.unmerge_weights()
    out_restored = lora_layer(x)
    unmerge_max_diff = float((out_unmerged - out_restored).abs().max().item())

    print(
        f"LoRA (256x256, r=8): trainable={int(stats['trainable_params']):,} / "
        f"{int(stats['total_params']):,} ({stats['trainable_pct']:.2f}%)"
    )
    print(
        f"  Lossless merge max |diff| = {merge_max_diff:.2e}, "
        f"unmerge max |diff| = {unmerge_max_diff:.2e}"
    )

    # 2. INT8 Absmax & INT4 Group-wise quantization
    w = torch.randn(128, 128) * 0.5
    q8, s8 = quantize_int8_absmax(w, per_channel=True)
    m8 = reconstruction_metrics(w, dequantize_int8_absmax(q8, s8))

    q4, s4, shp = quantize_int4_groupwise(w, group_size=32)
    m4 = reconstruction_metrics(w, dequantize_int4_groupwise(q4, s4, shp))
    print(
        f"INT8 per-channel absmax: MSE={m8['mse']:.2e}, SQNR={m8['sqnr_db']:.2f} dB"
    )
    print(
        f"INT4 group-wise (g=32):  MSE={m4['mse']:.2e}, SQNR={m4['sqnr_db']:.2f} dB, "
        f"range=[{int(q4.min())}, {int(q4.max())}]"
    )

    # 3. Magnitude pruning (Unstructured 60% & 2:4 Structured 50%)
    w_unstr, m_unstr = unstructured_magnitude_prune(w, sparsity=0.6)
    unstr_sparsity = 1.0 - float(m_unstr.float().mean().item())
    w_24, m_24 = structured_2_4_prune(w)
    s24_sparsity = 1.0 - float(m_24.float().mean().item())
    per_block_nnz = m_24.reshape(-1, 4).sum(dim=-1)
    valid_24 = bool((per_block_nnz == 2).all().item())
    print(f"Unstructured pruning (target 60%): achieved sparsity = {unstr_sparsity * 100:.1f}%")
    print(
        f"Structured 2:4 pruning:            achieved sparsity = {s24_sparsity * 100:.1f}%, "
        f"every 4-block has 2 nonzeros = {valid_24}"
    )

    # 4. Knowledge Distillation
    kd_res = run_distillation_demo(seed=42)
    print(
        f"Knowledge Distillation (T=3.0): teacher ({int(kd_res['teacher_params'])} params, "
        f"acc={kd_res['teacher_acc'] * 100:.1f}%) -> student ({int(kd_res['student_params'])} params, "
        f"acc={kd_res['student_acc'] * 100:.1f}%), KD loss {kd_res['kd_start_loss']:.3f} -> {kd_res['kd_end_loss']:.3f}"
    )

    return {
        "lora_trainable_pct": stats["trainable_pct"],
        "lora_merge_diff": merge_max_diff,
        "int8_metrics": m8,
        "int4_metrics": m4,
        "unstructured_sparsity": unstr_sparsity,
        "structured_2_4_valid": valid_24,
        "kd": kd_res,
    }


if __name__ == "__main__":
    demo()
