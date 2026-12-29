"""Evaluation-only metrics, intentionally separate from training."""
from __future__ import annotations

import torch


def snr_db(reference: torch.Tensor, estimate: torch.Tensor, eps: float = 1e-12) -> float:
    signal = reference.double().square().mean().clamp_min(eps)
    error = (reference.double() - estimate.double()).square().mean().clamp_min(eps)
    return float(10.0 * torch.log10(signal / error))


def csg_to_crg(csg: torch.Tensor) -> torch.Tensor:
    return csg.permute(1, 0, 2).contiguous()
