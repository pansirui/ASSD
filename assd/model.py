"""Unrolled deblending network."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .operators import hard_data_consistency


def _operator_group_count(width: int) -> int:
    for groups in (16, 8, 4, 2, 1):
        if width % groups == 0:
            return groups
    return 1


def _head_group_count(width: int) -> int:
    for groups in (8, 4, 2, 1):
        if width % groups == 0:
            return groups
    return 1


def _attention_heads(width: int) -> int:
    for heads in (8, 6, 4, 2, 1):
        if width % heads == 0:
            return heads
    return 1


def local_time_scale(particular: torch.Tensor, n_windows: int) -> torch.Tensor:
    """Return a ``[batch, 1, time]`` RMS constant within each time window."""
    if particular.ndim != 3:
        raise ValueError("particular must be [batch, shot, time]")
    batch, _, nt = particular.shape
    windows = max(1, min(int(n_windows), nt))
    width = (nt + windows - 1) // windows
    pad = width * windows - nt
    tiled = F.pad(particular.float(), (0, pad)) if pad else particular.float()
    tiled = tiled.reshape(batch, particular.shape[1], windows, width)
    rms = tiled.square().mean(dim=(1, 3)).sqrt().clamp_min(1e-5)
    scale = rms.unsqueeze(1).unsqueeze(-1).expand(batch, 1, windows, width)
    return scale.reshape(batch, 1, windows * width)[..., :nt].to(particular.dtype)


class WAGB(nn.Module):
    """Large-kernel spatial mixer with dense operator conditioning."""

    def __init__(self, width: int, operator_channels: int = 1) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_operator_group_count(width), width)
        self.depthwise = nn.Conv2d(
            width, width, kernel_size=(5, 9), padding=(2, 4), groups=width
        )
        self.operator_affine = nn.Conv2d(operator_channels, 2 * width, 1)
        self.expand = nn.Conv2d(width, 4 * width, 1)
        self.reduce = nn.Conv2d(2 * width, width, 1)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, features: torch.Tensor, operator: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return checkpoint(self._mix, features, operator, use_reentrant=False)
        return self._mix(features, operator)

    def _mix(self, features: torch.Tensor, operator: torch.Tensor) -> torch.Tensor:
        mixed = self.depthwise(self.norm(features))
        gamma, beta = self.operator_affine(operator).chunk(2, dim=1)
        mixed = mixed * (1.0 + 0.1 * torch.tanh(gamma)) + beta
        value, gate = self.expand(mixed).chunk(2, dim=1)
        mixed = self.reduce(F.gelu(value) * torch.sigmoid(gate))
        return features + self.scale * mixed


def _aligned_collision_mean(
    features: torch.Tensor, shot_starts: torch.Tensor
) -> torch.Tensor:
    """Average latent features whose samples collide on the blended timeline."""
    batch, channels, n_shots, nt = features.shape
    starts = shot_starts.to(device=features.device, dtype=torch.long)
    local_time = torch.arange(nt, device=features.device)
    absolute = starts[:, None] + local_time[None]
    record_length = int(starts.max()) + nt
    flat_index = absolute.reshape(1, 1, -1).expand(batch, channels, -1)
    timeline = features.new_zeros(batch, channels, record_length)
    timeline.scatter_add_(2, flat_index, features.reshape(batch, channels, -1))
    counts = features.new_zeros(record_length)
    counts.scatter_add_(0, absolute.reshape(-1), features.new_ones(n_shots * nt))
    timeline = timeline / counts.clamp_min(1).view(1, 1, -1)
    return timeline.gather(2, flat_index).reshape(batch, channels, n_shots, nt)


class CWFF(nn.Module):
    """Cross-Wavefield Feature Fusion at overlapping samples of the blended record."""

    def __init__(self, width: int, collision_width: int = 8) -> None:
        super().__init__()
        self.project = nn.Conv2d(width, collision_width, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(width + collision_width, width, 1),
            nn.GELU(),
            nn.Conv2d(width, 2 * width, 1),
        )
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self, features: torch.Tensor, shot_starts: torch.Tensor
    ) -> torch.Tensor:
        collision = _aligned_collision_mean(self.project(features), shot_starts)
        value, gate = self.fuse(torch.cat((features, collision), dim=1)).chunk(2, dim=1)
        return features + self.scale * value * torch.sigmoid(gate)


class EncoderBlock(nn.Module):
    def __init__(self, input_width: int, output_width: int) -> None:
        super().__init__()
        self.project = nn.Conv2d(input_width, output_width, 1)
        self.blocks = nn.ModuleList(
            [WAGB(output_width), WAGB(output_width)]
        )

    def forward(
        self, features: torch.Tensor, operator: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = F.avg_pool2d(features, kernel_size=(2, 4), stride=(2, 4))
        operator = F.avg_pool2d(operator, kernel_size=(2, 4), stride=(2, 4))
        features = self.project(features)
        for block in self.blocks:
            features = block(features, operator)
        return features, operator


class DecoderBlock(nn.Module):
    def __init__(self, input_width: int, skip_width: int) -> None:
        super().__init__()
        self.project = nn.Conv2d(input_width, skip_width, 1)
        self.merge = nn.Conv2d(2 * skip_width, skip_width, 1)
        self.blocks = nn.ModuleList(
            [WAGB(skip_width), WAGB(skip_width)]
        )

    def forward(
        self,
        features: torch.Tensor,
        skip: torch.Tensor,
        operator: torch.Tensor,
    ) -> torch.Tensor:
        features = F.interpolate(
            features, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        features = self.project(features)
        features = self.merge(torch.cat((features, skip), dim=1))
        for block in self.blocks:
            features = block(features, operator)
        return features


class CoarseScaleTransformer(nn.Module):
    """Global shot-time mixing at the coarsest U-Net resolution."""

    def __init__(self, width: int, depth: int) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=_attention_heads(width),
            dim_feedforward=4 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=max(1, int(depth)), enable_nested_tensor=False
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, channels, n_shots, nt = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        tokens = self.encoder(tokens)
        return tokens.transpose(1, 2).reshape(batch, channels, n_shots, nt)


class HMPN(nn.Module):
    """One collision-aware U-Net proximal update; its caller applies projection."""

    def __init__(
        self,
        *,
        width: int,
        depth: int,
        receiver_channels: int,
        operator_channels: int,
        time_windows: int,
    ) -> None:
        super().__init__()
        self.time_windows = max(1, int(time_windows))
        widths = (width, 2 * width, 4 * width)
        self.lift = nn.Conv2d(
            receiver_channels + 1 + operator_channels + width, widths[0], 1
        )
        self.stem = nn.ModuleList(
            [WAGB(widths[0], operator_channels) for _ in range(2)]
        )
        self.collision_fusion = CWFF(widths[0])
        self.down1 = EncoderBlock(widths[0], widths[1])
        self.down2 = EncoderBlock(widths[1], widths[2])
        self.bottleneck = CoarseScaleTransformer(widths[2], depth)
        self.up1 = DecoderBlock(widths[2], widths[1])
        self.up0 = DecoderBlock(widths[1], widths[0])
        self.head = nn.Sequential(
            nn.GroupNorm(_head_group_count(widths[0]), widths[0]),
            nn.GELU(),
            nn.Conv2d(widths[0], widths[0], 1),
            nn.GELU(),
            nn.Conv2d(widths[0], 1, 1),
        )
        self.hidden_out = nn.Conv2d(widths[0], width, 1)
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.hidden_out.weight)
        nn.init.zeros_(self.hidden_out.bias)

    def forward(
        self,
        current: torch.Tensor,
        neighboring_receivers: torch.Tensor,
        particular: torch.Tensor,
        operator: torch.Tensor,
        hidden: torch.Tensor,
        shot_starts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = local_time_scale(current, self.time_windows)
        context = neighboring_receivers / scale.unsqueeze(1)
        anchor = particular.unsqueeze(1) / scale.unsqueeze(1)
        features = self.lift(torch.cat((context, anchor, operator, hidden), dim=1))
        for block in self.stem:
            features = block(features, operator)
        features = self.collision_fusion(features, shot_starts)
        level1, op1 = self.down1(features, operator)
        level2, _ = self.down2(level1, op1)
        level2 = self.bottleneck(level2)
        decoded = self.up1(level2, level1, op1)
        decoded = self.up0(decoded, features, operator)
        residual = self.head(decoded).squeeze(1) * scale
        return current + residual, self.hidden_out(decoded)


class ASSDNetwork(nn.Module):
    """Independent learned proximal stages followed by exact data projection."""

    uses_internal_dc = True
    operator_channels = 1

    def __init__(
        self,
        *,
        receiver_radius: int = 2,
        width: int = 48,
        depth: int = 2,
        n_stages: int = 6,
        time_windows: int = 4,
    ) -> None:
        super().__init__()
        self.receiver_radius = int(receiver_radius)
        self.n_stages = max(1, int(n_stages))
        self.width = int(width)
        receiver_channels = 2 * self.receiver_radius + 1
        self.stages = nn.ModuleList(
            [
                HMPN(
                    width=self.width,
                    depth=max(1, int(depth)),
                    receiver_channels=receiver_channels,
                    operator_channels=self.operator_channels,
                    time_windows=time_windows,
                )
                for _ in range(self.n_stages)
            ]
        )

    def forward(
        self,
        particular: torch.Tensor,
        neighboring_receivers: torch.Tensor,
        operator: torch.Tensor,
        *,
        shot_starts: torch.Tensor | None = None,
        observed: torch.Tensor | None = None,
        counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if shot_starts is None:
            raise ValueError("ASSDNetwork requires shot_starts")
        if operator.ndim == 3:
            operator = operator.unsqueeze(0)
        if operator.shape[0] == 1 and particular.shape[0] > 1:
            operator = operator.expand(particular.shape[0], -1, -1, -1)
        current = particular
        neighbors = neighboring_receivers
        hidden = particular.new_zeros(
            particular.shape[0], self.width, particular.shape[1], particular.shape[2]
        )
        center = self.receiver_radius
        for stage in self.stages:
            if self.training:
                candidate, hidden = checkpoint(
                    stage,
                    current,
                    neighbors,
                    particular,
                    operator,
                    hidden,
                    shot_starts,
                    use_reentrant=False,
                )
            else:
                candidate, hidden = stage(
                    current,
                    neighbors,
                    particular,
                    operator,
                    hidden,
                    shot_starts,
                )
            current = (
                hard_data_consistency(candidate, observed, shot_starts, counts)
                if observed is not None
                else candidate
            )
            neighbors = neighbors.clone()
            neighbors[:, center] = current
        return current


def build_model(
    *,
    receiver_radius: int = 2,
    width: int = 48,
    depth: int = 2,
    time_windows: int = 4,
    n_stages: int = 6,
) -> ASSDNetwork:
    return ASSDNetwork(
        receiver_radius=receiver_radius,
        width=width,
        depth=depth,
        time_windows=time_windows,
        n_stages=n_stages,
    )
