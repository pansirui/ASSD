from __future__ import annotations

import torch


def continuous_length(shot_starts: torch.Tensor, nt: int) -> int:
    return int(shot_starts.max()) + int(nt)


def overlap_counts(
    shot_starts: torch.Tensor,
    nt: int,
    length: int | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    length = continuous_length(shot_starts, nt) if length is None else int(length)
    counts = torch.zeros(length, dtype=dtype, device=shot_starts.device)
    for start in shot_starts.long().tolist():
        counts[start : start + nt] += 1
    return counts


def blend(crg: torch.Tensor, shot_starts: torch.Tensor, length: int | None = None) -> torch.Tensor:
    if crg.ndim < 2:
        raise ValueError("crg needs at least shot and time dimensions")
    n_shots, nt = crg.shape[-2:]
    if shot_starts.numel() != n_shots:
        raise ValueError(f"expected {n_shots} shot starts, got {shot_starts.numel()}")
    length = continuous_length(shot_starts, nt) if length is None else int(length)
    result = crg.new_zeros(*crg.shape[:-2], length)
    for shot, start in enumerate(shot_starts.long().tolist()):
        result[..., start : start + nt] += crg[..., shot, :]
    return result


def adjoint(blended: torch.Tensor, shot_starts: torch.Tensor, nt: int) -> torch.Tensor:
    return torch.stack(
        [blended[..., start : start + nt] for start in shot_starts.long().tolist()],
        dim=-2,
    )


def pseudoinverse(
    observed: torch.Tensor,
    shot_starts: torch.Tensor,
    nt: int,
    counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the pseudoinverse reconstruction."""
    if counts is None:
        counts = overlap_counts(shot_starts, nt, observed.shape[-1])
    safe_counts = counts.clamp_min(1).to(device=observed.device, dtype=observed.dtype)
    return adjoint(observed / safe_counts, shot_starts, nt)


def hard_data_consistency(
    candidate: torch.Tensor,
    observed: torch.Tensor,
    shot_starts: torch.Tensor,
    counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project the estimate onto the measurement-consistent set."""
    if counts is None:
        counts = overlap_counts(shot_starts, candidate.shape[-1], observed.shape[-1])
    residual = observed - blend(candidate, shot_starts, observed.shape[-1])
    return candidate + pseudoinverse(residual, shot_starts, candidate.shape[-1], counts)


def shot_overlap_order(shot_starts: torch.Tensor, nt: int) -> torch.Tensor:
    counts = overlap_counts(shot_starts, nt)
    local_time = torch.arange(nt, device=shot_starts.device)
    absolute_time = shot_starts.long().unsqueeze(1) + local_time.unsqueeze(0)
    return counts[absolute_time]


def operator_features(shot_starts, nt, *, dtype=torch.float32, device=None):
    starts = shot_starts.to(device=shot_starts.device if device is None else device).long()
    order = shot_overlap_order(starts, nt).to(dtype)
    return ((order - 1.0) / order.max().clamp_min(1)).unsqueeze(0)


def shift_shots(volume: torch.Tensor, shift: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift the shot axis and mask wrapped samples."""
    transformed = torch.roll(volume, shifts=int(shift), dims=-2)
    mask = torch.ones(volume.shape[-2:], dtype=torch.bool, device=volume.device)
    if shift > 0:
        mask[:shift] = False
    elif shift < 0:
        mask[shift:] = False
    return transformed, mask


def receiver_context(
    volume: torch.Tensor,
    receiver_indices: torch.Tensor,
    radius: int,
) -> torch.Tensor:
    """Gather replicated receiver neighborhoods as channels."""
    n_receivers = volume.shape[0]
    windows = []
    for receiver in receiver_indices.detach().cpu().tolist():
        indices = [
            min(max(receiver + offset, 0), n_receivers - 1)
            for offset in range(-radius, radius + 1)
        ]
        windows.append(volume[indices])
    return torch.stack(windows, dim=0)


def expanded_receiver_indices(
    receiver_indices: torch.Tensor,
    n_receivers: int,
    radius: int,
) -> torch.Tensor:
    values = set()
    for receiver in receiver_indices.detach().cpu().tolist():
        for offset in range(-radius, radius + 1):
            values.add(min(max(receiver + offset, 0), n_receivers - 1))
    return torch.tensor(sorted(values), dtype=torch.long)


def subset_receiver_context(
    subset_volume: torch.Tensor,
    subset_indices: torch.Tensor,
    target_indices: torch.Tensor,
    radius: int,
) -> torch.Tensor:
    """Build contexts when only an expanded receiver subset is available."""
    lookup = {value: pos for pos, value in enumerate(subset_indices.tolist())}
    maximum = int(subset_indices.max())
    windows = []
    for receiver in target_indices.tolist():
        desired = [min(max(receiver + offset, 0), maximum) for offset in range(-radius, radius + 1)]
        try:
            positions = [lookup[value] for value in desired]
        except KeyError as exc:
            raise ValueError("subset does not contain the requested receiver context") from exc
        windows.append(subset_volume[positions])
    return torch.stack(windows, dim=0)
