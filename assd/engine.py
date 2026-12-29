import torch

from .config import AcquisitionProfile
from .operators import (
    blend,
    expanded_receiver_indices,
    hard_data_consistency,
    operator_features,
    overlap_counts,
    pseudoinverse,
    receiver_context,
    shift_shots,
    shot_overlap_order,
    subset_receiver_context,
)


def _positions(subset_indices: torch.Tensor, target_indices: torch.Tensor) -> torch.Tensor:
    lookup = {value: position for position, value in enumerate(subset_indices.tolist())}
    return torch.tensor([lookup[value] for value in target_indices.tolist()], dtype=torch.long)


def collision_weighted_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    overlap_order: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    collided = overlap_order >= 2
    if valid_mask is not None:
        collided = collided & valid_mask.to(collided.device)
    weights = torch.zeros_like(overlap_order, dtype=torch.float32)
    if not bool(collided.any()):
        return (prediction.float() - target.float()).abs().mean()
    for order in torch.unique(overlap_order[collided].long()).tolist():
        support = ((overlap_order == order) & collided).sum().clamp_min(1)
        weights[(overlap_order == order) & collided] = 1.0 / support
    weights /= weights[collided].mean().clamp_min(1e-8)
    denominator = weights.sum().clamp_min(1.0) * prediction.shape[0]
    return ((prediction.float() - target.float()).abs() * weights).sum() / denominator


def time_balanced_collision_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    overlap_order: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    n_windows: int = 4,
) -> torch.Tensor:
    """Average collision L1 over time tiles so late windows are not ignored.

    ``n_windows=1`` is exactly ``collision_weighted_l1`` on the full record.
    """
    if n_windows <= 1:
        return collision_weighted_l1(prediction, target, overlap_order, valid_mask)
    nt = int(prediction.shape[-1])
    width = max(nt // int(n_windows), 1)
    losses = []
    for start in range(0, nt, width):
        sl = slice(start, min(start + width, nt))
        mask = None if valid_mask is None else valid_mask[..., sl]
        losses.append(
            collision_weighted_l1(
                prediction[..., sl],
                target[..., sl],
                overlap_order[..., sl],
                mask,
            )
        )
    return torch.stack(losses).mean()


def run_model(
    model: torch.nn.Module,
    particular: torch.Tensor,
    context: torch.Tensor,
    descriptor: torch.Tensor,
    *,
    shot_starts: torch.Tensor,
    observed: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    candidate = model(particular, context, descriptor, shot_starts=shot_starts,
                      observed=observed, counts=counts)
    return hard_data_consistency(candidate, observed, shot_starts, counts)


def _predict_from_cpu_volume(
    model: torch.nn.Module,
    particular_cpu: torch.Tensor,
    observed_cpu: torch.Tensor,
    shot_starts_cpu: torch.Tensor,
    receiver_indices: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    radius = model.receiver_radius
    nt = particular_cpu.shape[-1]
    starts = shot_starts_cpu.to(device)
    observed = observed_cpu[receiver_indices].to(device)
    particular = particular_cpu[receiver_indices].to(device)
    context = receiver_context(particular_cpu, receiver_indices, radius).to(device)
    descriptor = operator_features(starts, nt, dtype=particular.dtype, device=device)
    counts = overlap_counts(starts, nt, observed.shape[-1])
    return run_model(
        model,
        particular,
        context,
        descriptor,
        shot_starts=starts,
        observed=observed,
        counts=counts,
    )


def _predict_from_subset(
    model: torch.nn.Module,
    particular_subset: torch.Tensor,
    observed_subset: torch.Tensor,
    subset_indices: torch.Tensor,
    target_indices: torch.Tensor,
    shot_starts: torch.Tensor,
) -> torch.Tensor:
    target_positions = _positions(subset_indices, target_indices).to(particular_subset.device)
    particular = particular_subset[target_positions]
    context = subset_receiver_context(
        particular_subset,
        subset_indices,
        target_indices,
        model.receiver_radius,
    )
    descriptor = operator_features(
        shot_starts,
        particular.shape[-1],
        dtype=particular.dtype,
        device=particular.device,
    )
    counts = overlap_counts(shot_starts, particular.shape[-1], observed_subset.shape[-1])
    return run_model(
        model,
        particular,
        context,
        descriptor,
        shot_starts=shot_starts,
        observed=observed_subset[target_positions],
        counts=counts,
    )


def measurement_only_step(
    *,
    model: torch.nn.Module,
    observed_cpu: torch.Tensor,
    shot_starts_cpu: torch.Tensor,
    profile: AcquisitionProfile,
    target_receivers: torch.Tensor,
    shot_shift: int,
    device: torch.device,
    time_windows: int = 4,
) -> torch.Tensor:
    """Build one loss using measurements, operators and model predictions only."""
    nt = profile.nt
    counts_cpu = overlap_counts(shot_starts_cpu, nt, observed_cpu.shape[-1])
    particular_cpu = pseudoinverse(observed_cpu, shot_starts_cpu, nt, counts_cpu)
    expanded = expanded_receiver_indices(
        target_receivers,
        observed_cpu.shape[0],
        model.receiver_radius,
    )
    prediction_expanded = _predict_from_cpu_volume(
        model,
        particular_cpu,
        observed_cpu,
        shot_starts_cpu,
        expanded,
        device,
    )
    target_positions = _positions(expanded, target_receivers).to(device)

    transformed, valid_shift = shift_shots(prediction_expanded, shot_shift)
    starts = shot_starts_cpu.to(device)
    virtual_observed = blend(transformed, starts)
    virtual_particular = pseudoinverse(virtual_observed, starts, nt)
    transformed_reconstruction = _predict_from_subset(
        model,
        virtual_particular,
        virtual_observed,
        expanded,
        target_receivers,
        starts,
    )
    order = shot_overlap_order(starts, nt)
    return time_balanced_collision_l1(
        transformed_reconstruction,
        transformed[target_positions],
        order,
        valid_shift,
        n_windows=time_windows,
    )


@torch.no_grad()
def infer_one_pass(
    model: torch.nn.Module,
    observed_cpu: torch.Tensor,
    shot_starts_cpu: torch.Tensor,
    nt: int,
    *,
    device: torch.device,
    receiver_batch_size: int,
) -> torch.Tensor:
    """Infer an unseen observation without optimization or parameter updates."""
    model.eval()
    counts_cpu = overlap_counts(shot_starts_cpu, nt, observed_cpu.shape[-1])
    particular_cpu = pseudoinverse(observed_cpu, shot_starts_cpu, nt, counts_cpu)
    starts = shot_starts_cpu.to(device)
    counts = counts_cpu.to(device)
    descriptor = operator_features(starts, nt, device=device)
    chunks = []
    for first in range(0, observed_cpu.shape[0], receiver_batch_size):
        indices = torch.arange(
            first,
            min(first + receiver_batch_size, observed_cpu.shape[0]),
        )
        particular = particular_cpu[indices].to(device)
        context = receiver_context(
            particular_cpu, indices, model.receiver_radius
        ).to(device)
        observed = observed_cpu[indices].to(device)
        prediction = run_model(
            model,
            particular,
            context,
            descriptor.to(particular.dtype),
            shot_starts=starts,
            observed=observed,
            counts=counts,
        )
        chunks.append(prediction.cpu())
    return torch.cat(chunks, dim=0)
