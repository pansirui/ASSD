import torch


def covering_window_origins(n_shots: int, n_keep: int, n_windows: int = 3) -> list[int]:
    """Evenly spaced starts so n_windows crops of n_keep cover [0, n_shots)."""
    n_shots = int(n_shots)
    n_keep = min(max(int(n_keep), 1), n_shots)
    n_windows = max(int(n_windows), 1)
    if n_shots <= n_keep or n_windows == 1:
        return [0]
    last = n_shots - n_keep
    return [int(round(i * last / (n_windows - 1))) for i in range(n_windows)]


def crop_at_origin(
    observed: torch.Tensor,
    shot_starts: torch.Tensor,
    nt: int,
    n_keep: int,
    origin: int,
    *,
    max_length: int = 100_000,
    min_shots: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if observed.ndim != 2:
        raise ValueError("observed must be [receiver, continuous_time]")
    starts = shot_starts.long().reshape(-1)
    n_shots = int(starts.numel())
    if n_shots < min_shots:
        raise ValueError(f"need at least {min_shots} shots, got {n_shots}")
    nt = int(nt)
    n_keep = min(max(int(n_keep), min_shots), n_shots)
    order = torch.argsort(starts)
    origin = int(max(0, min(origin, n_shots - n_keep)))
    pick = order[origin : origin + n_keep]
    while int(pick.numel()) > min_shots:
        t0 = int(starts[pick].min())
        t1 = int(starts[pick].max()) + nt
        if t1 - t0 <= int(max_length):
            break
        pick = pick[:-1]
    t0 = int(starts[pick].min())
    t1 = int(starts[pick].max()) + nt
    if t1 > observed.shape[-1]:
        raise ValueError(
            f"crop end {t1} exceeds observed length {observed.shape[-1]}"
        )
    cropped = observed[:, t0:t1].contiguous()
    shifted = (starts[pick] - t0).long().contiguous()
    meta = {
        "t0": t0,
        "t1": t1,
        "n_keep": int(pick.numel()),
        "origin": origin,
        "shot_indices": pick.tolist(),
        "max_length": int(max_length),
    }
    return cropped, shifted, meta
