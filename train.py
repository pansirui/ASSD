import argparse
from pathlib import Path

import torch

from assd.config import get_profile
from assd.engine import measurement_only_step
from assd.model import build_model
from assd.records import load_record
from assd.windows import covering_window_origins, crop_at_origin

EPOCHS = {"marmousi": 70, "seam": 70, "mobil": 110}
SHIFTS = (1, -1, 2, -2, 4, -4, 8, -8)


def training_windows(data, starts, profile):
    if profile.name == "seam":
        for origin in covering_window_origins(len(starts), 90, 3):
            window, times, _ = crop_at_origin(
                data, starts, profile.nt, 90, origin, max_length=120_000
            )
            yield window, times
    else:
        yield data, starts


def main():
    parser = argparse.ArgumentParser(description="Train ASSD on unlabeled blended records.")
    parser.add_argument("--profile", required=True, choices=EPOCHS)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    paths = sorted(args.input.glob("measurement_*.pt"))
    if not paths:
        parser.error("No measurement_*.pt files found in the input directory.")
    if args.output.exists():
        parser.error("Choose a new output path for the trained weights.")
    profile = get_profile(args.profile)
    epochs = EPOCHS[profile.name] if args.epochs is None else args.epochs
    if epochs < 1:
        parser.error("Epoch count must be positive.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = build_model().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

    for epoch in range(1, epochs + 1):
        rng = torch.Generator().manual_seed(args.seed + epoch)
        losses = []
        for i in torch.randperm(len(paths), generator=rng).tolist():
            data, times = load_record(paths[i], profile.nt)
            if data.size(0) != profile.n_receivers or times.numel() != profile.n_shots:
                raise ValueError(f"{paths[i]} does not match {profile.name}")
            for observed, starts in training_windows(data, times, profile):
                receiver = torch.randperm(profile.n_receivers, generator=rng)[:1]
                shift = SHIFTS[torch.randint(len(SHIFTS), (1,), generator=rng).item()]
                optimizer.zero_grad(set_to_none=True)
                loss = measurement_only_step(
                    model=model, observed_cpu=observed, shot_starts_cpu=starts,
                    profile=profile, target_receivers=receiver, shot_shift=shift,
                    device=device, time_windows=4,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
        print(f"Epoch {epoch}/{epochs}   Loss {sum(losses) / len(losses):.6g}", flush=True)
    torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
    main()
