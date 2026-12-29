import argparse
from pathlib import Path

import torch

from assd.config import get_profile
from assd.engine import infer_one_pass
from assd.metrics import csg_to_crg, snr_db
from assd.model import build_model
from assd.records import load_record


def main():
    parser = argparse.ArgumentParser(description="Deblend a continuous seismic record.")
    parser.add_argument("--profile", required=True, choices=["marmousi", "seam", "mobil"])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--reference", type=Path, help="Optional clean shot gathers for SNR")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    profile = get_profile(args.profile)
    weights = args.weights or Path(__file__).parent / "weights" / f"{profile.name}.pt"
    model = build_model()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(args.device)
    data, starts = load_record(args.input, profile.nt)
    prediction = infer_one_pass(model, data, starts, profile.nt,
                                device=torch.device(args.device), receiver_batch_size=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"prediction_crg": prediction, "shot_starts": starts}, args.output)
    print(f"Saved {args.output}")
    if args.reference:
        clean = torch.load(args.reference, map_location="cpu", weights_only=True)["clean"]
        reference = csg_to_crg(clean)
        if reference.shape != prediction.shape:
            raise ValueError("Reference and prediction dimensions do not match")
        print(f"SNR: {snr_db(reference, prediction):.2f} dB")


if __name__ == "__main__":
    main()
