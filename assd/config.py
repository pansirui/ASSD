from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AcquisitionProfile:

    name: str
    n_shots: int
    n_receivers: int
    nt: int


_PROFILES = {
    "marmousi": AcquisitionProfile("marmousi", 256, 256, 768),
    "mobil": AcquisitionProfile("mobil", 64, 120, 1024),
    "seam": AcquisitionProfile("seam", 256, 120, 2048),
}


def get_profile(name: str) -> AcquisitionProfile:
    try:
        return _PROFILES[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(_PROFILES)}") from exc
