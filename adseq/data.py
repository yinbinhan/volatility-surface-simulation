"""Data loading and normalization."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def load_sequences(path: str | Path, num_samples: int | None = None) -> Tensor:
    """Load a ``.npy`` array as float32 of shape (N, H, d); (N, H) becomes (N, H, 1)."""
    arr = np.load(path)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3:
        raise ValueError(f"expected an array of shape (N, H) or (N, H, d), got {arr.shape}")
    if num_samples is not None:
        if num_samples < 1 or num_samples > arr.shape[0]:
            raise ValueError(f"num_samples={num_samples} must lie in [1, {arr.shape[0]}]")
        arr = arr[:num_samples]
    return torch.from_numpy(np.ascontiguousarray(arr)).float()


def tensor_sha256(x: Tensor) -> str:
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Normalizer:
    """Affine normalization fitted on training data and stored with the model.

    ``global``: one mean/std per feature over all samples and positions (length-independent).
    ``per_position``: mean/std per (position, feature); ties the model to the training length.
    ``none``: identity.
    """

    MODES = ("global", "per_position", "none")

    def __init__(self, mode: str = "global") -> None:
        if mode not in self.MODES:
            raise ValueError(f"unknown normalization {mode!r}")
        self.mode = mode
        self.mean: Tensor | None = None
        self.std: Tensor | None = None

    def fit(self, x: Tensor) -> Normalizer:
        if self.mode == "global":
            self.mean = x.mean(dim=(0, 1))
            self.std = x.std(dim=(0, 1))
        elif self.mode == "per_position":
            self.mean = x.mean(dim=0)
            self.std = x.std(dim=0)
        else:
            self.mean = torch.zeros(x.shape[-1])
            self.std = torch.ones(x.shape[-1])
        if not (torch.isfinite(self.mean).all() and torch.isfinite(self.std).all()):
            raise ValueError("normalization statistics are not finite (too few samples or non-finite data)")
        self.std = torch.where(self.std > 0, self.std, torch.ones_like(self.std))
        return self

    def _stats(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if self.mean is None or self.std is None:
            raise RuntimeError("normalizer is not fitted")
        mean, std = self.mean.to(x.device), self.std.to(x.device)
        if self.mode == "per_position":
            H = x.shape[-2]
            if mean.shape[0] < H:
                raise ValueError("per_position normalization cannot extend beyond the training length")
            mean, std = mean[:H], std[:H]
        return mean, std

    def transform(self, x: Tensor) -> Tensor:
        mean, std = self._stats(x)
        return (x - mean) / std

    def inverse(self, x: Tensor) -> Tensor:
        mean, std = self._stats(x)
        return x * std + mean

    def state_dict(self) -> dict:
        return {"mode": self.mode, "mean": self.mean, "std": self.std}

    @classmethod
    def from_state_dict(cls, state: dict) -> Normalizer:
        n = cls(state["mode"])
        n.mean, n.std = state["mean"], state["std"]
        return n
