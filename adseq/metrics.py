"""Evaluation statistics for generated sequences of shape (N, H)."""

from __future__ import annotations

import numpy as np


def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Autocorrelation at lags 1..max_lag, pooled over samples and positions (stationary estimate)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not 0 < max_lag < x.shape[1]:
        raise ValueError("x must be (N, H) with 0 < max_lag < H")
    z = x - x.mean()
    var = (z * z).mean()
    return np.array([(z[:, k:] * z[:, :-k]).mean() / var for k in range(1, max_lag + 1)])


def acf_relative_error(estimate: np.ndarray, truth: np.ndarray, top_k: int | None = None) -> float:
    """l1 relative error ``sum |est - truth| / sum |truth|`` over the first ``top_k`` lags."""
    k = top_k or len(truth)
    return float(np.abs(estimate[:k] - truth[:k]).sum() / np.abs(truth[:k]).sum())


def covariance_relative_error(x: np.ndarray, reference: np.ndarray) -> float:
    """Relative Frobenius error of the sample covariance of ``x`` against a reference matrix."""
    c = np.cov(np.asarray(x, dtype=np.float64), rowvar=False)
    return float(np.linalg.norm(c - reference) / np.linalg.norm(reference))
