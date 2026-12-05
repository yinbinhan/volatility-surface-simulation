"""Continuous-time variance-preserving diffusion: schedules, parameterizations, loss.

Diffusion time ``u`` runs over [0, 1]; ``u = 0`` is (almost) clean data and ``u = 1`` is (almost) pure
noise. A schedule is specified by its log signal-to-noise ratio ``logsnr(u)``, from which
``alpha = sqrt(sigmoid(logsnr))`` and ``sigma = sqrt(sigmoid(-logsnr))``, so ``x_u = alpha x_0 + sigma eps``.
"""

from __future__ import annotations

import math
from typing import Protocol

import torch
from torch import Tensor

from adseq.config import DiffusionConfig

PARAMETERIZATIONS = ("v", "eps", "x0")


class Schedule(Protocol):
    def logsnr(self, u: Tensor) -> Tensor: ...

    def alpha_sigma(self, u: Tensor) -> tuple[Tensor, Tensor]: ...


class _Base:
    def logsnr(self, u: Tensor) -> Tensor:
        raise NotImplementedError

    def alpha_sigma(self, u: Tensor) -> tuple[Tensor, Tensor]:
        lam = self.logsnr(u.to(torch.float32))
        return torch.sigmoid(lam).sqrt(), torch.sigmoid(-lam).sqrt()


class CosineSchedule(_Base):
    """Cosine schedule in log-SNR form, ``logsnr(u) = -2 log tan(a + u (b - a))``, clipped to
    ``[logsnr_min, logsnr_max]`` through the endpoints ``a, b``."""

    def __init__(self, logsnr_min: float = -15.0, logsnr_max: float = 15.0) -> None:
        if not logsnr_min < logsnr_max:
            raise ValueError("logsnr_min must be smaller than logsnr_max")
        self.t_min = math.atan(math.exp(-0.5 * logsnr_max))
        self.t_max = math.atan(math.exp(-0.5 * logsnr_min))

    def logsnr(self, u: Tensor) -> Tensor:
        return -2.0 * torch.log(torch.tan(self.t_min + u * (self.t_max - self.t_min)))


class OUSchedule(_Base):
    """Ornstein-Uhlenbeck forward process ``dX = -X/2 dt + dW`` of the manuscript:
    ``alpha = exp(-t/2)``, ``sigma^2 = 1 - exp(-t)``, with ``t = t0 + u (T - t0)``."""

    def __init__(self, t0: float = 1e-3, T: float = 10.0) -> None:
        if not 0.0 < t0 < T:
            raise ValueError("need 0 < t0 < T")
        self.t0, self.T = t0, T

    def logsnr(self, u: Tensor) -> Tensor:
        t = self.t0 + u * (self.T - self.t0)
        return -torch.log(torch.expm1(t))


def make_schedule(cfg: DiffusionConfig) -> _Base:
    if cfg.schedule == "cosine":
        return CosineSchedule(cfg.logsnr_min, cfg.logsnr_max)
    if cfg.schedule == "ou":
        return OUSchedule(cfg.ou_t0, cfg.ou_T)
    raise ValueError(f"unknown schedule {cfg.schedule!r}")


def target(kind: str, x0: Tensor, eps: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
    """Regression target of the network for parameterization ``kind``."""
    if kind == "v":
        return alpha * eps - sigma * x0
    if kind == "eps":
        return eps
    if kind == "x0":
        return x0
    raise ValueError(f"unknown parameterization {kind!r}")


def to_x0_eps(kind: str, pred: Tensor, xt: Tensor, alpha: Tensor, sigma: Tensor) -> tuple[Tensor, Tensor]:
    """Convert a network output to the implied (x0, eps) pair."""
    if kind == "v":
        return alpha * xt - sigma * pred, sigma * xt + alpha * pred
    if kind == "eps":
        return (xt - sigma * pred) / alpha, pred
    if kind == "x0":
        return pred, (xt - alpha * pred) / sigma
    raise ValueError(f"unknown parameterization {kind!r}")


def eps_equivalent_weight(kind: str, alpha: Tensor, sigma: Tensor) -> Tensor:
    """Weight w with ``w * |pred - target|^2 = |eps_hat - eps|^2``."""
    if kind == "v":
        return alpha**2
    if kind == "eps":
        return torch.ones_like(alpha)
    if kind == "x0":
        return (alpha / sigma) ** 2
    raise ValueError(f"unknown parameterization {kind!r}")


def diffusion_loss(
    model: torch.nn.Module,
    schedule: _Base,
    x0: Tensor,
    parameterization: str = "v",
    loss_weight: str = "none",
    noise_samples: int = 1,
) -> Tensor:
    """Denoising loss averaged over all positions, ``noise_samples`` noise draws per position.

    ``x0`` has shape (B, H, d). Every position h is a regression target conditioned on the clean
    history ``x0[:, :h]``; one forward pass of ``model.forward_train`` covers all of them.
    """
    B, H, d = x0.shape
    K = noise_samples
    u = torch.rand(B, K, H, device=x0.device)
    alpha, sigma = schedule.alpha_sigma(u)
    alpha, sigma = alpha[..., None], sigma[..., None]
    eps = torch.randn(B, K, H, d, device=x0.device)
    xt = alpha * x0[:, None] + sigma * eps
    pred = model(x0, xt, u).float()
    err = (pred - target(parameterization, x0[:, None], eps, alpha, sigma)).pow(2).mean(-1)
    if loss_weight == "eps":
        err = err * eps_equivalent_weight(parameterization, alpha, sigma)[..., 0]
    elif loss_weight != "none":
        raise ValueError(f"unknown loss_weight {loss_weight!r}")
    return err.mean()
