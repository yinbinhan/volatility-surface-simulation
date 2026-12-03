"""Reverse-time samplers for one sequence element.

A sampler integrates from ``u = 1`` to ``u = 0`` on a uniform grid of ``steps`` intervals, calling
``denoise(x, u, alpha, sigma) -> (x0_hat, eps_hat)`` once per interval (``steps`` network evaluations).
The last interval ends at ``u = 0`` and returns ``x0_hat``. Training is in continuous time, so every grid
is a choice of ``steps``.

Solvers:
- ``"ddim"``: DDIM with noise level ``eta`` (``eta = 0`` deterministic, first order; ``eta = 1`` draws each
  step from the Gaussian posterior given ``x0_hat``).
- ``"dpmpp2m"``: DPM-Solver++(2M), a deterministic second-order multistep solver of the same ODE as
  DDIM with ``eta = 0`` (Lu et al., 2022), at the same cost of one network call per step.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from adseq.diffusion import _Base

Denoiser = Callable[[Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]


def time_grid(steps: int, device: torch.device | str = "cpu") -> Tensor:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    return torch.linspace(1.0, 0.0, steps + 1, device=device)


@dataclass
class SamplerPlan:
    """Per-interval coefficients; identical for every element, so computed once per generation."""

    steps: int
    eta: float
    schedule: _Base
    solver: str
    u: Tensor  # (steps,) start of each interval
    alpha: Tensor  # (steps,) at u
    sigma: Tensor
    alpha_next: Tensor  # (steps,) at the end of each interval
    eps_coef: Tensor  # sqrt(sigma_next^2 - noise_std^2)
    noise_std: Tensor
    x_coef: Tensor  # DPM-Solver++: sigma_next / sigma
    d_coef: Tensor  # DPM-Solver++: -alpha_next * expm1(-h), h = lambda_next - lambda, lambda = log(alpha/sigma)
    w_prev: Tensor  # DPM-Solver++: weight 1/(2r) of the previous x0_hat, r = h_prev / h (0 at the first step)


SOLVERS = ("ddim", "dpmpp2m")


def make_plan(schedule: _Base, steps: int, eta: float = 0.0, device: torch.device | str = "cpu",
              solver: str = "ddim") -> SamplerPlan:
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must lie in [0, 1]")
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver!r}; choose from {SOLVERS}")
    if solver == "dpmpp2m" and eta != 0.0:
        raise ValueError("dpmpp2m is deterministic; use eta = 0")
    us = time_grid(steps, device)
    a, s = schedule.alpha_sigma(us)
    a_t, s_t, a_n, s_n = a[:-1], s[:-1], a[1:], s[1:]
    noise_std = eta * (s_n / s_t) * (1.0 - (a_t / a_n) ** 2).clamp_min(0.0).sqrt()
    eps_coef = (s_n**2 - noise_std**2).clamp_min(0.0).sqrt()
    lam = (a / s).log()
    h = lam[1:] - lam[:-1]
    w_prev = torch.zeros_like(h)
    w_prev[1:] = 0.5 * h[1:] / h[:-1]  # 1 / (2 r) with r = h_prev / h
    return SamplerPlan(steps, eta, schedule, solver, us[:-1], a_t, s_t, a_n, eps_coef, noise_std,
                       s_n / s_t, -a_n * torch.expm1(-h), w_prev)


@torch.no_grad()
def sample_element(
    denoise: Denoiser,
    schedule: _Base,
    x_init: Tensor,
    steps: int,
    eta: float = 0.0,
    generator: torch.Generator | None = None,
    plan: SamplerPlan | None = None,
    solver: str = "ddim",
) -> Tensor:
    """Run the reverse process from ``x_init`` (standard normal) and return the clean sample."""
    if plan is None:
        plan = make_plan(schedule, steps, eta, x_init.device, solver)
    elif plan.steps != steps or plan.eta != eta or plan.schedule is not schedule or plan.solver != solver:
        raise ValueError("plan does not match steps/eta/schedule/solver")
    x = x_init
    B = x.shape[0]
    prev_x0: Tensor | None = None
    for i in range(plan.steps):
        x0, eps = denoise(x, plan.u[i].expand(B), plan.alpha[i], plan.sigma[i])
        if i == plan.steps - 1:
            return x0
        if plan.solver == "dpmpp2m":
            d = x0 if prev_x0 is None else (1 + plan.w_prev[i]) * x0 - plan.w_prev[i] * prev_x0
            x = plan.x_coef[i] * x + plan.d_coef[i] * d
            prev_x0 = x0
            continue
        x = plan.alpha_next[i] * x0 + plan.eps_coef[i] * eps
        if plan.eta > 0:
            x = x + plan.noise_std[i] * torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    return x
