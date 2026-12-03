"""Sequential generation: one element at a time, each by a reverse diffusion conditioned on the
already generated (or given) history through the key/value cache."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator

import torch
from torch import Tensor

from adseq.diffusion import _Base, to_x0_eps
from adseq.model import CausalDenoiser, KVCache
from adseq.samplers import Denoiser, make_plan, sample_element


class _GraphStep:
    """The single-token denoising step captured once as a CUDA graph.

    Inputs are copied into fixed buffers before each replay; the cache is read in place, so its
    buffers must keep their addresses for the lifetime of the graph (generation preallocates them).
    """

    def __init__(self, fn: Callable[..., Tensor], cache: KVCache, slots: int, B: int, d: int) -> None:
        dev = cache.device
        self.x = torch.zeros(B, d, device=dev)
        self.u = torch.zeros(B, device=dev)
        self.pos = torch.ones(1, device=dev, dtype=torch.long)
        self.length = torch.ones(1, device=dev, dtype=torch.long)
        # views of the first ``slots`` cache entries: fixed addresses, fixed shapes
        k = [t[:, :, :slots] for t in cache.k]
        v = [t[:, :, :slots] for t in cache.v]
        args = (self.x, self.u, self.pos, self.length, k, v)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):  # warm-up (and compilation) outside the capture
                fn(*args)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = fn(*args)

    def __call__(self, x: Tensor, u: Tensor, pos: Tensor, length: Tensor) -> Tensor:
        self.x.copy_(x)
        self.u.copy_(u)
        self.pos.copy_(pos)
        self.length.copy_(length)
        self.graph.replay()
        return self.out.clone()


class _GraphPool:
    """One CUDA graph per power-of-two number of cache slots, so a step reads at most twice the
    filled part of the cache while every graph keeps fixed shapes."""

    def __init__(self, model: CausalDenoiser, cache: KVCache, B: int, d: int) -> None:
        self.fn = torch.compile(model.denoise_static)  # shapes become dynamic after the first recompile
        self.cache, self.B, self.d = cache, B, d
        self.graphs: dict[int, _GraphStep] = {}

    def get(self, length: int) -> _GraphStep:
        slots = min(self.cache.capacity, 1 << max(0, (length - 1).bit_length()))
        if slots not in self.graphs:
            self.graphs[slots] = _GraphStep(self.fn, self.cache, slots, self.B, self.d)
        return self.graphs[slots]


def _make_denoiser(cache: KVCache, position: int, parameterization: str, model: CausalDenoiser,
                   pool: _GraphPool | None) -> Denoiser:
    dev = cache.device
    L = cache.length
    pos = torch.full((1,), position, device=dev, dtype=torch.long)
    length = torch.full((1,), L, device=dev, dtype=torch.long)
    graph = pool.get(L) if pool is not None else None
    k = [t[:, :, :L] for t in cache.k]  # eager: read exactly the filled slots
    v = [t[:, :, :L] for t in cache.v]

    def denoise(x: Tensor, u: Tensor, alpha: Tensor, sigma: Tensor) -> tuple[Tensor, Tensor]:
        pred = graph(x, u, pos, length) if graph is not None else model.denoise_static(x, u, pos, length, k, v)
        return to_x0_eps(parameterization, pred.float(), x, alpha, sigma)

    return denoise


@torch.no_grad()
def generate_iter(
    model: CausalDenoiser,
    schedule: _Base,
    parameterization: str,
    *,
    horizon: int,
    batch_size: int | None = None,
    prefix: Tensor | None = None,
    steps: int = 50,
    eta: float = 0.0,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    autocast_dtype: torch.dtype | None = None,
    compile: bool = False,
    solver: str = "dpmpp2m",
) -> Iterator[Tensor]:
    """Yield ``horizon`` new elements, each of shape (B, d), conditioned on ``prefix`` (B, k, d) and
    on the elements generated before it. The history is past-only by construction.

    ``solver`` selects the per-element sampler (see :mod:`adseq.samplers`); ``eta > 0`` requires
    ``solver="ddim"``.

    ``compile=True`` (CUDA) fuses the single-token denoising step with ``torch.compile`` and replays it
    as CUDA graphs, one per power-of-two number of cache slots. The cache buffers and graphs stay on
    the model for later calls with the same shapes; ``model.clear_generation_cache()`` frees them.
    """
    if horizon < 0:
        raise ValueError("horizon must be non-negative")
    d = model.cfg.d_in
    if prefix is not None:
        if prefix.dim() == 2:
            prefix = prefix[..., None]
        if prefix.dim() != 3 or prefix.shape[-1] != d:
            raise ValueError(f"prefix must have shape (B, k, {d})")
        B = prefix.shape[0]
        if batch_size is not None and batch_size != B:
            raise ValueError(f"batch_size={batch_size} disagrees with the prefix batch {B}")
        device = prefix.device if device is None else torch.device(device)
        prefix = prefix.to(device=device, dtype=torch.float32)
    else:
        if batch_size is None:
            raise ValueError("batch_size is required without a prefix")
        B = batch_size
        device = torch.device(device or next(model.parameters()).device)
    dtype = autocast_dtype or torch.float32

    def amp() -> contextlib.AbstractContextManager:
        # entered per block and left before every yield, so the caller never runs under our autocast
        if autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=device.type, dtype=autocast_dtype)

    compiled = compile and device.type == "cuda"
    plan = make_plan(schedule, steps, eta, device, solver)
    window = model.cfg.window
    history = prefix if prefix is not None else torch.zeros(B, 0, d, device=device)
    k = history.shape[1]
    capacity = (window + 1) if window is not None else (1 + k + horizon)
    was_training = model.training
    model.eval()  # before any cache construction: no dropout anywhere in generation
    key = (B, d, capacity, dtype, str(device))
    reuse = compiled and key in model._generation_state and not model._generation_state[key][2]
    with amp():
        if reuse:
            cache, pool, _ = model._generation_state[key]
            model.reset_cache(cache)
        else:
            cache = model.new_cache(B, device, dtype, capacity=capacity)
            pool = _GraphPool(model, cache, B, d) if compiled else None
        if window is None and k > 0:
            model.extend(cache, history)
    if compiled:
        model._generation_state[key] = (cache, pool, True)  # busy: a concurrent call allocates its own
    try:
        for _ in range(horizon):
            n = history.shape[1]
            with amp():
                if window is not None:
                    start = max(0, n - window)
                    model.reset_cache(cache)
                    if n > start:
                        model.extend(cache, history[:, start:n], start_position=start + 1)
                denoise = _make_denoiser(cache, n + 1, parameterization, model, pool)
                x_init = torch.randn(B, d, device=device, generator=generator)
                x = sample_element(denoise, schedule, x_init, steps, eta, generator, plan, solver)
            yield x
            history = torch.cat((history, x[:, None]), dim=1)
            if window is None:
                with amp():
                    model.extend(cache, x[:, None])
    finally:
        model.train(was_training)
        if compiled:
            model._generation_state[key] = (cache, pool, False)


def generate(
    model: CausalDenoiser,
    schedule: _Base,
    parameterization: str,
    *,
    horizon: int,
    batch_size: int | None = None,
    prefix: Tensor | None = None,
    steps: int = 50,
    eta: float = 0.0,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    autocast_dtype: torch.dtype | None = None,
    compile: bool = False,
    solver: str = "dpmpp2m",
) -> Tensor:
    """Return the prefix followed by ``horizon`` generated elements, shape (B, k + horizon, d)."""
    was_training = model.training
    model.eval()
    try:
        new = list(
            generate_iter(model, schedule, parameterization, horizon=horizon, batch_size=batch_size,
                          prefix=prefix, steps=steps, eta=eta, generator=generator, device=device,
                          autocast_dtype=autocast_dtype, compile=compile, solver=solver)
        )
    finally:
        model.train(was_training)
    parts = [] if prefix is None else [prefix if prefix.dim() == 3 else prefix[..., None]]
    if new:
        parts.append(torch.stack(new, dim=1))
    if not parts:
        raise ValueError("nothing to return: empty prefix and horizon 0")
    dev = parts[-1].device
    return torch.cat([p.to(dev, torch.float32) for p in parts], dim=1)
