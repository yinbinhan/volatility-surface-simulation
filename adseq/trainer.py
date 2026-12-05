"""Training loop, EMA, checkpointing and run metadata.

All schedules count optimizer steps. ``TrainConfig.batch_size`` is the per-process micro-batch; the
effective batch per optimizer step is ``batch_size * num_processes * grad_accum``. Data are held in
device memory and batched by an epoch-seeded permutation; with the per-rank RNG states saved next to
each checkpoint, resuming with the same number of processes continues the same data and noise streams.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from accelerate import Accelerator
from torch import Tensor, nn

from adseq.config import RunConfig
from adseq.data import Normalizer, file_sha256, tensor_sha256
from adseq.diffusion import _Base, diffusion_loss, make_schedule
from adseq.model import CausalDenoiser

CHECKPOINT_VERSION = 1
_RESUME_FIXED = ("seed", "batch_size", "grad_accum", "noise_samples", "normalization", "num_samples", "lr",
                 "min_lr_ratio", "weight_decay", "betas", "warmup_steps", "precision")


class EMA:
    """Exponential moving average of parameters, updated once per optimizer step.

    The decay ramps as ``min(decay, (1 + n) / (10 + n))`` over the first updates.
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.num_updates = 0
        self.shadow = {n: p.detach().clone().float() for n, p in model.named_parameters()}

    def current_decay(self) -> float:
        n = self.num_updates
        return min(self.decay, (1 + n) / (10 + n))

    def _shadow_on(self, name: str, device: torch.device) -> Tensor:
        t = self.shadow[name]
        if t.device != device:  # follow the model across devices (e.g. after accelerator.prepare)
            t = self.shadow[name] = t.to(device)
        return t

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.current_decay()
        for n, p in model.named_parameters():
            self._shadow_on(n, p.device).lerp_(p.detach().float(), 1.0 - d)
        self.num_updates += 1

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for n, p in model.named_parameters():
            p.copy_(self._shadow_on(n, p.device).to(p.dtype))

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": self.shadow}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay, self.num_updates = state["decay"], state["num_updates"]
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}


def lr_lambda(warmup: int, total: int, min_ratio: float) -> Callable[[int], float]:
    """Linear warmup from lr/warmup to lr, then cosine decay to ``min_ratio * lr`` at ``total``."""

    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return f


def param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for _, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def git_info(path: str | Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=path, stderr=subprocess.DEVNULL).decode()

    try:
        status = run("status", "--porcelain")
        return {"commit": run("rev-parse", "HEAD").strip(), "dirty": bool(status.strip()), "status": status,
                "diff": run("diff", "HEAD")}
    except Exception:
        return {"commit": None, "dirty": None, "status": None, "diff": None}


class Trainer:
    def __init__(
        self,
        cfg: RunConfig,
        data: Tensor,
        data_path: str | None = None,
        cli_args: dict[str, Any] | None = None,
        resume: str | None = None,
    ) -> None:
        tc = cfg.train
        self.cfg = cfg
        precision = {"bf16": "bf16", "fp16": "fp16", "fp32": "no"}.get(tc.precision)
        if precision is None:
            raise ValueError(f"unknown precision {tc.precision!r}; use bf16, fp16 or fp32")
        self.accelerator = Accelerator(
            mixed_precision=precision,
            gradient_accumulation_steps=tc.grad_accum,
            cpu=not torch.cuda.is_available(),
        )
        acc = self.accelerator
        self.device = acc.device
        self.run_dir = Path(tc.run_dir)
        self._seed(tc.seed + acc.process_index)

        if data.dim() == 2:
            data = data[..., None]
        if data.shape[-1] != cfg.model.d_in:
            raise ValueError(f"data element dimension {data.shape[-1]} != model.d_in {cfg.model.d_in}")
        if tc.noise_samples < 1 or tc.batch_size < 1 or tc.grad_accum < 1:
            raise ValueError("noise_samples, batch_size and grad_accum must be >= 1")
        self.data_meta = {
            "path": os.path.abspath(data_path) if data_path else None,
            "sha256": file_sha256(data_path) if data_path else None,
            "content_sha256": tensor_sha256(data),
            "shape": list(data.shape),
        }
        state = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
        if state is None and (self.run_dir / "metrics.jsonl").exists() and acc.is_main_process:
            raise ValueError(f"run_dir {self.run_dir} already holds a run; resume it or choose another run_dir")
        if state is not None:
            self._check_resume(state)
            self.normalizer = Normalizer.from_state_dict(state["normalizer"])
        else:
            self.normalizer = Normalizer(tc.normalization).fit(data)
        self.data = self.normalizer.transform(data).to(self.device)
        per_step = tc.batch_size * acc.num_processes
        if per_step > self.data.shape[0]:
            raise ValueError(f"batch_size * num_processes = {per_step} exceeds the {self.data.shape[0]} samples")

        self.schedule: _Base = make_schedule(cfg.diffusion)
        model = CausalDenoiser(cfg.model)
        self.raw_model = model
        opt = torch.optim.AdamW(param_groups(model, tc.weight_decay), lr=tc.lr, betas=tc.betas)
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda(tc.warmup_steps, tc.max_steps, tc.min_lr_ratio)
        )
        fwd_model = cast(nn.Module, torch.compile(model)) if tc.compile else model
        self.model, self.optimizer = acc.prepare(fwd_model, opt)
        self.ema = EMA(model, tc.ema_decay)  # after prepare: DDP has broadcast rank 0's initial weights

        self.step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self._perm: Tensor | None = None
        if state is not None:
            assert resume is not None
            self._load_state(state, resume)
        elif acc.is_main_process:
            self._write_metadata(cli_args or {})

    def _check_resume(self, state: dict[str, Any]) -> None:
        if state.get("version") != CHECKPOINT_VERSION:
            raise ValueError(f"unsupported checkpoint version {state.get('version')}")
        old, new = state["data"], self.data_meta
        if old["shape"] != new["shape"] or old["content_sha256"] != new["content_sha256"]:
            raise ValueError(f"resume data differ from the checkpoint's: {old} vs {new}")
        saved = RunConfig.from_dict(state["config"])
        for section in ("model", "diffusion"):
            if getattr(saved, section) != getattr(self.cfg, section):
                raise ValueError(f"resume config section {section!r} differs from the checkpoint's")
        for name in _RESUME_FIXED:  # settings that the optimizer state or the data/noise streams depend on
            if getattr(saved.train, name) != getattr(self.cfg.train, name):
                raise ValueError(f"train.{name} differs from the checkpoint's ({getattr(saved.train, name)})")

    # ------------------------------------------------------------------ utilities
    @staticmethod
    def _seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)

    @staticmethod
    def _rng_state() -> dict[str, Any]:
        # plain tensors and lists only, so checkpoints load with ``weights_only=True``
        name, keys, pos, has_gauss, gauss = np.random.get_state()
        version, internal, gauss_next = random.getstate()
        return {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": {"keys": torch.from_numpy(np.asarray(keys, dtype=np.int64)), "pos": int(pos),
                      "has_gauss": int(has_gauss), "gauss": float(gauss)},
            "python": {"version": version, "internal": list(internal), "gauss_next": gauss_next},
        }

    @staticmethod
    def _set_rng_state(rng: dict[str, Any]) -> None:
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        n = rng["numpy"]
        np.random.set_state(("MT19937", n["keys"].numpy().astype(np.uint32), n["pos"], n["has_gauss"], n["gauss"]))
        p = rng["python"]
        random.setstate((p["version"], tuple(p["internal"]), p["gauss_next"]))

    def _next_batch(self) -> Tensor:
        tc, acc = self.cfg.train, self.accelerator
        per_step = tc.batch_size * acc.num_processes
        n_batches = self.data.shape[0] // per_step
        if self._perm is None or self.batch_in_epoch >= n_batches:
            if self._perm is not None:
                self.epoch += 1
                self.batch_in_epoch = 0
            g = torch.Generator().manual_seed(tc.seed * 1_000_003 + self.epoch)
            self._perm = torch.randperm(self.data.shape[0], generator=g)
        start = self.batch_in_epoch * per_step + acc.process_index * tc.batch_size
        idx = self._perm[start : start + tc.batch_size].to(self.device)
        self.batch_in_epoch += 1
        return self.data[idx]

    def _write_metadata(self, cli_args: dict[str, Any]) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.save(self.run_dir / "config.yaml")
        git = git_info(Path(__file__).resolve().parent)
        if git.get("diff"):
            (self.run_dir / "git.diff").write_text(git["diff"])
        meta = {
            "cli_args": cli_args,
            "data": self.data_meta,
            "git": {k: git[k] for k in ("commit", "dirty", "status")},
            "versions": {"python": platform.python_version(), "torch": torch.__version__},
            "host": platform.node(),
            "num_processes": self.accelerator.num_processes,
            "start_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (self.run_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    def _log(self, record: dict[str, Any]) -> None:
        if self.accelerator.is_main_process:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with open(self.run_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------------ training
    def train(self) -> None:
        tc, acc = self.cfg.train, self.accelerator
        dc = self.cfg.diffusion
        self.model.train()
        loss_sum = torch.zeros((), device=self.device)
        loss_n = 0
        t0 = time.time()
        while self.step < tc.max_steps:
            with acc.accumulate(self.model):
                x0 = self._next_batch()
                with acc.autocast():
                    loss = diffusion_loss(self.model, self.schedule, x0, dc.parameterization, dc.loss_weight,
                                          tc.noise_samples)
                acc.backward(loss)
                if acc.sync_gradients and tc.grad_clip > 0:
                    acc.clip_grad_norm_(self.model.parameters(), tc.grad_clip)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
            loss_sum += loss.detach()
            loss_n += 1
            if not acc.sync_gradients or acc.optimizer_step_was_skipped:  # fp16 overflow: no update happened
                continue
            self.step += 1
            self.lr_scheduler.step()
            self.ema.update(self.raw_model)
            if self.step % tc.log_every == 0 or self.step == tc.max_steps:
                mean_loss = acc.reduce(loss_sum, reduction="mean").item() / loss_n
                self._log({"step": self.step, "epoch": self.epoch, "loss": mean_loss,
                           "lr": self.lr_scheduler.get_last_lr()[0], "sec": round(time.time() - t0, 2)})
                loss_sum.zero_()
                loss_n = 0
            if self.step % tc.ckpt_every == 0 or self.step == tc.max_steps:
                self.save()

    # ------------------------------------------------------------------ checkpoints
    def state_dict(self) -> dict[str, Any]:
        acc = self.accelerator
        return {
            "version": CHECKPOINT_VERSION,
            "step": self.step,
            "epoch": self.epoch,
            "batch_in_epoch": self.batch_in_epoch,
            "config": self.cfg.to_dict(),
            "model": self.raw_model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "scaler": acc.scaler.state_dict() if acc.scaler is not None else None,
            "normalizer": self.normalizer.state_dict(),
            "data": self.data_meta,
            "num_processes": acc.num_processes,
            "rng": self._rng_state(),  # rank 0; other ranks write <ckpt>.rank<k>.rng
        }

    def save(self) -> Path:
        acc = self.accelerator
        d = self.run_dir / "checkpoints"
        path = d / f"step-{self.step:08d}.pt"
        if acc.is_main_process:
            d.mkdir(parents=True, exist_ok=True)
        acc.wait_for_everyone()
        if acc.process_index > 0:
            torch.save(self._rng_state(), Path(f"{path}.rank{acc.process_index}.rng"))
        else:
            torch.save(self.state_dict(), path)
            latest = d / "latest.pt"
            if latest.is_symlink() or latest.exists():
                latest.unlink()
            latest.symlink_to(path.name)
        acc.wait_for_everyone()
        return path

    def _load_state(self, state: dict[str, Any], path: str | Path) -> None:
        acc = self.accelerator
        self.raw_model.load_state_dict(state["model"])
        self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        if state["scaler"] is not None and acc.scaler is not None:
            acc.scaler.load_state_dict(state["scaler"])
        self.step, self.epoch, self.batch_in_epoch = state["step"], state["epoch"], state["batch_in_epoch"]
        g = torch.Generator().manual_seed(self.cfg.train.seed * 1_000_003 + self.epoch)
        self._perm = torch.randperm(self.data.shape[0], generator=g)
        if acc.process_index == 0:
            self._set_rng_state(state["rng"])
            return
        rank_file = Path(f"{Path(path).resolve()}.rank{acc.process_index}.rng")  # latest.pt is a symlink
        if state.get("num_processes") == acc.num_processes and rank_file.exists():
            self._set_rng_state(torch.load(rank_file, map_location="cpu", weights_only=True))
        else:  # different world size: noise streams cannot be continued exactly
            self._seed(self.cfg.train.seed + 7919 * acc.process_index + self.step)


def load_model(path: str | Path, use_ema: bool = True, device: str | torch.device = "cpu"
               ) -> tuple[CausalDenoiser, _Base, Normalizer, RunConfig]:
    """Rebuild the model, schedule and normalizer from a checkpoint alone."""
    return model_from_state(torch.load(path, map_location="cpu", weights_only=True), use_ema, device)


def model_from_state(state: dict[str, Any], use_ema: bool = True, device: str | torch.device = "cpu"
                     ) -> tuple[CausalDenoiser, _Base, Normalizer, RunConfig]:
    """Same as :func:`load_model` for an already loaded checkpoint dictionary."""
    cfg = RunConfig.from_dict(state["config"])
    model = CausalDenoiser(cfg.model)
    model.load_state_dict(state["model"])
    if use_ema:
        ema = EMA(model, cfg.train.ema_decay)
        ema.load_state_dict(state["ema"])
        ema.copy_to(model)
    return (model.to(device).eval(), make_schedule(cfg.diffusion),
            Normalizer.from_state_dict(state["normalizer"]), cfg)
