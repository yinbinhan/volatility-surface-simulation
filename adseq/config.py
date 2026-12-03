"""Dataclass configurations with YAML round-trip."""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    d_in: int = 1  # dimension of one sequence element (token)
    dim: int = 256
    depth: int = 8
    heads: int = 4
    ff_mult: int = 4
    dropout: float = 0.0
    rope_base: float = 10000.0
    window: int | None = None  # history window W: condition on the last W values only; None = full history
    attention: str = "auto"  # "auto" | "flex" | "sdpa"


@dataclass
class DiffusionConfig:
    schedule: str = "cosine"  # "cosine" | "ou"
    logsnr_min: float = -15.0  # cosine schedule clipping
    logsnr_max: float = 15.0
    ou_t0: float = 1e-3  # OU schedule: diffusion time t in [t0, T], alpha = exp(-t/2)
    ou_T: float = 10.0
    parameterization: str = "v"  # "v" | "eps" | "x0"
    loss_weight: str = "none"  # "none": MSE on the parameterization target; "eps": eps-MSE equivalent


@dataclass
class TrainConfig:
    data_path: str = ""
    num_samples: int | None = None
    normalization: str = "global"  # "global" | "per_position" | "none"
    batch_size: int = 256
    noise_samples: int = 1  # noisy copies per position sharing one clean-history pass
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.99)
    warmup_steps: int = 1000
    max_steps: int = 20000
    grad_accum: int = 1
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    precision: str = "bf16"  # "bf16" | "fp16" | "fp32"
    compile: bool = False
    seed: int = 0
    log_every: int = 100
    ckpt_every: int = 5000
    run_dir: str = "runs/default"


@dataclass
class SampleConfig:
    num_samples: int = 1024
    batch_size: int = 1024
    steps: int = 50
    solver: str = "dpmpp2m"  # "dpmpp2m" (deterministic, second order) | "ddim"
    eta: float = 0.0  # DDIM noise level: 0 = deterministic, 1 = sample the Gaussian posterior at each step
    horizon: int | None = None  # number of generated positions; None = training length
    prefix_path: str | None = None
    prefix_len: int = 0
    use_ema: bool = True
    seed: int = 0


def _coerce(value: Any, hint: Any, name: str) -> Any:
    """Convert a parsed YAML value to the annotated field type (YAML reads ``1e-3`` as a string)."""
    if value is None:
        return None
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        for arg in typing.get_args(hint):
            if arg is type(None):
                continue
            try:
                return _coerce(value, arg, name)
            except (TypeError, ValueError):
                continue
        raise ValueError(f"{name}: cannot convert {value!r} to {hint}")
    if origin is tuple:
        return tuple(_coerce(v, a, name) for v, a in zip(value, typing.get_args(hint), strict=True))
    if hint is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{name}: expected a boolean, got {value!r}")
        return value
    if hint is int:
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError(f"{name}: expected an integer, got {value!r}")
        return int(value)
    if hint is float:
        if isinstance(value, bool):
            raise ValueError(f"{name}: expected a number, got {value!r}")
        return float(value)
    if hint is str:
        return str(value)
    return value


_SECTIONS = {"model": ModelConfig, "diffusion": DiffusionConfig, "train": TrainConfig, "sample": SampleConfig}


@dataclass
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    sample: SampleConfig = field(default_factory=SampleConfig)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["train"]["betas"] = list(d["train"]["betas"])
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunConfig:
        unknown = set(d) - set(_SECTIONS)
        if unknown:
            raise ValueError(f"unknown config sections: {sorted(unknown)}")
        built: dict[str, Any] = {}
        for name, klass in _SECTIONS.items():
            values = dict(d.get(name) or {})
            fields = {f.name for f in dataclasses.fields(klass)}
            bad = set(values) - fields
            if bad:
                raise ValueError(f"unknown {name} fields: {sorted(bad)}")
            hints = typing.get_type_hints(klass)
            values = {k: _coerce(v, hints[k], f"{name}.{k}") for k, v in values.items()}
            built[name] = klass(**values)
        return cls(**built)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    @classmethod
    def load(cls, path: str | Path) -> RunConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    def override(self, assignments: list[str]) -> RunConfig:
        """Apply ``section.key=value`` overrides; values are parsed as YAML scalars."""
        d = self.to_dict()
        for a in assignments:
            key, sep, raw = a.partition("=")
            section, _, name = key.partition(".")
            if not sep or section not in d or name not in d[section]:
                raise ValueError(f"invalid override: {a!r}")
            d[section][name] = yaml.safe_load(raw)
        return RunConfig.from_dict(d)
