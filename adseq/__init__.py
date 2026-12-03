"""Adapted sequential diffusion.

A single causal transformer parameterizes the conditional denoiser of each sequence element given
its clean history. Training covers all positions in one forward pass; generation proceeds position
by position with a key/value cache of the clean history.
"""

from adseq.config import DiffusionConfig, ModelConfig, RunConfig, SampleConfig, TrainConfig
from adseq.diffusion import CosineSchedule, OUSchedule, make_schedule
from adseq.generate import generate, generate_iter
from adseq.model import CausalDenoiser

__all__ = [
    "CausalDenoiser",
    "CosineSchedule",
    "DiffusionConfig",
    "ModelConfig",
    "OUSchedule",
    "RunConfig",
    "SampleConfig",
    "TrainConfig",
    "generate",
    "generate_iter",
    "make_schedule",
]
