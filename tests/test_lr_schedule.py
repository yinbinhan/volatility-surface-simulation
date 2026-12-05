"""Guards the learning-rate schedule: warm-up and one cosine decay that follow --epochs."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diffusion"))

from adapted_sequential_diffusion import config  # noqa: E402
from adapted_sequential_diffusion.sequential_diffusion import WarmUpCosineAnnealingWarmRestarts  # noqa: E402
from train import lr_schedule_epochs  # noqa: E402


def _learning_rates(epochs, warmup, cosine):
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=config.LEARNING_RATE)
    scheduler = WarmUpCosineAnnealingWarmRestarts(
        optimizer, warmup_iters=warmup, T_0=cosine, T_mult=1, eta_min=config.COSINE_LR_MIN, cosine_steps=cosine
    )
    rates = []
    for epoch in range(epochs):  # same order as the trainer: step(epoch) before the epoch's batches
        scheduler.step(epoch)
        rates.append(optimizer.param_groups[0]["lr"])
    return rates


def test_default_epochs_give_the_earlier_schedule():
    assert lr_schedule_epochs(3000) == (1600, 1400)


@pytest.mark.parametrize("epochs", [3000, 1000, 200])
def test_schedule_peaks_once_and_ends_at_the_floor(epochs):
    warmup, cosine = lr_schedule_epochs(epochs)
    assert warmup + cosine == epochs
    rates = _learning_rates(epochs, warmup, cosine)
    assert math.isclose(max(rates), config.LEARNING_RATE)
    assert config.COSINE_LR_MIN <= rates[-1] < 1.05 * config.COSINE_LR_MIN
