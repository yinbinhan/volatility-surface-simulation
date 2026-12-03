import math
import copy
import warnings
from pathlib import Path
from multiprocessing import cpu_count
from scipy.stats import ortho_group
from torch.utils.tensorboard import SummaryWriter
import os

import torch
import numpy as np
from torch import nn, einsum
import torch.nn.functional as F
from torch.nn import Module
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from torch.optim import AdamW
from torchvision import transforms as T, utils

import torch.optim.lr_scheduler as lr_scheduler
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, CosineAnnealingWarmRestarts

from PIL import Image
from tqdm.auto import tqdm
from ema_pytorch import EMA
from accelerate import Accelerator


# helpers functions

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def identity(t, *args, **kwargs):
    return t

def cycle(dl):
    while True:
        for data in dl:
            yield data

def has_int_squareroot(num):
    return (math.sqrt(num) ** 2) == num

def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr

def convert_image_to_fn(img_type, image):
    if image.mode != img_type:
        return image.convert(img_type)
    return image

# normalization functions

def normalize_to_neg_one_to_one(img):
    return img * 2 - 1

def unnormalize_to_zero_to_one(t):
    return (t + 1) * 0.5


# sinusoidal positional embeds

class SinusoidalPosEmb(Module):
    def __init__(self, dim, theta = 10000):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class ConditionalTransformer(Module):
    """Transformer that predicts the noise of one entry conditioned on history."""

    def __init__(
        self,
        *,
        seq_len,
        dim=256,
        depth=6,
        heads=8,
        ff_mult=4,
        dropout=0.1,
        use_bos_token=False,
        use_alibi=False,
        alibi_slope=1.0,
        first_token_bias=0.0,
        state_shape=None,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.use_bos_token = use_bos_token
        self.use_alibi = use_alibi
        self.alibi_slope = alibi_slope
        self.first_token_bias = first_token_bias
        self.state_shape = tuple(state_shape) if state_shape is not None else ()
        self.state_dim = int(np.prod(self.state_shape)) if len(self.state_shape) > 0 else 1
        self.value_proj = nn.Linear(self.state_dim, dim)
        self.indicator_embed = nn.Embedding(2, dim)
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        emb_len = seq_len + (1 if use_bos_token else 0)
        self.pos_emb = nn.Parameter(torch.randn(emb_len, dim))
        if use_bos_token:
            self.bos_token = nn.Parameter(torch.randn(1, 1, dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * ff_mult),
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, depth)
        mask = torch.triu(torch.ones(emb_len, emb_len), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        self.register_buffer('causal_mask', mask)
        if self.use_alibi or self.first_token_bias != 0.0:
            positions = torch.arange(emb_len)
            distances = positions.unsqueeze(0) - positions.unsqueeze(1)
            distances = distances.clamp_min(0).float()
            alibi_bias = torch.zeros(emb_len, emb_len)
            if self.use_alibi:
                alibi_bias -= self.alibi_slope * distances
            if self.first_token_bias != 0.0:
                alibi_bias[:, 0] += self.first_token_bias
            self.register_buffer('alibi_bias', alibi_bias)
        self.dropout = nn.Dropout(dropout)
        # Small prediction head so representation and scalar output can live in different spaces
        # Empirically, stacking two hidden layers stabilizes gradients, so keep both.
        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, self.state_dim)
        )

    def _flatten_states(self, values):
        if values.ndim < 2:
            raise ValueError('values must have shape [batch, seq_len, ...]')
        if values.ndim == 2:
            values = values.unsqueeze(-1)
        batch, seq_len = values.shape[:2]
        values = values.reshape(batch, seq_len, -1)
        if values.shape[-1] != self.state_dim:
            raise ValueError(
                f'expected per-step state dimension {self.state_dim}, got {values.shape[-1]}. '
                'Set `state_shape` to match your data.'
            )
        return values

    def forward(self, values, target_indices, timesteps, key_padding_mask):
        """Forward pass.

        Args:
            values: Tensor of shape [batch, seq_len, ...] containing history and noisy entry.
            target_indices: Long tensor [batch] for the index of the noisy entry.
            timesteps: Long tensor [batch] for diffusion step.
            key_padding_mask: Bool tensor [batch, seq_len] masking padded entries (True => ignore).
        Returns:
            Predicted noise tensor for each batch element with shape [batch, *state_shape]
            (or [batch] when state_shape is empty).
        """
        values = self._flatten_states(values)
        batch, seq_len, _ = values.shape
        device = values.device
        tokens = self.value_proj(values)
        offset = 1 if self.use_bos_token else 0
        if self.use_bos_token:
            bos = self.bos_token.expand(batch, -1, -1)
            tokens = torch.cat([bos, tokens], dim=1)

        seq_len_tokens = tokens.shape[1]
        pos = self.pos_emb[:seq_len_tokens].unsqueeze(0)
        tokens = tokens + pos
        indicator = torch.zeros(batch, seq_len_tokens, dtype=torch.long, device=device)
        indicator.scatter_(1, (target_indices + offset).unsqueeze(1), 1)
        tokens = tokens + self.indicator_embed(indicator)
        time_emb = self.time_mlp(timesteps.float())
        tokens[torch.arange(batch, device=device), target_indices + offset] += time_emb
        tokens = self.dropout(tokens)
        mask = self.causal_mask[:seq_len_tokens, :seq_len_tokens]
        if self.use_alibi or self.first_token_bias != 0.0:
            mask = mask + self.alibi_bias[:seq_len_tokens, :seq_len_tokens]
        if self.use_bos_token:
            key_padding_mask = F.pad(key_padding_mask, (1, 0), value=False)
        encoded = self.encoder(tokens, mask=mask, src_key_padding_mask=key_padding_mask)
        target_states = encoded[torch.arange(batch, device=device), target_indices + offset]
        pred = self.output(target_states)
        if len(self.state_shape) == 0:
            return pred.squeeze(-1)
        return pred.view(batch, *self.state_shape)

# gaussian diffusion trainer class

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def linear_beta_schedule(timesteps):
    """
    linear schedule, proposed in original ddpm paper
    """
    scale = 1000 / timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype = torch.float64)

def cosine_beta_schedule(timesteps, s = 10):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype = torch.float64) / timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)

def sigmoid_beta_schedule(timesteps, start = -3, end = 3, tau = 1, clamp_min = 1e-5):
    """
    sigmoid schedule
    proposed in https://arxiv.org/abs/2212.11972 - Figure 8
    better for images > 64x64, when used during training
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype = torch.float64) / timesteps
    v_start = torch.tensor(start / tau).sigmoid()
    v_end = torch.tensor(end / tau).sigmoid()
    alphas_cumprod = (-((t * (end - start) + start) / tau).sigmoid() + v_end) / (v_end - v_start)
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)
    
# Numerical Experiments --- generator of our simulated data    

class GaussianLatentSampler2D_Finance(object):
    def __init__(self, d_inner, image_size):
        self.image_size = image_size
        self.d_inner, self.d_outer = d_inner, image_size[0]*image_size[1]
        self.A = np.random.randn(self.d_inner, self.d_outer)

    def generate_data(self, N, latent_mean, latent_cov, noise_mean=None, noise_cov=None, sort_var=True, torch_tensor=False):
        if sort_var:
            if noise_cov is not None:
                diagonal_elements = np.diag(self.A.T.dot(latent_cov).dot(self.A) + noise_cov)
                # Sort the diagonal elements in descending order and get the indices
                sorted_indices = np.argsort(diagonal_elements)[::-1]
                factor = np.random.multivariate_normal(latent_mean, latent_cov, N).dot(self.A)
                x = factor + np.random.multivariate_normal(noise_mean, noise_cov, N)
                factor = factor[:, sorted_indices]
                x = x[:, sorted_indices]
            else:
                diagonal_elements = np.diag(self.A.T.dot(latent_cov).dot(self.A))
                # Sort the diagonal elements in descending order and get the indices
                sorted_indices = np.argsort(diagonal_elements)[::-1]
                factor = np.random.multivariate_normal(latent_mean, latent_cov, N).dot(self.A)
                x = factor
                factor = factor[:, sorted_indices]
                x = x[:, sorted_indices]
        else:
            if noise_cov is not None:
                factor = np.random.multivariate_normal(latent_mean, latent_cov, N).dot(self.A)
                x = factor + np.random.multivariate_normal(noise_mean, noise_cov, N)
            else:
                factor = np.random.multivariate_normal(latent_mean, latent_cov, N).dot(self.A)
                x = factor
        if torch_tensor:
            factor = torch.from_numpy(factor).float()
            x = torch.from_numpy(x).float()

        return factor, x.reshape((N, self.image_size[0], self.image_size[1]))


class SequentialGaussianDiffusion(Module):
    """Sequential diffusion process that denoises entries one-by-one."""

    def __init__(
        self,
        model,
        *,
        seq_len,
        timesteps=1000,
        sampling_timesteps=None,
        ddim_eta=0.0,
        objective='pred_noise',
        beta_schedule='cosine',
        schedule_fn_kwargs=dict(),
        auto_normalize=False,
        state_shape=None,
    ):
        super().__init__()
        self.model = model
        self.seq_len = seq_len
        self.objective = objective
        inferred_state_shape = getattr(model, 'state_shape', ())
        self.state_shape = tuple(state_shape) if state_shape is not None else tuple(inferred_state_shape)

        if beta_schedule == 'linear':
            beta_schedule_fn = linear_beta_schedule
        elif beta_schedule == 'cosine':
            beta_schedule_fn = cosine_beta_schedule
        elif beta_schedule == 'sigmoid':
            beta_schedule_fn = sigmoid_beta_schedule
        else:
            raise ValueError(f'unknown beta schedule {beta_schedule}')

        betas = beta_schedule_fn(timesteps, **schedule_fn_kwargs)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.)

        self.num_timesteps = int(betas.shape[0])

        register_buffer = lambda name, val: self.register_buffer(name, val.to(torch.float32))

        register_buffer('betas', betas)
        register_buffer('alphas_cumprod', alphas_cumprod)
        register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        register_buffer('posterior_variance', posterior_variance)
        register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min=1e-20)))
        register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        register_buffer('posterior_mean_coef2', (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))

        snr = alphas_cumprod / (1 - alphas_cumprod)
        if objective == 'pred_noise':
            loss_weight = torch.ones_like(snr)
        elif objective == 'pred_x0':
            loss_weight = snr
        elif objective == 'pred_v':
            loss_weight = snr / (snr + 1)
        else:
            raise ValueError(f'unknown objective {objective}')
        register_buffer('loss_weight', loss_weight)

        self.normalize = normalize_to_neg_one_to_one if auto_normalize else identity
        self.unnormalize = unnormalize_to_zero_to_one if auto_normalize else identity

        self.sampling_timesteps = self.num_timesteps if sampling_timesteps is None else int(sampling_timesteps)
        if self.sampling_timesteps <= 0:
            raise ValueError("sampling_timesteps must be a positive integer")
        self.is_ddim_sampling = self.sampling_timesteps < self.num_timesteps
        self.ddim_sampling_eta = float(ddim_eta)

    @property
    def device(self):
        return self.betas.device

    def build_context(self, sequences, target_indices, target_values):
        device = sequences.device
        batch, seq_len = sequences.shape[:2]
        arange = torch.arange(seq_len, device=device)
        prefix_mask = arange.unsqueeze(0) < target_indices.unsqueeze(1)
        while prefix_mask.ndim < sequences.ndim:
            prefix_mask = prefix_mask.unsqueeze(-1)
        context = torch.zeros_like(sequences)
        context = torch.where(prefix_mask, sequences, context)
        context[torch.arange(batch, device=device), target_indices] = target_values
        key_padding_mask = arange.unsqueeze(0) > target_indices.unsqueeze(1)
        return context, key_padding_mask

    def q_sample(self, x_start, t, noise):
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def predict_v(self, x_start, t, noise):
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * noise -
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * x_start
        )

    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0)
            / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )

    def predict_start_from_v(self, x_t, t, v):
        return (
            extract(self.sqrt_alphas_cumprod, t, x_t.shape) * x_t -
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * v
        )

    def predict_noise_from_v(self, x_t, t, v):
        return (
            extract(self.sqrt_alphas_cumprod, t, x_t.shape) * v +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * x_t
        )

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_losses(self, sequences, t, target_indices, noise=None):
        batch = sequences.shape[0]
        target = sequences[torch.arange(batch, device=self.device), target_indices]
        noise = default(noise, lambda: torch.randn_like(target))
        noisy_target = self.q_sample(target, t, noise)
        context, key_padding_mask = self.build_context(sequences, target_indices, noisy_target)
        pred = self.model(context, target_indices, t, key_padding_mask)

        if self.objective == 'pred_noise':
            target_value = noise
        elif self.objective == 'pred_x0':
            target_value = target
        elif self.objective == 'pred_v':
            target_value = self.predict_v(target, t, noise)
        loss = F.mse_loss(pred, target_value, reduction='none')
        loss = loss * extract(self.loss_weight, t, loss.shape)
        return loss.mean()

    def forward(self, sequences, *args, **kwargs):
        batch, seq_len = sequences.shape[:2]
        assert seq_len == self.seq_len, f'sequence length must be {self.seq_len}'
        expected_ndim = 2 + len(self.state_shape)
        if sequences.ndim != expected_ndim:
            raise ValueError(
                f'expected input shape [batch, seq_len, *state_shape] with {expected_ndim} dimensions, '
                f'got {sequences.shape}'
            )
        if len(self.state_shape) > 0 and tuple(sequences.shape[2:]) != self.state_shape:
            raise ValueError(
                f'expected trailing shape {self.state_shape}, got {tuple(sequences.shape[2:])}'
            )
        t = torch.randint(0, self.num_timesteps, (batch,), device=sequences.device).long()
        target_indices = torch.randint(0, self.seq_len, (batch,), device=sequences.device).long()
        return self.p_losses(sequences, t, target_indices, *args, **kwargs)

    def _build_ddim_time_pairs(self):
        device = self.device
        times = torch.linspace(0, self.num_timesteps - 1, steps=self.sampling_timesteps, device=device)
        times = torch.flip(times.long(), dims=[0]).tolist()
        if len(times) == 1:
            return [(times[0], -1)]
        return list(zip(times[:-1], times[1:] + [-1]))

    def _model_predictions(self, context, key_padding_mask, target_indices, x_t, times):
        """Return predicted noise and x_start for a given timestep.

        Supports objectives of predicting noise, x0, or velocity (v).
        """

        model_out = self.model(context, target_indices, times, key_padding_mask)

        if self.objective == 'pred_noise':
            pred_noise = model_out
            x_start = self.predict_start_from_noise(x_t, times, pred_noise)
        elif self.objective == 'pred_x0':
            x_start = model_out
            pred_noise = self.predict_noise_from_start(x_t, times, x_start)
        elif self.objective == 'pred_v':
            x_start = self.predict_start_from_v(x_t, times, model_out)
            pred_noise = self.predict_noise_from_v(x_t, times, model_out)
        else:
            raise ValueError(f'unknown objective {self.objective}')

        return pred_noise, x_start

    def _ddpm_step(self, sequences, pos):
        batch_size = sequences.size(0)
        x_t = torch.randn((batch_size, *self.state_shape), device=self.device)
        target_indices = torch.full((batch_size,), pos, device=self.device, dtype=torch.long)
        for t in reversed(range(self.num_timesteps)):
            times = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            context, key_padding_mask = self.build_context(sequences, target_indices, x_t)
            pred_noise, x_start = self._model_predictions(
                context,
                key_padding_mask,
                target_indices,
                x_t,
                times,
            )
            if t == 0:
                x_t = x_start
            else:
                model_mean, _, log_variance = self.q_posterior(x_start, x_t, times)
                noise = torch.randn_like(x_t)
                x_t = model_mean + (0.5 * log_variance).exp() * noise
        return x_t

    def _ddim_step(self, sequences, pos):
        batch_size = sequences.size(0)
        x_t = torch.randn((batch_size, *self.state_shape), device=self.device)
        target_indices = torch.full((batch_size,), pos, device=self.device, dtype=torch.long)
        time_pairs = self._build_ddim_time_pairs()

        for time, time_next in time_pairs:
            time_cond = torch.full((batch_size,), time, device=self.device, dtype=torch.long)
            context, key_padding_mask = self.build_context(sequences, target_indices, x_t)
            pred_noise, x_start = self._model_predictions(
                context,
                key_padding_mask,
                target_indices,
                x_t,
                time_cond,
            )

            if time_next < 0:
                x_t = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = self.ddim_sampling_eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()

            noise = torch.randn_like(x_t)
            x_t = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise

        return x_t

    @torch.inference_mode()
    def sample(
        self,
        batch_size=16,
        save_timesteps=None,
        return_all_timesteps=False,
        conditioning=None,
        conditioning_mask=None,
        start_idx=0,
        end_idx=None,
        show_progress=False,
        progress_desc=None,
    ):
        if save_timesteps is not None:
            warnings.warn(
                "Sequential sampling currently ignores `save_timesteps`; only the fully denoised sequences are returned.",
                stacklevel=2,
            )
        if return_all_timesteps:
            warnings.warn(
                "Sequential sampling does not expose intermediate histories; returning only the final sequences.",
                stacklevel=2,
            )

        sequences = torch.zeros((batch_size, self.seq_len, *self.state_shape), device=self.device)
        if conditioning is not None:
            conditioning = conditioning.to(self.device)
            if conditioning.dim() == 1 + len(self.state_shape):
                conditioning = conditioning.unsqueeze(0)
            if conditioning.shape != sequences.shape:
                raise ValueError(
                    "conditioning must have shape [batch_size, seq_len, *state_shape] or [seq_len, *state_shape]"
                )
            if conditioning_mask is None:
                raise ValueError("conditioning_mask is required when conditioning is provided")
            if conditioning_mask.dim() == 1:
                conditioning_mask = conditioning_mask.unsqueeze(0).expand(batch_size, -1)
            if conditioning_mask.shape != sequences.shape[:2]:
                raise ValueError("conditioning_mask must have shape [batch_size, seq_len] or [seq_len]")
            conditioning_mask = conditioning_mask.bool()
            if not (conditioning_mask == conditioning_mask[0]).all():
                raise ValueError("conditioning_mask must be identical across the batch")
            mask = conditioning_mask
            while mask.ndim < sequences.ndim:
                mask = mask.unsqueeze(-1)
            sequences = torch.where(mask, conditioning, sequences)
        elif conditioning_mask is not None:
            raise ValueError("conditioning_mask provided without conditioning values")
        sample_pos = self._ddim_step if self.is_ddim_sampling else self._ddpm_step

        if end_idx is None:
            end_idx = self.seq_len
        start_idx = max(0, int(start_idx))
        end_idx = min(self.seq_len, int(end_idx))
        if start_idx >= end_idx:
            raise ValueError("Sampling window must include at least one index")

        if conditioning_mask is not None:
            conditioned_positions = conditioning_mask[0].bool()
            indices_to_generate = [
                pos
                for pos in range(start_idx, end_idx)
                if not conditioned_positions[pos].item()
            ]
        else:
            indices_to_generate = list(range(start_idx, end_idx))
        iterator = indices_to_generate
        if show_progress:
            iterator = tqdm(
                indices_to_generate,
                desc=progress_desc or "Sampling",
                unit="index",
                leave=False,
            )

        for pos in iterator:
            sequences[:, pos] = sample_pos(sequences, pos)
            if show_progress:
                iterator.set_postfix(index=pos)

        return sequences

class WarmUpCosineAnnealingWarmRestarts:
    def __init__(self, optimizer, warmup_iters=10, T_0=100, T_mult=1, eta_min=1e-6, cosine_steps=200, last_epoch=-1):
        """
        A learning rate scheduler that combines linear warmup, cosine annealing with restarts,
        and a constant learning rate phase at the end.

        Args:
            optimizer: The optimizer to which the scheduler will be applied.
            warmup_iters: Number of warmup iterations.
            T_0: Initial number of iterations for the first cosine cycle.
            T_mult: Multiplicative factor for the length of subsequent cycles.
            eta_min: Minimum learning rate for cosine annealing.
            constant_steps: Number of steps to keep the learning rate constant after warmup and cosine annealing.
            last_epoch: The index of the last epoch (default: -1).
        """
        self.optimizer = optimizer
        self.warmup_iters = warmup_iters
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.last_epoch = last_epoch
        self.cosine_steps = cosine_steps

        # Linear warmup function
        def warmup_fn(step):
            if step < self.warmup_iters:
                return float(step) / float(max(1, self.warmup_iters))
            return 1.0

        # Warmup scheduler
        self.warmup_scheduler = LambdaLR(self.optimizer, lr_lambda=warmup_fn)
        # Cosine annealing with restarts scheduler
        self.cosine_scheduler = CosineAnnealingWarmRestarts(
            self.optimizer, T_0=self.T_0, T_mult=self.T_mult, eta_min=self.eta_min, last_epoch=self.last_epoch
        )

    def step(self, epoch=None):
        """
        Update the learning rate.

        Args:
            epoch: The current epoch (default: None).
        """
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch

        if epoch < self.warmup_iters:
            # Warmup phase
            self.warmup_scheduler.step(epoch)
        elif epoch < self.warmup_iters + self.cosine_steps:
            # Cosine annealing phase
            self.cosine_scheduler.step(epoch - self.warmup_iters)
        else:
            # Constant learning rate phase
            pass  # Do nothing, keep the learning rate constant
        
class Trainer:
    def __init__(
        self,
        diffusion_model,
        dataset,
        optimizer=None,
        scheduler=None,
        *,
        train_lr=1e-4,
        adamw_weight_decay=0.01,
        cosine_scheduler=True,
        warm_up=True,
        warmup_iters=10,
        T_0=40,
        T_mult=1,
        eta_min=1e-6,
        cosine_steps=None,
        train_batch_size=32,
        gradient_accumulate_every=1,
        train_epochs=10,
        ema_update_every=4,
        ema_decay=0.995,
        save_and_sample_every=10,
        num_samples=256,
        results_folder='./results',
        param_path='',
        amp=False,
        mixed_precision_type='fp16',
        split_batches=False,
        max_grad_norm=1.,
        num_workers=0,
        calculate_fid=False,
        num_fid_samples=0,
        save_best_and_latest_only=False,
        save_timesteps=None  # Specific timesteps to save for early stopping evaluation
    ):
        super().__init__()

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # Initialize accelerator for mixed precision training
        self.accelerator = Accelerator(
            split_batches=split_batches,
            mixed_precision=mixed_precision_type if amp else 'no',
            device_placement=True, cpu=False
        )

        # Model and optimizer, scheduler
        self.model = diffusion_model
        
        # Create optimizer if not provided
        if optimizer is None:
            self.optimizer = AdamW(diffusion_model.parameters(), lr=train_lr, betas=(0.9, 0.99), weight_decay=adamw_weight_decay)
        else:
            self.optimizer = optimizer
        
        # Create scheduler if not provided
        if scheduler is None:
            if cosine_scheduler and warm_up:
                # Use warm-up + cosine annealing with restarts
                # If cosine_steps not provided, use T_0 as fallback
                if cosine_steps is None:
                    cosine_steps = T_0
                self.scheduler = WarmUpCosineAnnealingWarmRestarts(
                    self.optimizer, 
                    warmup_iters=warmup_iters,
                    T_0=T_0,
                    T_mult=T_mult,
                    eta_min=eta_min,
                    cosine_steps=cosine_steps
                )
            elif cosine_scheduler:
                # Use cosine annealing without warm-up
                self.scheduler = CosineAnnealingLR(
                    self.optimizer,
                    T_max=T_0,
                    eta_min=eta_min
                )
            else:
                # Use constant learning rate (identity scheduler)
                self.scheduler = LambdaLR(self.optimizer, lr_lambda=lambda epoch: 1.0)
        else:
            self.scheduler = scheduler

        # Dataloader
        self.dataloader = DataLoader(dataset, batch_size=train_batch_size, drop_last=True, shuffle=True, pin_memory=True, num_workers=num_workers)
        self.dataloader = self.accelerator.prepare(self.dataloader)

        # Training hyperparameters
        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_epochs = train_epochs
        self.max_grad_norm = max_grad_norm
        self.save_and_sample_every = save_and_sample_every
        self.num_samples = num_samples
        self.num_fid_samples = num_fid_samples
        self.save_timesteps = save_timesteps  # Store timesteps for early stopping evaluation

        # Model checkpoint and result saving
        self.results_folder = Path(results_folder)
        os.makedirs(self.results_folder, exist_ok=True)
        
        # Results folder setup
        self.checkpoint_folder = self.results_folder / param_path
        os.makedirs(self.checkpoint_folder, exist_ok=True)

        # Exponential Moving Average (EMA)
        if self.accelerator.is_main_process:
            self.ema = EMA(diffusion_model, beta=ema_decay, update_every=ema_update_every)
            self.ema.to(self.device)

        # Prepare model, optimizer, and scheduler with accelerator
        self.model, self.optimizer, self.scheduler = self.accelerator.prepare(self.model, self.optimizer, self.scheduler)

        # Step counter
        self.step = 0

        # FID calculation (optional)
        self.calculate_fid = calculate_fid and self.accelerator.is_main_process
        if self.calculate_fid:
            from fid_evaluation import FIDEvaluation  # Assume FID module is available
            self.fid_scorer = FIDEvaluation(
                batch_size=train_batch_size,
                dl=self.dataloader,
                sampler=self.ema.ema_model,
                channels=self.model.channels,
                accelerator=self.accelerator,
                stats_dir=results_folder,
                num_fid_samples=num_fid_samples
            )
            self.best_fid = float("inf") if save_best_and_latest_only else None

        self.save_best_and_latest_only = save_best_and_latest_only

        # TensorBoard logger
        self.logger = SummaryWriter(log_dir=self.checkpoint_folder)

    def train(self):
        device = self.device
        self.model.to(device)

        for epoch in range(self.train_epochs):
            self.model.train()
            total_loss = 0.0
            num_batches = 0
            total_batches = len(self.dataloader)
            update_pbar_batches = total_batches  # // 2
            grad_norm_total = 0.0
            grad_norm_count = 0
            latest_grad_norm = 0.0
            # Update scheduler for each epoch
            self.scheduler.step(epoch)
            
            with tqdm(total=len(self.dataloader), desc=f"Epoch {epoch+1}/{self.train_epochs}", disable=not self.accelerator.is_main_process) as pbar:
                for batch_idx, data in enumerate(self.dataloader):
                    data = data[0].to(device)

                    # Forward pass with gradient accumulation
                    with self.accelerator.autocast():
                        batch_loss = self.model(data) / self.gradient_accumulate_every
                        total_loss += batch_loss.item()

                    self.accelerator.backward(batch_loss)
                    num_batches += 1

                    # Update model parameters after accumulating `gradient_accumulate_every` batches
                    should_step = (batch_idx + 1) % self.gradient_accumulate_every == 0
                    is_last_batch = (batch_idx + 1) == total_batches
                    if should_step or is_last_batch:
                        grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                        grad_norm_value = grad_norm.item() if torch.is_tensor(grad_norm) else float(grad_norm)
                        if math.isfinite(grad_norm_value):
                            grad_norm_total += grad_norm_value
                            grad_norm_count += 1
                            latest_grad_norm = grad_norm_value
                        self.optimizer.step()
                        self.optimizer.zero_grad()

                        # Update EMA if required
                        if self.accelerator.is_main_process and self.ema and (self.step + 1) % self.ema.update_every == 0:
                            self.ema.update()

                    self.step += 1

                    # Update progress bar and display loss only when update_pbar_batches is reached
                    if (batch_idx + 1) % update_pbar_batches == 0:
                        pbar.set_postfix(loss=total_loss / num_batches, grad_norm=latest_grad_norm)
                        pbar.update(update_pbar_batches)

                # Log metrics at the end of the epoch
                avg_train_loss = total_loss / num_batches
                avg_grad_norm = grad_norm_total / grad_norm_count if grad_norm_count else 0.0

                self.logger.add_scalar('Train/Average Loss', avg_train_loss, epoch)
                self.logger.add_scalar('Train/Average Grad Norm', avg_grad_norm, epoch)
                self.logger.flush()

                tqdm.write(
                    f"Epoch {epoch + 1}/{self.train_epochs} completed with avg loss {avg_train_loss:.4f} "
                    f"and avg grad norm {avg_grad_norm:.4f}"
                )

                # Save model and generate samples at the end of each epoch
                if self.accelerator.is_main_process and (epoch + 1) % self.save_and_sample_every == 0:
                    self.save_and_sample(epoch)  # Save samples and checkpoint at each epoch

        self.logger.close()
        self.accelerator.print("Training complete")

    def save_checkpoint(self, epoch):
        # Save checkpoint at the end of each epoch

        checkpoint_path = self.checkpoint_folder / f"model-epoch-{epoch+1}.pt"
        
        checkpoint = {
            "epoch": epoch + 1,
            "step": self.step,
            "model": self.accelerator.get_state_dict(self.model),
            "optimizer": self.optimizer.state_dict(),
            "ema": self.ema.state_dict() if self.ema else None
        }
        torch.save(checkpoint, checkpoint_path)
        
    def load(self, path):
        accelerator = self.accelerator
        device = accelerator.device

        # Load checkpoint file
        data = torch.load(path, map_location=device, weights_only=True)

        # Load parameters
        model = self.accelerator.unwrap_model(self.model)
        model.load_state_dict(data['model'])

        self.step = data['step']
        self.optimizer.load_state_dict(data['optimizer'])
        
        if self.accelerator.is_main_process:
            self.ema.load_state_dict(data["ema"])

        if 'version' in data:
            print(f"loading from version {data['version']}")
    
    def save_and_sample(self, epoch):
        # Save samples and model checkpoint at each epoch
        if self.num_fid_samples > 0:
            if self.ema:
                self.ema.ema_model.eval()
                with torch.no_grad():
                    # Pass save_timesteps parameter for early stopping evaluation
                    try:
                        samples = self.ema.ema_model.sample(
                            self.num_new_samples,
                            save_timesteps=self.save_timesteps,
                            show_progress=True,
                            progress_desc=f"Sampling (EMA, epoch {epoch+1})",
                        )
                    except TypeError:
                        samples = self.ema.ema_model.sample(self.num_new_samples, save_timesteps=self.save_timesteps)
            else:
                with torch.no_grad():
                    # Pass save_timesteps parameter for early stopping evaluation
                    try:
                        samples = self.model.sample(
                            self.num_new_samples,
                            save_timesteps=self.save_timesteps,
                            show_progress=True,
                            progress_desc=f"Sampling (epoch {epoch+1})",
                        )
                    except TypeError:
                        samples = self.model.sample(self.num_new_samples, save_timesteps=self.save_timesteps)
            
            samples_path = self.checkpoint_folder / f"fid_samples-epoch-{epoch+1}.pt"
            
            torch.save(samples, samples_path)

        self.save_checkpoint(epoch)

        # Calculate FID if enabled
        if self.calculate_fid:
            fid_score = self.fid_scorer.fid_score()
            self.accelerator.print(f'FID Score: {fid_score}')

            if self.save_best_and_latest_only:
                if fid_score < self.best_fid:
                    self.best_fid = fid_score
                    self.save("best")
                self.save("latest")
