"""Causal transformer denoiser.

Token layout. A sequence ``x = (x^1, ..., x^H)`` with ``x^h`` in R^d is represented by clean tokens
``[BOS, x^1, ..., x^{H-1}]`` at positions ``0..H-1`` and, for each target ``h``, a noisy token carrying
``(x_u^h, u)`` at position ``h``. Clean tokens attend to earlier clean tokens. The noisy token of
target ``h`` attends to the clean tokens at positions ``< h`` and to itself, so its output is a
function of ``(x_u^h, u, x^{[1:h)})`` only. Because clean tokens never attend to noisy tokens, their
keys and values do not depend on any noisy input: training evaluates all targets in one pass and
generation caches the clean keys and values.

With ``window = W`` the noisy token of target ``h`` conditions on ``x^{[h-W:h)}`` only (plus BOS).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from adseq.config import ModelConfig

try:  # FlexAttention (torch >= 2.5)
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

    _flex_compiled = torch.compile(flex_attention, dynamic=False)
    HAS_FLEX = True
except Exception:  # pragma: no cover
    HAS_FLEX = False


# ----------------------------------------------------------------------------- masks


def train_mask_mod(H: int) -> Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]:
    """Attention rule for the training layout ``[clean(H) ; noisy(K*H)]`` (True = may attend).

    Clean query ``q < H`` sees clean keys ``kv <= q``. Noisy query ``q = H + k H + i`` (target ``i``,
    0-based) sees clean keys ``kv <= i`` and itself.
    """

    def mask_mod(b: Tensor, h: Tensor, q: Tensor, kv: Tensor) -> Tensor:
        q_noisy = q >= H
        tgt = torch.remainder(q - H, H)
        clean_ok = (kv < H) & torch.where(q_noisy, kv <= tgt, kv <= q)
        return clean_ok | (q_noisy & (kv == q))

    return mask_mod


def dense_mask(mask_mod: Callable[..., Tensor], n: int, device: torch.device | str) -> Tensor:
    q = torch.arange(n, device=device)[:, None]
    kv = torch.arange(n, device=device)[None, :]
    zero = torch.zeros((), dtype=torch.long, device=device)
    return mask_mod(zero, zero, q, kv)


# ----------------------------------------------------------------------------- layers


class Rotary(nn.Module):
    inv_freq: Tensor

    def __init__(self, head_dim: int, base: float) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, pos: Tensor) -> tuple[Tensor, Tensor]:
        """``pos``: (N,) or (B, N) integer positions -> cos, sin broadcastable to (B, heads, N, hd/2)."""
        ang = pos.to(torch.float32)[..., None] * self.inv_freq
        if ang.dim() == 3:
            ang = ang[:, None]
        return ang.cos(), ang.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def qkv_rope(self, x: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B, N, _ = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def attend(self, q: Tensor, k: Tensor, v: Tensor, mask: Any = None, is_causal: bool = False) -> Tensor:
        if HAS_FLEX and isinstance(mask, BlockMask):
            o = cast(Tensor, _flex_compiled(q, k, v, block_mask=mask))
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal)
        B, _, N, _ = o.shape
        return self.out(o.transpose(1, 2).reshape(B, N, -1))


def decode_attention(q: Tensor, k_cache: Tensor, v_cache: Tensor, k_self: Tensor, v_self: Tensor,
                     valid: Tensor) -> Tensor:
    """Attention of one query per sample over the valid cache slots and its own key/value.

    q, k_self, v_self: (B, h, 1, hd); k_cache, v_cache: (B, h, C, hd); valid: (C,) bool. Reads the
    cache once and never copies it, with shapes independent of the number of valid slots.
    """
    scale = q.shape[-1] ** -0.5
    s_cache = (q @ k_cache.transpose(-1, -2)).float() * scale  # (B, h, 1, C)
    s_cache = s_cache.masked_fill(~valid, float("-inf"))
    s_self = (q * k_self).sum(-1, keepdim=True).float() * scale  # (B, h, 1, 1)
    m = torch.maximum(s_cache.amax(-1, keepdim=True), s_self)
    p_cache = (s_cache - m).exp()
    p_self = (s_self - m).exp()
    denom = p_cache.sum(-1, keepdim=True) + p_self
    out = (p_cache.to(v_cache.dtype) @ v_cache).float() + p_self * v_self.float()
    return (out / denom).to(q.dtype)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.dim)
        self.attn = Attention(cfg.dim, cfg.heads)
        self.norm2 = nn.LayerNorm(cfg.dim)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.dim, cfg.ff_mult * cfg.dim), nn.GELU(), nn.Linear(cfg.ff_mult * cfg.dim, cfg.dim)
        )
        self.drop = nn.Dropout(cfg.dropout)

    def mlp_residual(self, x: Tensor) -> Tensor:
        return x + self.drop(self.mlp(self.norm2(x)))


def timestep_embedding(u: Tensor, dim: int, scale: float = 1000.0) -> Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=u.device, dtype=torch.float32) / half)
    ang = (u.to(torch.float32) * scale)[..., None] * freqs
    return torch.cat((ang.sin(), ang.cos()), dim=-1)


# ----------------------------------------------------------------------------- cache


class KVCache:
    """Per-layer keys/values of clean tokens, preallocated and grown by doubling.

    ``length`` clean tokens occupy slots ``[0, length)``; ``next_position`` is the position of the next
    element. Generation preallocates the full capacity so that buffer addresses stay fixed.
    """

    def __init__(self, depth: int, batch: int, heads: int, head_dim: int, device: torch.device,
                 dtype: torch.dtype, capacity: int = 64) -> None:
        self.depth, self.batch, self.heads, self.head_dim = depth, batch, heads, head_dim
        self.device, self.dtype = device, dtype
        self.length = 0
        self.next_position = 0
        self._alloc(capacity)

    def _alloc(self, capacity: int) -> None:
        shape = (self.batch, self.heads, capacity, self.head_dim)
        # zero-filled: masked slots are multiplied by zero attention weight, so they must be finite
        self.k = [torch.zeros(shape, device=self.device, dtype=self.dtype) for _ in range(self.depth)]
        self.v = [torch.zeros(shape, device=self.device, dtype=self.dtype) for _ in range(self.depth)]
        self.capacity = capacity

    def ensure(self, needed: int) -> None:
        if needed <= self.capacity:
            return
        cap = self.capacity
        while cap < needed:
            cap *= 2
        old_k, old_v, n = self.k, self.v, self.length
        self._alloc(cap)
        for i in range(self.depth):
            self.k[i][:, :, :n] = old_k[i][:, :, :n]
            self.v[i][:, :, :n] = old_v[i][:, :, :n]


# ----------------------------------------------------------------------------- model


class CausalDenoiser(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.window is not None and cfg.window < 1:
            raise ValueError("window must be a positive integer or None")
        if cfg.attention not in ("auto", "flex", "sdpa"):
            raise ValueError(f"unknown attention backend {cfg.attention!r}")
        self.cfg = cfg
        self.value_in = nn.Linear(cfg.d_in, cfg.dim)
        self.bos = nn.Parameter(torch.randn(1, 1, cfg.dim) * 0.02)
        self.noisy_embed = nn.Parameter(torch.randn(cfg.dim) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(cfg.dim, cfg.dim), nn.SiLU(), nn.Linear(cfg.dim, cfg.dim))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.d_in)
        self.rotary = Rotary(cfg.dim // cfg.heads, cfg.rope_base)
        self.drop = nn.Dropout(cfg.dropout)
        self._block_masks: dict[tuple[int, int, str], Any] = {}
        # compiled generation state (cache buffers + CUDA graphs) reused across calls of equal shape
        self._generation_state: dict[tuple[Any, ...], Any] = {}

    def clear_generation_cache(self) -> None:
        """Release cache buffers and CUDA graphs kept for repeated compiled generation."""
        self._generation_state.clear()

    def layers(self) -> list[Block]:
        return cast(list[Block], list(self.blocks))

    # -- embeddings
    def _clean(self, values: Tensor) -> Tensor:
        return self.value_in(values)

    def _noisy(self, xt: Tensor, u: Tensor) -> Tensor:
        return self.value_in(xt) + self.noisy_embed + self.time_mlp(timestep_embedding(u, self.cfg.dim))

    def _use_flex(self, device: torch.device) -> bool:
        if self.cfg.attention == "sdpa":
            return False
        if self.cfg.attention == "flex":
            if not HAS_FLEX:
                raise RuntimeError("FlexAttention is unavailable in this torch build")
            return True
        return HAS_FLEX and device.type == "cuda"

    def _train_mask(self, H: int, K: int, device: torch.device) -> Any:
        n = H + K * H
        if not self._use_flex(device):
            return dense_mask(train_mask_mod(H), n, device)
        key = (H, K, str(device))
        if key not in self._block_masks:
            self._block_masks[key] = create_block_mask(
                train_mask_mod(H), B=None, H=None, Q_LEN=n, KV_LEN=n, device=str(device)
            )
        return self._block_masks[key]

    def _run(self, x: Tensor, pos: Tensor, mask: Any = None, is_causal: bool = False) -> Tensor:
        cos, sin = self.rotary(pos)
        x = self.drop(x)
        for blk in self.layers():
            q, k, v = blk.attn.qkv_rope(blk.norm1(x), cos, sin)
            x = x + blk.drop(blk.attn.attend(q, k, v, mask, is_causal))
            x = blk.mlp_residual(x)
        return x

    # -- training
    def forward(self, x0: Tensor, xt: Tensor, u: Tensor) -> Tensor:
        """Alias of :meth:`forward_train` so that wrappers such as DDP see a regular forward call."""
        return self.forward_train(x0, xt, u)

    def forward_train(self, x0: Tensor, xt: Tensor, u: Tensor) -> Tensor:
        """Predictions for every target position.

        x0: (B, H, d) clean sequences; xt: (B, K, H, d) noisy targets; u: (B, K, H) diffusion times.
        Returns (B, K, H, d).
        """
        B, H, d = x0.shape
        K = xt.shape[1]
        if self.cfg.window is not None and self.cfg.window < H:
            return self._forward_train_window(x0, xt, u, self.cfg.window)
        clean = torch.cat((self.bos.expand(B, -1, -1), self._clean(x0[:, : H - 1])), dim=1)
        noisy = self._noisy(xt.reshape(B, K * H, d), u.reshape(B, K * H))
        dev = x0.device
        pos = torch.cat((torch.arange(H, device=dev), torch.arange(1, H + 1, device=dev).repeat(K)))
        out = self._run(torch.cat((clean, noisy), dim=1), pos, self._train_mask(H, K, dev))
        return self.head(self.norm_out(out[:, H:])).view(B, K, H, d)

    def _forward_train_window(self, x0: Tensor, xt: Tensor, u: Tensor, W: int) -> Tensor:
        """Exact history window: one short sequence ``[BOS, x^{[h-W:h)}, noisy_h x K]`` per target."""
        B, H, d = x0.shape
        K = xt.shape[1]
        dev = x0.device
        padded = torch.cat((x0.new_zeros(B, W, d), x0), dim=1)  # padded[:, j] = x0[:, j - W]
        ctx = padded.unfold(1, W, 1)[:, :H].permute(0, 1, 3, 2)  # (B, H, W, d): target i -> x0[i-W:i]
        i = torch.arange(H, device=dev)[:, None]
        r = torch.arange(W, device=dev)[None, :]
        abs_idx = i - W + r  # index into x0 of each context slot
        valid = abs_idx >= 0  # (H, W)
        n_clean = 1 + W
        clean = torch.cat(
            (self.bos.expand(B * H, -1, -1), self._clean(ctx.reshape(B * H, W, d))), dim=1
        )
        noisy = self._noisy(xt.permute(0, 2, 1, 3).reshape(B * H, K, d), u.permute(0, 2, 1).reshape(B * H, K))
        pos = torch.cat(
            (torch.zeros(H, 1, device=dev, dtype=torch.long), abs_idx + 1, (i + 1).expand(H, K)), dim=1
        )  # (H, N)
        N = n_clean + K
        key_ok = torch.cat((torch.ones(H, 1, dtype=torch.bool, device=dev), valid,
                            torch.ones(H, K, dtype=torch.bool, device=dev)), dim=1)  # (H, N)
        q = torch.arange(N, device=dev)[:, None]
        kv = torch.arange(N, device=dev)[None, :]
        structural = ((kv < n_clean) & torch.where(q < n_clean, kv <= q, torch.ones_like(q, dtype=torch.bool))) | (
            kv == q
        )
        mask = (structural[None] & key_ok[:, None, :]) | (kv == q)[None]  # (H, N, N); diagonal keeps rows finite
        mask = mask[None].expand(B, H, N, N).reshape(B * H, 1, N, N)
        pos = pos[None].expand(B, H, N).reshape(B * H, N)
        out = self._run(torch.cat((clean, noisy), dim=1), pos, mask)
        pred = self.head(self.norm_out(out[:, n_clean:]))  # (B*H, K, d)
        return pred.view(B, H, K, d).permute(0, 2, 1, 3)

    # -- generation with a key/value cache
    def new_cache(self, batch: int, device: torch.device | str, dtype: torch.dtype = torch.float32,
                  capacity: int = 64) -> KVCache:
        """Cache holding only the BOS token at position 0."""
        cfg = self.cfg
        cache = KVCache(cfg.depth, batch, cfg.heads, cfg.dim // cfg.heads, torch.device(device), dtype,
                        capacity)
        self._append(cache, self.bos.expand(batch, -1, -1).to(dtype))
        return cache

    def reset_cache(self, cache: KVCache) -> None:
        """Empty the cache in place (buffers keep their addresses) and re-insert BOS."""
        cache.length = 0
        cache.next_position = 0
        self._append(cache, self.bos.expand(cache.batch, -1, -1).to(cache.dtype))

    def extend(self, cache: KVCache, values: Tensor, start_position: int | None = None) -> None:
        """Append clean values (B, n, d) at positions ``start_position, ...`` (default: the next ones)."""
        self._append(cache, self._clean(values).to(cache.dtype), start_position)

    def _append(self, cache: KVCache, tokens: Tensor, start_position: int | None = None) -> None:
        B, n, _ = tokens.shape
        L = cache.length
        start = cache.next_position if start_position is None else start_position
        positions = torch.arange(start, start + n, device=tokens.device)
        cache.ensure(L + n)
        cos, sin = self.rotary(positions)
        x = tokens
        if L == 0:
            mask = None
            is_causal = n > 1
        else:
            mask = torch.ones(n, L + n, dtype=torch.bool, device=tokens.device)
            mask[:, L:] = torch.ones(n, n, dtype=torch.bool, device=tokens.device).tril()
            is_causal = False
        for li, blk in enumerate(self.layers()):
            q, k, v = blk.attn.qkv_rope(blk.norm1(x), cos, sin)
            cache.k[li][:, :, L : L + n] = k
            cache.v[li][:, :, L : L + n] = v
            x = x + blk.attn.attend(q, cache.k[li][:, :, : L + n], cache.v[li][:, :, : L + n], mask, is_causal)
            x = blk.mlp_residual(x)
        cache.length = L + n
        cache.next_position = start + n

    def denoise(self, cache: KVCache, xt: Tensor, u: Tensor, position: int) -> Tensor:
        """Prediction for one noisy element per sample. xt: (B, d), u: (B,). The cache is not modified."""
        dev = xt.device
        return self.denoise_static(
            xt, u, torch.full((1,), position, device=dev, dtype=torch.long),
            torch.full((1,), cache.length, device=dev, dtype=torch.long), cache.k, cache.v,
        )

    def denoise_static(self, xt: Tensor, u: Tensor, position: Tensor, length: Tensor,
                       k_cache: list[Tensor], v_cache: list[Tensor]) -> Tensor:
        """Shape-static form of :meth:`denoise` (suitable for CUDA graphs): attends over the whole
        cache buffer with the slots ``>= length`` masked out, plus the noisy token itself, without
        writing to the cache."""
        x = self._noisy(xt[:, None], u[:, None]).to(k_cache[0].dtype)
        cos, sin = self.rotary(position)
        valid = torch.arange(k_cache[0].shape[2], device=xt.device) < length
        B = x.shape[0]
        for li, blk in enumerate(self.layers()):
            q, k, v = blk.attn.qkv_rope(blk.norm1(x), cos, sin)
            o = decode_attention(q, k_cache[li], v_cache[li], k, v, valid)
            x = x + blk.attn.out(o.transpose(1, 2).reshape(B, 1, -1))
            x = blk.mlp_residual(x)
        return self.head(self.norm_out(x[:, 0])).to(xt.dtype)
