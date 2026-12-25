"""Shared core for MTLA and its dynamic-compression variants.

Implements Multi-head Temporal Latent Attention (Deng & Woodland, NeurIPS 2025)
using the paper's decoder-only prompt+text layout, with three small hooks so
subclasses only define how KV-cache slot boundaries are chosen:
  - slot_layout(prompt, c) -> starts (B, T) bool
  - opens_slot(c, cache)   -> (B,) bool
  - relax(kv, mask, c, w)  -> (kv, mask)   [optional; used by the STE gate]
"""

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

NEG_INF = -1e9  # same masking value as the official MTLA.py


def positions(length: int, device: torch.device) -> Tensor:
    """Float position indices [0, 1, ..., length-1] of shape (1, length)."""
    return torch.arange(length, device=device).float().unsqueeze(0)


def rotary(x: Tensor, pos: Tensor) -> Tensor:
    """Apply RoPE to queries (B, T, H, d_R) or keys (B, T, d_R)."""
    d = x.shape[-1]
    freqs = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=x.device).float() / d))
    angles = pos.unsqueeze(-1) * freqs  # (B|1, T, d_R/2)
    rot = torch.polar(torch.ones_like(angles), angles)
    if x.dim() == 4:
        rot = rot.unsqueeze(2)  # broadcast over heads
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * rot).flatten(-2).to(x.dtype)


def sinusoidal(idx: Tensor, d: int) -> Tensor:
    """Sinusoidal positional embedding pe_j for arbitrary slot indices (B, T)."""
    div = torch.exp(
        torch.arange(0, d, 2, device=idx.device, dtype=torch.float)
        * (-math.log(10000.0) / d)
    )
    angles = idx.float().unsqueeze(-1) * div
    return torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(-2)


def slot_index(starts: Tensor) -> Tensor:
    """0-based slot index j(i) for each position from boolean slot starts."""
    return starts.long().cumsum(dim=1) - 1


def merge(c: Tensor, w: Tensor, starts: Tensor) -> Tensor:
    """Partial and completed slot sums C' (Eq. 14) via running sum.

    Equivalent to multiplying by the official masked T x T weight matrix, using
    O(T) memory instead of O(T^2). Note: float32 cumsum subtraction can lose
    precision on very long sequences.
    """
    B, T, r = c.shape
    run = F.pad(torch.cumsum(w.unsqueeze(-1) * c, dim=1), (0, 0, 1, 0))  # (B, T+1, r)
    idx = torch.arange(T, device=c.device).expand(B, T)
    slot_start = torch.cummax(torch.where(starts, idx, torch.zeros_like(idx)), dim=1).values
    before = run.gather(1, slot_start.unsqueeze(-1).expand(-1, -1, r))
    return run[:, 1:] - before


def stride_aware_mask(starts: Tensor) -> Tensor:
    """Boundary-aware causal mask (Sec. 4.2 generalised to variable slots).

    Position m attends to n iff n == m (its own slot as computed so far) or
    n < m and slot n is closed (is_last[n], i.e. the next token opens a slot).
    """
    B, T = starts.shape
    is_last = torch.cat([starts[:, 1:], starts.new_ones(B, 1)], dim=1)
    idx = torch.arange(T, device=starts.device)
    past = (idx[None, :] < idx[:, None]).unsqueeze(0)
    eye = torch.eye(T, dtype=torch.bool, device=starts.device).unsqueeze(0)
    visible = (past & is_last[:, None, :]) | eye
    return starts.new_zeros(B, T, T, dtype=torch.float).masked_fill(~visible, NEG_INF)


class HyperNetwork(nn.Module):
    """Per-token merge weight w_i (Eq. 13/16).

    Note: paper Eq. 13 writes element-wise multiplication, but the official code
    takes a dot product (torch.bmm) to produce one scalar weight per token.
    """

    def __init__(self, latent_dim: int, low_rank: int = 4):
        super().__init__()
        hidden = latent_dim // low_rank
        self.pos_proj = nn.Linear(latent_dim, hidden)      # official: fc_c
        self.content_proj = nn.Linear(latent_dim, hidden)  # official: fc_p

    def forward(self, c: Tensor, slot: Tensor) -> Tensor:
        pe = sinusoidal(slot, c.shape[-1]).to(c.dtype)
        return torch.sigmoid((self.pos_proj(pe) * self.content_proj(c)).sum(dim=-1))


@dataclass
class MTLACache:
    """Incremental KV cache holding compressed slots (may be ragged across batch)."""

    kv: Tensor
    k_pe: Tensor
    n_slots: Tensor
    length: int
    prompt_len: int
    gate_state: Optional[Tensor] = None


class MTLACore(nn.Module):
    """Shared MTLA projections, absorbed attention, parallel forward, and decoding."""

    def __init__(
        self,
        embed_dim: int = 512,
        num_heads: int = 8,
        kv_lora_rank: int = 256,
        qk_nope_head_dim: int = 64,
        qk_rope_head_dim: int = 32,
        v_head_dim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.dropout = dropout
        head_dim = qk_nope_head_dim + qk_rope_head_dim

        # Parameter names match the official MTLA.py so weights load directly.
        self.wq = nn.Linear(embed_dim, num_heads * head_dim, bias=False)
        self.wkv_a = nn.Linear(embed_dim, kv_lora_rank + qk_rope_head_dim, bias=False)
        self.kv_norm = nn.LayerNorm(kv_lora_rank)
        self.wkv_b = nn.Linear(
            kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim), bias=False
        )
        self.wo = nn.Linear(num_heads * v_head_dim, embed_dim, bias=False)
        self.hypernet = HyperNetwork(kv_lora_rank)

        # Matches official code (sqrt(64 + 32) = sqrt(96)), not paper Eq. 17's sqrt(64).
        self.scale = head_dim ** -0.5

    def _absorbed(self):
        """Split W_KV up-projection into absorbed W_K and W_V matrices (Eq. 12)."""
        w = self.wkv_b.weight.view(
            self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        return w[:, : self.qk_nope_head_dim], w[:, self.qk_nope_head_dim :]

    def _latent(self, x: Tensor, pos: Tensor):
        """Low-rank latent c_i (Eq. 8) and rotated decoupled RoPE key k_i^R."""
        c, k_pe = self.wkv_a(x).split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        return self.kv_norm(c), rotary(k_pe, pos)

    def _queries(self, x: Tensor, pos: Tensor):
        """Queries with W_K absorbed (Eq. 12) and rotated decoupled RoPE queries."""
        B, T, _ = x.shape
        w_k, _ = self._absorbed()
        q = self.wq(x).view(B, T, self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim)
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_lat = torch.einsum("bthd,hdc->bthc", q_nope, w_k)
        return q_lat, rotary(q_pe, pos)

    def _attend(self, q_lat: Tensor, q_pe: Tensor, kv: Tensor, k_pe: Tensor, mask: Tensor) -> Tensor:
        """Attention directly in latent space with decoupled RoPE (Eq. 17)."""
        _, w_v = self._absorbed()
        scores = (
            torch.einsum("bshc,btc->bsht", q_lat, kv)
            + torch.einsum("bshr,btr->bsht", q_pe, k_pe)
        ) * self.scale
        attn = F.softmax(scores + mask[:, :, None, :].to(scores.dtype), dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)
        out = torch.einsum("bsht,btc->bshc", attn, kv)
        out = torch.einsum("bshc,hdc->bshd", out, w_v)
        return self.wo(out.flatten(2))

    # --- Hooks overridden by each compression method ---

    def slot_layout(self, prompt: Tensor, c: Tensor) -> Tensor:
        """Return boolean (B, T) tensor marking where each slot begins (starts[:, 0] True)."""
        raise NotImplementedError

    def opens_slot(self, c: Tensor, cache: MTLACache) -> Tensor:
        """Return boolean (B,) tensor: does the token at cache.length open a new slot?"""
        raise NotImplementedError

    def relax(self, kv: Tensor, mask: Tensor, c: Tensor, w: Tensor):
        """Optional training-time gradient surrogate (identity by default)."""
        return kv, mask

    # --- Training and incremental inference ---

    def forward(self, text: Tensor, prompt: Tensor) -> Tensor:
        """Parallel training forward: text queries attend over [prompt ; text]."""
        P = prompt.shape[1]
        x = torch.cat([prompt, text], dim=1)
        pos = positions(x.shape[1], x.device)
        c, k_pe = self._latent(x, pos)
        q_lat, q_pe = self._queries(text, pos[:, P:])

        starts = self.slot_layout(prompt, c)
        w = self.hypernet(c, slot_index(starts))
        kv = merge(c, w, starts)
        mask = stride_aware_mask(starts)
        kv, mask = self.relax(kv, mask, c, w)
        return self._attend(q_lat, q_pe, kv, k_pe, mask[:, P:])

    @torch.no_grad()
    def prefill(self, prompt: Tensor) -> MTLACache:
        """Compress the known prompt into its initial KV cache before decoding."""
        B, P, _ = prompt.shape
        c, k_pe = self._latent(prompt, positions(P, prompt.device))
        starts = self.slot_layout(prompt, c)
        w = self.hypernet(c, slot_index(starts))
        kv = merge(c, w, starts)

        # Keep the last token of every slot (including a still-open final slot).
        keep = torch.cat([starts[:, 1:], starts.new_ones(B, 1)], dim=1)
        kv_slots = pad_sequence([kv[b, keep[b]] for b in range(B)], batch_first=True)
        k_pe_slots = pad_sequence([k_pe[b, keep[b]] for b in range(B)], batch_first=True)
        return MTLACache(
            kv=kv_slots,
            k_pe=k_pe_slots,
            n_slots=keep.sum(dim=1),
            length=P,
            prompt_len=P,
        )

    @torch.no_grad()
    def step(self, token: Tensor, cache: MTLACache) -> Tensor:
        """Single-token incremental decoding step (Sec. 4.1 & Sec. 4.3)."""
        B = token.shape[0]
        pos = torch.tensor([[cache.length]], device=token.device, dtype=torch.float)
        c, k_pe = self._latent(token, pos)
        q_lat, q_pe = self._queries(token, pos)

        opens = self.opens_slot(c, cache)
        cache.n_slots = cache.n_slots + opens.long()
        if cache.n_slots.max() > cache.kv.shape[1]:
            cache.kv = F.pad(cache.kv, (0, 0, 0, 1))
            cache.k_pe = F.pad(cache.k_pe, (0, 0, 0, 1))

        j = cache.n_slots - 1
        rows = torch.arange(B, device=token.device)
        w = self.hypernet(c, j.unsqueeze(1))  # (B, 1)

        # Fresh slots are zero-initialized, so one scatter-add covers append and merge.
        cache.kv[rows, j] += w * c[:, 0]
        cache.k_pe[rows, j] = k_pe[:, 0]  # RoPE key is overwritten, never summed (Sec. 4.3)
        cache.length += 1

        slot_ids = torch.arange(cache.kv.shape[1], device=token.device).unsqueeze(0)
        empty = (slot_ids >= cache.n_slots.unsqueeze(1)).unsqueeze(1)
        mask = torch.zeros(B, 1, cache.kv.shape[1], device=token.device, dtype=c.dtype)
        mask = mask.masked_fill(empty, NEG_INF)
        return self._attend(q_lat, q_pe, cache.kv, cache.k_pe, mask)
