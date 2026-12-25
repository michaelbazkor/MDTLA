"""Method A — Fine-grained causal GRU boundary gate with straight-through estimator.

Each layer learns a lightweight causal GRU that scores every incoming latent c_i
with a boundary probability p_i. The forward pass uses exact hard boundaries
(so parallel training matches incremental decoding), while the backward pass
propagates gradients through the continuous relaxation of S and M.

Usage:
    y = layer(text, prompt)
    loss = task_loss + lam * compression_loss(layer.boundary_probs, target_ratio=1/s)
"""

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from mtla_core import MTLACache, MTLACore, positions


def straight_through(hard: Tensor, soft: Tensor) -> Tensor:
    """Forward: exactly `hard`. Backward: gradient of `soft`."""
    return hard + (soft - soft.detach())


def soft_masks(p: Tensor, eps: float = 1e-6):
    """Continuous relaxation of segment mask S and causal attention bias M."""
    B, T = p.shape
    idx = torch.arange(T, device=p.device)
    causal = (idx[None, :] <= idx[:, None]).unsqueeze(0)
    past = (idx[None, :] < idx[:, None]).unsqueeze(0)

    log_stay = torch.log(1.0 - p + eps).cumsum(dim=1)
    # Mask with -inf before exp so upper-triangular entries are 0 without overflow.
    log_S = (log_stay[:, :, None] - log_stay[:, None, :]).masked_fill(~causal, float("-inf"))
    S = log_S.exp()

    p_next = torch.cat([p[:, 1:], p.new_ones(B, 1)], dim=1)
    M = torch.log(p_next + eps).unsqueeze(1) * past.to(p.dtype)
    return S, M


class BoundaryGate(nn.Module):
    """Causal GRU boundary scorer: p_i = sigmoid(u^T GRU(c_i, h_{i-1}) + b)."""

    def __init__(self, latent_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.gru = nn.GRU(latent_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, c: Tensor, h: Optional[Tensor] = None):
        out, h = self.gru(c, h)
        p = torch.sigmoid(self.head(out)).squeeze(-1)  # (B, T)
        return p, h


def compression_loss(p: Tensor, target_ratio: float = 0.5) -> Tensor:
    """MSE pushing each utterance's average slot-opening rate toward target_ratio."""
    return ((p.mean(dim=1) - target_ratio) ** 2).mean()


class GatedMTLA(MTLACore):
    """MTLA with a per-layer causal GRU boundary gate (STE training)."""

    def __init__(self, *args, gate_dim: int = 64, threshold: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.threshold = threshold
        self.gate = BoundaryGate(self.kv_lora_rank, gate_dim)
        self.boundary_probs: Optional[Tensor] = None

    def slot_layout(self, prompt: Tensor, c: Tensor) -> Tensor:
        B, P = prompt.shape[:2]
        T = c.shape[1]
        p, _ = self.gate(c)
        self.boundary_probs = p

        forced = torch.zeros(B, T, dtype=torch.bool, device=c.device)
        forced[:, 0] = True
        if T > P:
            forced[:, P] = True  # never mix speech and text
        self._p_soft = torch.where(forced, torch.ones_like(p), p)
        return (p > self.threshold) | forced

    def relax(self, kv: Tensor, mask: Tensor, c: Tensor, w: Tensor):
        S, M = soft_masks(self._p_soft)
        # Detach w and c so their gradients still come only from the exact hard path.
        kv_soft = (S * w.detach().unsqueeze(1)) @ c.detach()
        return straight_through(kv, kv_soft), straight_through(mask, M)

    def opens_slot(self, c: Tensor, cache: MTLACache) -> Tensor:
        p, cache.gate_state = self.gate(c, cache.gate_state)
        opens = p[:, 0] > self.threshold
        if cache.length == cache.prompt_len:
            return torch.ones_like(opens)
        return opens

    @torch.no_grad()
    def prefill(self, prompt: Tensor) -> MTLACache:
        cache = super().prefill(prompt)
        c, _ = self._latent(prompt, positions(prompt.shape[1], prompt.device))
        _, cache.gate_state = self.gate(c)
        return cache
