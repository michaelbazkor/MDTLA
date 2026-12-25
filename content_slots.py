"""Method B — Content-driven speech slots (main method).

Computes cosine similarity between neighbouring encoder frames at prefill and
places K - 1 cuts at the least-similar transitions, yielding exactly K speech
slots (K = ceil(P / s_speech)) with zero extra parameters or losses. Text keeps
a fixed stride, and speech never mixes with text.

Because every decoder layer sees the same encoder output, the boundaries only
need to be computed once in a full model. Assumes equal prompt length P across
the batch (no padding).
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from fixed_stride import FixedStrideMTLA


def similarity_starts(x: Tensor, K: int) -> Tensor:
    """Split x (B, P, D) into K slots by cutting at the K-1 lowest-similarity neighbours."""
    B, P, _ = x.shape
    starts = torch.zeros(B, P, dtype=torch.bool, device=x.device)
    starts[:, 0] = True
    if K > 1:
        sim = F.cosine_similarity(x[:, :-1], x[:, 1:], dim=-1)
        cuts = sim.topk(K - 1, dim=1, largest=False).indices
        starts.scatter_(1, cuts + 1, True)
    return starts


def random_starts(
    B: int,
    P: int,
    K: int,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Random K-slot partition (control: isolates similarity vs variable length)."""
    starts = torch.zeros(B, P, dtype=torch.bool, device=device)
    starts[:, 0] = True
    if K > 1:
        cuts = torch.rand(B, P - 1, device=device, generator=generator).topk(K - 1, dim=1).indices
        starts.scatter_(1, cuts + 1, True)
    return starts


class ContentSlotMTLA(FixedStrideMTLA):
    """MTLA with fixed-budget content-based speech slots and fixed text stride."""

    def __init__(
        self,
        *args,
        s_speech: int = 4,
        s_text: int = 1,
        rule: str = "similarity",
        **kwargs,
    ):
        kwargs["close_speech"] = True
        super().__init__(*args, s_speech=s_speech, s_text=s_text, **kwargs)
        if rule not in ("similarity", "random"):
            raise ValueError(f"Unknown rule: {rule!r} (expected 'similarity' or 'random')")
        self.rule = rule

    def slot_layout(self, prompt: Tensor, c: Tensor) -> Tensor:
        B, P, _ = prompt.shape
        starts = super().slot_layout(prompt, c).clone()
        K = min(math.ceil(P / self.s_speech), P)
        if self.rule == "similarity":
            starts[:, :P] = similarity_starts(prompt, K)
        else:
            starts[:, :P] = random_starts(B, P, K, device=prompt.device)
        return starts
