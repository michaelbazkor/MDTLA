"""Fixed-stride MTLA: official uniform stride and modality-aware baseline.

- Official MTLA: FixedStrideMTLA(s_speech=s, s_text=s, close_speech=False)
  Applies one stride over [prompt ; text]; slots may mix speech and text.
- Baseline:      FixedStrideMTLA(s_speech=4, s_text=1, close_speech=True)
  Uses separate strides per modality and closes the last speech slot at the boundary.
"""

import torch
from torch import Tensor

from mtla_core import MTLACache, MTLACore


class FixedStrideMTLA(MTLACore):
    """MTLA with fixed temporal compression strides for speech and text."""

    def __init__(
        self,
        *args,
        s_speech: int = 4,
        s_text: int = 1,
        close_speech: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.s_speech = s_speech
        self.s_text = s_text
        self.close_speech = close_speech

    def slot_layout(self, prompt: Tensor, c: Tensor) -> Tensor:
        B, T = c.shape[:2]
        P = prompt.shape[1]
        t = torch.arange(T, device=c.device)
        if not self.close_speech:
            starts = t % self.s_speech == 0
        else:
            starts = torch.where(t < P, t % self.s_speech == 0, (t - P) % self.s_text == 0)
        return starts.unsqueeze(0).expand(B, T)

    def opens_slot(self, c: Tensor, cache: MTLACache) -> Tensor:
        t, P = cache.length, cache.prompt_len
        if not self.close_speech:
            rule = t % self.s_speech == 0
        else:
            rule = (t - P) % self.s_text == 0
        return torch.full((c.shape[0],), rule, dtype=torch.bool, device=c.device)
