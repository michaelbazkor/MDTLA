# Dynamic MTLA

Clean, presentation-ready implementations of two dynamic temporal compression
extensions to **Multi-head Temporal Latent Attention** (MTLA; Deng & Woodland,
NeurIPS 2025, [D-Keqi/mtla](https://github.com/D-Keqi/mtla)), built on one shared
core and verified numerically against the unmodified official `MTLA.py`.

## Files

| File | Role |
|---|---|
| `mtla_core.py` | Shared projections, absorbed attention (Eq. 12/17), running-sum `merge` (Eq. 14), `stride_aware_mask`, `prefill`, `step`, and `HyperNetwork`. |
| `fixed_stride.py` | Official uniform stride (`close_speech=False`) and modality-aware baseline (`s_speech=4, s_text=1, close_speech=True`). |
| `content_slots.py` | **Method B (main method):** fixed-budget speech slots via cosine similarity between neighbouring encoder frames, plus a `random` control. |
| `boundary_gate.py` | **Method A:** per-layer causal GRU boundary gate trained with a straight-through estimator (STE) and a compression-budget loss. |
| `demo.py` | Short printed walkthrough for slides (silence example, cache table, train == decode check, one STE step). |
| `test_dynamic_mtla.py` | Pytest suite verifying equivalence with the official code and both methods. |
| `third_party/mtla_official.py` | Unmodified copy of `mtla/MTLA.py` at commit `498b1d3` (Apache-2.0, see `third_party/LICENSE`). |

## Run

```bash
cd dynamic-mtla
python -m pytest -q test_dynamic_mtla.py
python demo.py
```

Requires only `torch` and `pytest` (no `transformers` needed).

## Method A vs. Method B

| Aspect | Method A: GRU boundary gate (STE) | Method B: Content-driven speech slots |
|---|---|---|
| Boundary rule | Learned causal GRU per layer over speech & text | Cut at the `K - 1` lowest-similarity encoder transitions; text uses fixed stride |
| Extra params / losses | ~62k params/layer + budget loss (`λ, ρ, τ`) | None |
| Cache size | Variable per utterance (controlled only on average) | Exactly `K = ceil(P / s_speech)` speech slots + text |
| Train = inference | Exact forward (STE gives approximate gradients) | Exact trivially (prompt is known before decoding) |
| Main risk | Gate training instability (collapse or open-all) | Contextualised encoder frames may flatten silence similarity |
| Compute needed | GPU realistically | Runs on CPU / Colab |

**Recommendation:** Use **Method B** as the main method (most likely to succeed
cleanly with a fixed budget and no extra optimisation). Use **fixed modality stride**
(`s_speech=4, s_text=1`) as the baseline for both methods, plus `rule="random"` at
the same `K` as a control. Between A and B, **B is the baseline A must beat** at
the same average cache size.

## Paper-to-code mapping

| Paper | Code |
|---|---|
| Eq. 8 — low-rank latent `c_i` | `MTLACore._latent` |
| Eq. 12 — absorbed `W_K`, `W_V` | `MTLACore._absorbed`, `MTLACore._queries` |
| Eq. 13 / 16 — merge weights `w_i` | `HyperNetwork.forward` |
| Eq. 14 — slot sums `C'` | `merge` (running sum instead of `T x T` matmul) |
| Sec. 4.2 — stride-aware mask | `stride_aware_mask` (`is_last` = `starts` shifted left) |
| Sec. 4.1 — incremental cache update | `MTLACore.prefill`, `MTLACore.step` |
| Eq. 17 — attention with decoupled RoPE | `MTLACore._attend` |

Naming follows `modality_mtla.py` (`slot_layout`, `stride_aware_mask`, `_latent`,
`_queries`, `_attend`, `prefill`, `step`); `starts` is `is_last` shifted by one.

## Notes on differences from the paper / omissions

- **Hyper-network multiplication:** Paper Eq. 13 writes element-wise multiplication,
  while the official code uses a dot product (`torch.bmm`) yielding one scalar weight
  per token. This code matches the official code.
- **Attention scale:** Matches the official code (`sqrt(64 + 32) = sqrt(96)`), not
  paper Eq. 17's `sqrt(64)`.
- **Omitted for presentation clarity:** FlashAttention CUDA path, `q_lora_rank > 0`,
  key-padding masks, beam reordering, and multi-layer weight sharing.
- **Attribution:** `third_party/mtla_official.py` is unmodified from
  https://github.com/D-Keqi/mtla (Apache-2.0, Keqi Deng & Philip C. Woodland).
