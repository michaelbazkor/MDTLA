"""Tests comparing FixedStrideMTLA, ContentSlotMTLA, and GatedMTLA against official MTLA.py."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent / "third_party"))
from mtla_official import MultiheadTemporalLatentAttention  # noqa: E402

from boundary_gate import GatedMTLA, compression_loss  # noqa: E402
from content_slots import ContentSlotMTLA, similarity_starts  # noqa: E402
from fixed_stride import FixedStrideMTLA  # noqa: E402
from mtla_core import merge, positions, slot_index, stride_aware_mask  # noqa: E402

D, H = 512, 8
TOL = 1e-5


def load_official(ours: nn.Module, official: nn.Module) -> None:
    """Copy weights from official MTLA.py into ours (renaming hyper-net projections)."""
    rename = {
        "hypernet_down.fc_c": "hypernet.pos_proj",
        "hypernet_down.fc_p": "hypernet.content_proj",
    }
    state = {}
    for k, v in official.state_dict().items():
        for old, new in rename.items():
            if k.startswith(old):
                k = new + k[len(old) :]
                break
        state[k] = v
    missing, unexpected = ours.load_state_dict(state, strict=False)
    assert not unexpected, f"Unexpected keys: {unexpected}"
    assert not missing, f"Missing keys: {missing}"


def decode(layer: nn.Module, prompt: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
    """Incremental decoding loop: prefill prompt, then step through text tokens."""
    cache = layer.prefill(prompt)
    outs = [layer.step(text[:, i : i + 1], cache) for i in range(text.shape[1])]
    return torch.cat(outs, dim=1)


def make_layer(kind: str):
    if kind == "official":
        return FixedStrideMTLA(D, H, s_speech=2, s_text=2, close_speech=False)
    if kind == "baseline_4_1":
        return FixedStrideMTLA(D, H, s_speech=4, s_text=1, close_speech=True)
    if kind == "baseline_2_2":
        return FixedStrideMTLA(D, H, s_speech=2, s_text=2, close_speech=True)
    if kind == "content_sim":
        return ContentSlotMTLA(D, H, s_speech=2, s_text=1, rule="similarity")
    if kind == "content_rand":
        return ContentSlotMTLA(D, H, s_speech=2, s_text=1, rule="random")
    if kind == "gated":
        layer = GatedMTLA(D, H, gate_dim=64, threshold=0.5)
        # Push gate logits away from threshold so train/decode agree strictly in float32.
        nn.init.normal_(layer.gate.head.weight, std=2.0)
        return layer
    raise ValueError(kind)


@pytest.mark.parametrize("s", [2, 3])
def test_matches_official_training(s):
    torch.manual_seed(0)
    B, P, N = 2, 7, 6
    official = MultiheadTemporalLatentAttention(D, H, down_rate=s).eval()
    ours = FixedStrideMTLA(D, H, s_speech=s, s_text=s, close_speech=False).eval()
    load_official(ours, official)

    prompt, text = torch.randn(B, P, D), torch.randn(B, N, D)
    full = torch.cat([prompt, text], dim=1)
    pos = positions(P + N, prompt.device)

    with torch.no_grad():
        y_off = official(text, full, full, position=pos)
        y_ours = ours(text, prompt)
    assert (y_off - y_ours).abs().max().item() < TOL


@pytest.mark.parametrize("s", [2, 3])
def test_matches_official_decoding(s):
    torch.manual_seed(1)
    B, P, N = 2, 7, 6
    official = MultiheadTemporalLatentAttention(D, H, down_rate=s).eval()
    ours = FixedStrideMTLA(D, H, s_speech=s, s_text=s, close_speech=False).eval()
    load_official(ours, official)

    prompt, text = torch.randn(B, P, D), torch.randn(B, N, D)
    full = torch.cat([prompt, text], dim=1)
    pos = positions(P + N, prompt.device)

    with torch.no_grad():
        st = {}
        ys = [
            official(
                text[:, :1], full[:, : P + 1], full[:, : P + 1],
                position=pos[:, : P + 1], incremental_state=st,
            )
        ]
        for i in range(1, N):
            ys.append(
                official(
                    text[:, i : i + 1], text[:, i : i + 1], text[:, i : i + 1],
                    position=pos[:, P + i : P + i + 1], incremental_state=st,
                )
            )
        y_off = torch.cat(ys, dim=1)
        y_ours = decode(ours, prompt, text)
    assert (y_off - y_ours).abs().max().item() < TOL


@pytest.mark.parametrize(
    "kind", ["official", "baseline_4_1", "baseline_2_2", "content_sim", "content_rand", "gated"]
)
def test_training_equals_decoding(kind):
    torch.manual_seed(2)
    B, P, N = 3, 9, 6
    layer = make_layer(kind).eval()
    prompt, text = torch.randn(B, P, D), torch.randn(B, N, D)

    with torch.no_grad():
        if kind == "content_rand":
            torch.manual_seed(99)
        y_train = layer(text, prompt)
        if kind == "content_rand":
            torch.manual_seed(99)
        y_dec = decode(layer, prompt, text)

        if kind == "gated":
            cache = layer.prefill(prompt)
            assert cache.n_slots.unique().numel() > 1, "Expected ragged slot counts across batch"

    assert (y_train - y_dec).abs().max().item() < TOL


@pytest.mark.parametrize("kind", ["official", "baseline_4_1", "content_sim", "gated"])
def test_causal(kind):
    torch.manual_seed(3)
    B, P, N = 2, 8, 6
    layer = make_layer(kind).eval()
    prompt, text = torch.randn(B, P, D), torch.randn(B, N, D)
    text_mod = text.clone()
    text_mod[:, 3:] = torch.randn(B, N - 3, D)

    with torch.no_grad():
        if kind == "content_rand":
            torch.manual_seed(7)
        y1 = layer(text, prompt)
        if kind == "content_rand":
            torch.manual_seed(7)
        y2 = layer(text_mod, prompt)
    assert (y1[:, :3] - y2[:, :3]).abs().max().item() < TOL


def test_no_mixed_slots():
    torch.manual_seed(4)
    B, P, N = 2, 7, 6
    prompt, text = torch.randn(B, P, D), torch.randn(B, N, D)
    full = torch.cat([prompt, text], dim=1)

    for kind in ("baseline_4_1", "content_sim", "gated"):
        layer = make_layer(kind).eval()
        with torch.no_grad():
            c, _ = layer._latent(full, positions(P + N, full.device))
            ids = slot_index(layer.slot_layout(prompt, c))
        assert (ids[:, P - 1] != ids[:, P]).all(), f"{kind} mixed speech and text"

    official = make_layer("official").eval()
    with torch.no_grad():
        c, _ = official._latent(full, positions(P + N, full.device))
        ids = slot_index(official.slot_layout(prompt, c))
    assert (ids[:, P - 1] == ids[:, P]).all(), "Official s=2, P=7 should mix speech and text"


def test_content_exactly_K_slots():
    torch.manual_seed(5)
    B, P, N = 3, 25, 5
    layer = ContentSlotMTLA(D, H, s_speech=4, s_text=1, rule="similarity").eval()
    prompt, text = torch.randn(B, P, D), torch.randn(B, N, D)
    full = torch.cat([prompt, text], dim=1)
    with torch.no_grad():
        c, _ = layer._latent(full, positions(P + N, full.device))
        starts = layer.slot_layout(prompt, c)
    assert (starts[:, :P].sum(dim=1) == 7).all()  # ceil(25 / 4) == 7


def test_silence_example():
    eye = torch.eye(D)
    sil, s_, ee = eye[0], eye[1], eye[2]
    v = F.normalize(eye[2] + 0.8 * eye[3], dim=0)
    n = F.normalize(0.8 * eye[2] + eye[3], dim=0)
    x = torch.stack([sil, sil, sil, sil, s_, ee, ee, v, n]).unsqueeze(0)
    starts = similarity_starts(x, K=3).squeeze(0).int().tolist()
    assert starts == [1, 0, 0, 0, 1, 1, 0, 0, 0]


def test_gemini_worked_example():
    starts = torch.tensor([[True, False, False, True, True, False]])
    visible = (stride_aware_mask(starts)[0] == 0)
    expected = torch.tensor(
        [
            [True, False, False, False, False, False],  # q1: {c1'}
            [False, True, False, False, False, False],  # q2: {c1''}
            [False, False, True, False, False, False],  # q3: {c1}
            [False, False, True, True, False, False],   # q4: {c1, c2}
            [False, False, True, True, True, False],    # q5: {c1, c2, c3'}
            [False, False, True, True, False, True],    # q6: {c1, c2, c3}
        ]
    )
    assert torch.equal(visible, expected)

    c = torch.arange(1, 7).float().view(1, 6, 1)
    w = torch.ones(1, 6)
    got = merge(c, w, starts).squeeze()
    manual = torch.tensor([1.0, 3.0, 6.0, 4.0, 5.0, 11.0])
    assert torch.equal(got, manual)


def test_mask_matches_official_fig2c():
    T, s = 8, 2
    official = MultiheadTemporalLatentAttention(D, H, down_rate=s)
    starts = (torch.arange(T) % s == 0).unsqueeze(0)
    ours_vis = (stride_aware_mask(starts)[0] == 0)
    off_vis = (official.generate_stride_aware_causal_mask(T) == 0)
    assert torch.equal(ours_vis, off_vis)


def test_gate_gradients():
    torch.manual_seed(6)
    B, P, N = 2, 8, 6
    layer = GatedMTLA(D, H, gate_dim=64, threshold=0.5).train()
    prompt, text = torch.randn(B, P, D), torch.randn(B, N, D)

    y = layer(text, prompt)
    loss = y.pow(2).mean() + compression_loss(layer.boundary_probs, target_ratio=0.25)
    loss.backward()

    assert layer.gate.gru.weight_ih_l0.grad.abs().sum().item() > 0
    assert layer.gate.head.weight.grad.abs().sum().item() > 0
    for name, param in layer.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
