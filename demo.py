"""Short presentation demo for dynamic MTLA compression methods."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from boundary_gate import GatedMTLA, compression_loss
from content_slots import ContentSlotMTLA, similarity_starts
from fixed_stride import FixedStrideMTLA
from mtla_core import positions

D, H = 512, 8


def format_cuts(labels, starts) -> str:
    parts = []
    for i, (lbl, is_start) in enumerate(zip(labels, starts)):
        if i > 0 and is_start:
            parts.append("|")
        parts.append(lbl)
    return " ".join(parts)


def demo_silence_example():
    print("=== 1. Silence example (9 frames, 3 slots) ===")
    labels = ["sil", "sil", "sil", "sil", "s", "e", "e", "v", "n"]
    eye = torch.eye(D)
    sil, s_, ee = eye[0], eye[1], eye[2]
    v = F.normalize(eye[2] + 0.8 * eye[3], dim=0)
    n = F.normalize(0.8 * eye[2] + eye[3], dim=0)
    x = torch.stack([sil, sil, sil, sil, s_, ee, ee, v, n]).unsqueeze(0)

    sims = F.cosine_similarity(x[:, :-1], x[:, 1:], dim=-1)[0]
    sim_str = "  ".join(
        f"{labels[i]}-{labels[i+1]}:{sims[i]:.2f}" for i in range(len(sims))
    )
    fixed = (torch.arange(len(labels)) % 3 == 0).tolist()
    content = similarity_starts(x, K=3)[0].tolist()

    print(f"Neighbour cosine sims : {sim_str}")
    print(f"Fixed s=3             : {format_cuts(labels, fixed)}")
    print(f"Content K=3 (Method B): {format_cuts(labels, content)}")
    print()


def demo_cache_table():
    print("=== 2. KV-cache slot count (P=250 speech frames, N=40 text tokens) ===")
    torch.manual_seed(0)
    P, N = 250, 40
    prompt, text = torch.randn(1, P, D), torch.randn(1, N, D)
    full = torch.cat([prompt, text], dim=1)
    pos = positions(P + N, full.device)

    def count_slots(layer):
        with torch.no_grad():
            c, _ = layer._latent(full, pos)
            starts = layer.slot_layout(prompt, c)[0]
        return int(starts[:P].sum()), int(starts[P:].sum()), int(starts.sum())

    official = FixedStrideMTLA(D, H, s_speech=4, s_text=4, close_speech=False).eval()
    baseline = FixedStrideMTLA(D, H, s_speech=4, s_text=1, close_speech=True).eval()
    content_63 = ContentSlotMTLA(D, H, s_speech=4, s_text=1, rule="similarity").eval()
    gated = GatedMTLA(D, H, gate_dim=64, threshold=0.5).eval()

    _, _, off_total = count_slots(official)
    b_sp, b_tx, b_tot = count_slots(baseline)
    c63_sp, c63_tx, c63_tot = count_slots(content_63)
    c33_sp = int(similarity_starts(prompt, K=33)[0].sum())
    g_sp, g_tx, g_tot = count_slots(gated)

    print(f"{'Method':<34} {'Speech':>6} {'Text':>6} {'Total':>6}")
    print("-" * 56)
    print(f"{'MLA (no temporal compression)':<34} {P:>6} {N:>6} {P + N:>6}")
    print(f"{'MTLA s=4 (official, mixed slot)':<34} {'-':>6} {'-':>6} {off_total:>6}")
    print(f"{'Baseline (s_speech=4, s_text=1)':<34} {b_sp:>6} {b_tx:>6} {b_tot:>6}")
    print(f"{'Method B: Content K=63':<34} {c63_sp:>6} {c63_tx:>6} {c63_tot:>6}")
    print(f"{'Method B: Content K=33':<34} {c33_sp:>6} {N:>6} {c33_sp + N:>6}")
    print(f"{'Method A: Gated (untrained)':<34} {g_sp:>6} {g_tx:>6} {g_tot:>6}")
    print()


def demo_train_equals_decode():
    print("=== 3. Parallel training == incremental decoding (max |diff|) ===")
    torch.manual_seed(1)
    B, P, N = 3, 9, 6
    prompt, text = torch.randn(B, P, D), torch.randn(B, N, D)

    gated = GatedMTLA(D, H, gate_dim=64, threshold=0.5).eval()
    nn.init.normal_(gated.gate.head.weight, std=2.0)

    models = [
        ("Official (s=2, mixed)", FixedStrideMTLA(D, H, s_speech=2, s_text=2, close_speech=False).eval()),
        ("Baseline (4, 1)", FixedStrideMTLA(D, H, s_speech=4, s_text=1, close_speech=True).eval()),
        ("Method B (similarity)", ContentSlotMTLA(D, H, s_speech=2, s_text=1, rule="similarity").eval()),
        ("Method A (GRU gate)", gated),
    ]
    with torch.no_grad():
        for name, layer in models:
            y_tr = layer(text, prompt)
            cache = layer.prefill(prompt)
            y_dec = torch.cat([layer.step(text[:, i : i + 1], cache) for i in range(N)], dim=1)
            diff = (y_tr - y_dec).abs().max().item()
            print(f"{name:<24} max diff = {diff:.2e}")
    print()


def demo_gate_step():
    print("=== 4. One STE training step on Method A (GRU gate) ===")
    torch.manual_seed(2)
    B, P, N = 2, 12, 6
    layer = GatedMTLA(D, H, gate_dim=64, threshold=0.5).train()
    opt = torch.optim.SGD(layer.parameters(), lr=1e-2)
    prompt, text = torch.randn(B, P, D), torch.randn(B, N, D)

    y = layer(text, prompt)
    rate_before = layer.boundary_probs.mean().item()
    loss = y.pow(2).mean() + compression_loss(layer.boundary_probs, target_ratio=0.25)
    opt.zero_grad()
    loss.backward()
    grad_norm = layer.gate.gru.weight_ih_l0.grad.norm().item()
    opt.step()

    with torch.no_grad():
        layer(text, prompt)
        rate_after = layer.boundary_probs.mean().item()
    print(f"loss = {loss.item():.4f} | gate GRU grad norm = {grad_norm:.4e}")
    print(f"avg open-slot prob p: {rate_before:.4f} -> {rate_after:.4f} (target 0.25)")


if __name__ == "__main__":
    demo_silence_example()
    demo_cache_table()
    demo_train_equals_decode()
    demo_gate_step()
