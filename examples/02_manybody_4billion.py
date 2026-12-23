"""
Example 02: Breaking the Combinatorial Many-Body Rank Wall (2^8 -> 2^32 = 4.3 Billion Macrostates!).

Trains a 2-body BBGKY Coupled-Simplex Master Equation (CoupledSimplex1D, order=2, m=24)
ONLY on K=8 coupled ferromagnetic double-wells (J=0.35), then zero-shot extrapolates
with ZERO fine-tuning to:
  - K=16 (65,536 macrostates)
  - K=32 (4,294,967,296 macrostates!)
under unseen 2-stage and 3-stage non-equilibrium annealing protocols.
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dpsa import CoupledSimplex1D

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
J_COUPLE = 0.35


def step_chain(x, h, T, dt=0.005):
    grad = 4.0 * x * (x * x - 1.0) - h - J_COUPLE * (torch.roll(x, 1, -1) + torch.roll(x, -1, -1))
    return (x - grad * dt + torch.randn_like(x) * torch.sqrt(2.0 * T * dt)).clamp(-3.0, 3.0)


@torch.no_grad()
def simulate_chain(x0, stages, dt=0.005):
    x = x0.clone()
    for (hv, Tv, tau) in stages:
        steps = max(1, int(round(tau / dt)))
        adt = tau / steps
        ht = torch.full((x.shape[0], 1), float(hv), device=x.device)
        Tt = torch.full((x.shape[0], 1), float(Tv), device=x.device)
        for _ in range(steps):
            x = step_chain(x, ht, Tt, dt=adt)
    return x


@torch.no_grad()
def generate_k8_data(K=8, G=320, M=256):
    h_g = torch.rand(G, 1, device=device) * 1.4 - 0.7
    T_g = torch.rand(G, 1, device=device) * 0.55 + 0.18
    k_g = torch.randint(1, 25, (G,), device=device)
    tau_g = (k_g.float() * 0.05).unsqueeze(-1)
    N = G * M
    x0 = torch.zeros(N, K, device=device)
    n1, n2 = int(0.4 * N), int(0.3 * N)
    x0[:n1] = (torch.randint(0, 2, (n1, K), device=device).float() * 2 - 1) + 0.35 * torch.randn(n1, K, device=device)
    base = (torch.randint(0, 2, (n2, 1), device=device).float() * 2 - 1).repeat(1, K)
    half = K // 2
    for i in range(0, n2, 2):
        base[i] = torch.roll(torch.cat([torch.ones(half, device=device), -torch.ones(K - half, device=device)]), i % K)
    x0[n1:n1 + n2] = base + 0.35 * torch.randn(n2, K, device=device)
    x0[n1 + n2:] = torch.randn(N - n1 - n2, K, device=device) * 0.8
    x0 = x0[torch.randperm(N, device=device)]

    hm, Tm, km = h_g.repeat_interleave(M, 0), T_g.repeat_interleave(M, 0), k_g.repeat_interleave(M, 0)
    x, y = x0.clone(), torch.zeros_like(x0)
    for k in range(1, 25):
        for _ in range(10):
            x = step_chain(x, hm, Tm)
        hit = (km == k)
        if hit.any():
            y[hit] = x[hit]
    return x0, y, torch.cat([hm, Tm], -1), tau_g.repeat_interleave(M, 0)


def main():
    print(f"Generating K=8 coupled ferromagnetic double-well dataset on {device}...")
    x_all, y_all, u_all, tau_all = generate_k8_data()
    N = x_all.shape[0]

    model = CoupledSimplex1D(ctrl_dim=2, order=2, m=24, hidden=112).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    t0 = time.time()
    for step in range(1, 2501):
        idx = torch.randint(0, N, (256,), device=device)
        loss = model.loss(x_all[idx], y_all[idx], u_all[idx], tau_all[idx])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if step % 500 == 0:
            print(f"  step {step:4d}/2500 | Local-Pair NCE = {loss.item():.4f} | {time.time()-t0:.1f}s")

    y_ref = y_all[:40000]
    model.calibrate(y_ref)
    with torch.no_grad():
        psi_p = model.encode_psi(y_ref, batch_mean=False).reshape(-1, 24)
        y0 = y_ref.reshape(-1)
        y1 = torch.roll(y_ref, -1, -1).reshape(-1)
        w_right = ((y0 > 0.0).float().unsqueeze(-1) * psi_p).mean(0)
        w_corr = ((y0 * y1).unsqueeze(-1) * psi_p).mean(0)
        w_def = (((y0 * y1) < 0.0).float().unsqueeze(-1) * psi_p).mean(0)

        tests = [
            ("K=8  In-Size (2^8 = 256 states)",        [1, 1, 1, -1, -1, -1, 1, -1], [(0.20, 0.55, 0.6), (0.45, 0.22, 0.8)]),
            ("K=16 ZERO-SHOT (2^16 = 65k states)",     [1, 1, 1, 1, -1, -1, -1, -1, 1, -1, 1, 1, -1, -1, 1, -1], [(0.15, 0.60, 0.7), (0.40, 0.22, 0.9)]),
            ("K=32 ZERO-SHOT (2^32 = 4.3B states!)",   [1]*8 + [-1]*8 + [1, -1]*4 + [0.0]*8, [(0.0, 0.50, 0.6), (0.50, 0.25, 0.8), (-0.20, 0.20, 0.7)]),
        ]
        print("\n=== Zero-Shot Size Extrapolation (Trained ONLY on K=8) ===")
        for label, init_v, stages in tests:
            x0_1 = torch.tensor([init_v], device=device, dtype=torch.float32)
            x_mc = simulate_chain(x0_1.repeat(10000, 1), stages)
            x_mc_n = torch.roll(x_mc, -1, -1)
            gt_r = (x_mc > 0.0).float().mean(0)
            gt_c = (x_mc * x_mc_n).mean(0)
            gt_d = ((x_mc * x_mc_n) < 0.0).float().mean(0)

            st = model.propagate_protocol(x0_1, [([h, T], tau) for h, T, tau in stages])[0]
            print(f"  {label:<40} | SiteMAE={((st @ w_right) - gt_r).abs().mean():.4f} | "
                  f"CorrMAE={((st @ w_corr) - gt_c).abs().mean():.4f} | DefectMAE={((st @ w_def) - gt_d).abs().mean():.4f}")


if __name__ == "__main__":
    main()
