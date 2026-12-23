"""
Train 3D Coupled-Simplex Master Equation (CoupledSimplex3D) on L=16 PYGAMD DPD trajectories
and evaluate zero-shot on unseen multi-stage annealing protocols & L=24 (41,470 beads!).
"""

import os
import sys
import glob
import json
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from dpsa import CoupledSimplex3D

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_cell_tensor(phi_np, sb_np, bs_np):
    T, G2, _, _ = phi_np.shape
    G = G2 // 2
    phi = phi_np.astype(np.float32).reshape(T, G, 2, G, 2, G, 2).transpose(0, 1, 3, 5, 2, 4, 6).reshape(T, G, G, G, 8)
    return np.concatenate([phi, sb_np.astype(np.float32)[..., None], bs_np.astype(np.float32)[..., None]], axis=-1)


def cell_observables(c):
    p8 = c[..., :8].reshape(*c.shape[:-1], 2, 2, 2)
    seg = (p8 ** 2).mean((-3, -2, -1))
    grad = ((p8[..., 1:, :, :] - p8[..., :1, :, :]).abs().mean((-3, -2, -1)) +
            (p8[..., :, 1:, :] - p8[..., :, :1, :]).abs().mean((-3, -2, -1)) +
            (p8[..., :, :, 1:] - p8[..., :, :, :1]).abs().mean((-3, -2, -1))) / 3.0
    return {
        "Segregation <phi^2>": seg,
        "Interface |grad phi|": grad,
        "MD BondStretch <r^2>": c[..., 9],
        "MD BondAlign S_bond": c[..., 8],
    }


def norm_in(x, stats):
    sm, ss, bm, bs = stats
    out = x.clone()
    out[..., 8] = (out[..., 8] - sm) / ss
    out[..., 9] = (out[..., 9] - bm) / bs
    return out


def alpha_ctrl(a):
    return (a - 42.5) / 17.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data_3d_dpd")
    parser.add_argument("--out_dir", type=str, default="./results_3d_dpd")
    parser.add_argument("--steps", type=int, default=4000)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tr_files = sorted(glob.glob(os.path.join(args.data_dir, "train_L16_*.npz")))
    tr_cells, tr_alphas = [], []
    for f in tr_files:
        d = np.load(f)
        tr_cells.append(build_cell_tensor(d["phi"], d["s_bond"], d["b_stretch"]))
        tr_alphas.append(float(d["alpha"]))
    tr_cells = torch.from_numpy(np.stack(tr_cells, 0))
    tr_alphas = torch.tensor(tr_alphas, dtype=torch.float32)
    stats = (tr_cells[..., 8].mean().item(), tr_cells[..., 8].std().item() + 1e-6,
             tr_cells[..., 9].mean().item(), tr_cells[..., 9].std().item() + 1e-6)

    M_DIM = 64
    model = CoupledSimplex3D(in_dim=10, ctrl_dim=1, m=M_DIM, hidden=160).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    lags = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]
    N_tr, T_tr = tr_cells.shape[0], tr_cells.shape[1]

    t0 = time.time()
    for step in range(1, args.steps + 1):
        B = 32
        ti = np.random.randint(0, N_tr, B)
        kl = np.random.choice(lags, B)
        t_s = np.array([np.random.randint(0, T_tr - k) for k in kl])
        xb = norm_in(torch.stack([tr_cells[ti[i], t_s[i]] for i in range(B)]).to(device), stats)
        yb = norm_in(torch.stack([tr_cells[ti[i], t_s[i] + kl[i]] for i in range(B)]).to(device), stats)
        sh = tuple(int(v) for v in np.random.randint(0, 8, 3))
        xb, yb = torch.roll(xb, sh, (1, 2, 3)), torch.roll(yb, sh, (1, 2, 3))
        if np.random.rand() < 0.5:
            xb[..., :8] = -xb[..., :8]; yb[..., :8] = -yb[..., :8]
        ub = alpha_ctrl(tr_alphas[ti].unsqueeze(-1).to(device))
        tb = torch.tensor(kl / 10.0, dtype=torch.float32, device=device).unsqueeze(-1)

        loss = model.loss(xb, yb, ub, tb, n_subcells=32)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        if step % 500 == 0:
            print(f"[3D-Coupled-DPSA] step {step}/{args.steps} | NCE={loss.item():.4f} | {time.time()-t0:.1f}s")

    ref_raw = tr_cells[:, ::4].reshape(-1, 8, 8, 8, 10)
    ref_norm = norm_in(ref_raw, stats)
    model.calibrate([ref_norm[i:i + 64] for i in range(0, ref_norm.shape[0], 64)])

    obs_names = ["Segregation <phi^2>", "Interface |grad phi|", "MD BondStretch <r^2>", "MD BondAlign S_bond"]
    w_dual = {k: torch.zeros(M_DIM, device=device) for k in obs_names}
    total_c = 0
    with torch.no_grad():
        for i in range(0, ref_raw.shape[0], 64):
            yr, yn = ref_raw[i:i + 64].to(device), ref_norm[i:i + 64].to(device)
            oc = cell_observables(yr)
            psi = model.encode_psi(yn, batch_mean=False).reshape(-1, M_DIM)
            for k in obs_names:
                w_dual[k] += (oc[k].reshape(-1, 1) * psi).sum(0)
            total_c += psi.shape[0]
        for k in obs_names:
            w_dual[k] /= float(total_c)

    # Evaluate zero-shot on L=16 & L=24 unseen multi-stage protocols
    for pat, tag in [("test_L16_*.npz", "L16"), ("test_L24_*.npz", "L24")]:
        groups = {}
        for f in sorted(glob.glob(os.path.join(args.data_dir, pat))):
            d = np.load(f)
            k = f"{tag}_{d['protocol']}"
            groups.setdefault(k, {"c": [], "st": d["stages"].tolist()})["c"].append(
                torch.from_numpy(build_cell_tensor(d["phi"], d["s_bond"], d["b_stretch"])))
        for k, g in sorted(groups.items()):
            cells = torch.stack(g["c"], 0)
            x0 = norm_in(cells[:, 0], stats).to(device)
            with torch.no_grad():
                p = model.encode_phi(x0)
                traj = [p]
                for av, ns in g["st"]:
                    u = alpha_ctrl(torch.full((x0.shape[0], 1), float(av), device=device))
                    dt_s = torch.full((x0.shape[0], 1), 0.10, device=device)
                    for _ in range(int(round(ns / 500))):
                        p = model.substep(p, u, dt_s)
                        traj.append(p)
                gt_seg = cell_observables(cells)["Segregation <phi^2>"].mean((0, 2, 3, 4)).numpy()
                dp_seg = np.array([(pt @ w_dual["Segregation <phi^2>"]).mean().item() for pt in traj])[:len(gt_seg)]
                print(f"  {k:<26} | Zero-Shot Segregation MAE = {np.mean(np.abs(dp_seg - gt_seg)):.4f}")


if __name__ == "__main__":
    main()
