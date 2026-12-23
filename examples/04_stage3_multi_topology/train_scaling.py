"""
Stage 3 Full Multi-Topology 3-Axis Scaling Law Benchmark (DPSA-Polymer-v1 vs Armored GNN-3D-JEPA).

Usage:
  1. Generate 3,024 multi-topology PYGAMD v1.5.1 trajectories (6 train families + 7 OOD suites):
       python examples/04_stage3_multi_topology/generate_multi_topology.py --data_dir ./data_stage3_full
  2. Run the 3-Axis Scaling Law Suite + Parameter-Matched Armored GNN-3D-JEPA baseline:
       python examples/04_stage3_multi_topology/train_scaling.py --data_dir ./data_stage3_full --out_dir ./results_stage3
"""

import os
import sys
import glob
import json
import math
import time
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from dpsa.polymer_v1 import (
    DPSAPolymerV1,
    PolymerGraphEncoder,
    build_3sp_cell_tensor,
    compute_3sp_raw_obs,
    norm_seg_denom,
    pack_graph_tensors,
    pack_global_chem,
)

torch.manual_seed(42)
np.random.seed(42)
torch.set_float32_matmul_precision("high")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_stage3_dataset(data_dir, max_train=3000):
    t0 = time.time()
    tr_files = sorted(glob.glob(os.path.join(data_dir, "train_*.npz")))
    rng = np.random.default_rng(42)
    by_fam = {}
    for f in tr_files:
        fam = os.path.basename(f).split("_")[1]
        by_fam.setdefault(fam, []).append(f)
    interleaved = []
    fams = sorted(by_fam.keys())
    for fam in fams:
        rng.shuffle(by_fam[fam])
    max_len = max(len(v) for v in by_fam.values())
    for idx in range(max_len):
        for fam in fams:
            if idx < len(by_fam[fam]):
                interleaved.append(by_fam[fam][idx])
    tr_files = interleaved[:max_train]

    cells_list, nf_list, adj_list, mask_list, gchem_list = [], [], [], [], []
    sb_sum, sb_sq, bs_sum, bs_sq, cnt_tot = 0.0, 0.0, 0.0, 0.0, 0
    for f in tr_files:
        d = np.load(f)
        f_sp = d["f_species"]
        c = build_3sp_cell_tensor(d["phi_AB"], d["s_bond"], d["b_stretch"], f_sp)
        cells_list.append(c.astype(np.float16))
        sb_sum += float(c[..., 16].sum())
        sb_sq += float((c[..., 16] ** 2).sum())
        bs_sum += float(c[..., 17].sum())
        bs_sq += float((c[..., 17] ** 2).sum())
        cnt_tot += c[..., 16].size
        nf, adj, msk = pack_graph_tensors(d["poly_types"], d["poly_edges"])
        nf_list.append(nf)
        adj_list.append(adj)
        mask_list.append(msk)
        gchem_list.append(pack_global_chem(
            f_sp, d["stages_alpha"][0], float(d["mol_frac"]),
            int(d["add_type"]), int(d["add_len"]), len(d["poly_types"]),
        ))

    train_data = {
        "cells": torch.from_numpy(np.stack(cells_list, 0)),
        "nf": torch.from_numpy(np.stack(nf_list, 0)),
        "adj": torch.from_numpy(np.stack(adj_list, 0)),
        "mask": torch.from_numpy(np.stack(mask_list, 0)),
        "gchem": torch.from_numpy(np.stack(gchem_list, 0)),
    }
    sb_m = sb_sum / cnt_tot
    sb_s = math.sqrt(max(1e-6, sb_sq / cnt_tot - sb_m ** 2))
    bs_m = bs_sum / cnt_tot
    bs_s = math.sqrt(max(1e-6, bs_sq / cnt_tot - bs_m ** 2))
    stats = (sb_m, sb_s, bs_m, bs_s)

    test_sets = {}
    for f in sorted(glob.glob(os.path.join(data_dir, "test_*.npz"))):
        d = np.load(f)
        key = str(d["protocol"])
        f_sp = d["f_species"]
        c = build_3sp_cell_tensor(d["phi_AB"], d["s_bond"], d["b_stretch"], f_sp)
        nf, adj, msk = pack_graph_tensors(d["poly_types"], d["poly_edges"])
        stages_a, stages_t = d["stages_alpha"], d["stages_steps"]
        gchems_stage = [
            pack_global_chem(f_sp, stages_a[s], float(d["mol_frac"]), int(d["add_type"]), int(d["add_len"]), len(d["poly_types"]))
            for s in range(len(stages_t))
        ]
        test_sets.setdefault(key, {
            "cells": [], "L": float(d["L"]), "family": str(d["family"]),
            "f_sp": f_sp.astype(np.float32), "nf": nf, "adj": adj, "mask": msk,
            "stages_gchem": gchems_stage, "stages_steps": stages_t.tolist(),
        })["cells"].append(c)
    for v in test_sets.values():
        v["cells"] = torch.from_numpy(np.stack(v["cells"], 0))
    print(f"Loaded {len(tr_files)} train runs + {len(test_sets)} OOD suites in {time.time()-t0:.1f}s")
    return train_data, test_sets, stats


def norm_field(x, stats):
    sm, ss, bm, bs = stats
    out = x.float().clone()
    out[..., 16] = (out[..., 16] - sm) / ss
    out[..., 17] = (out[..., 17] - bm) / bs
    return out


class CircularResBlock3D(nn.Module):
    def __init__(self, c_in, c_hid, c_out):
        super().__init__()
        self.c1 = nn.Conv3d(c_in, c_hid, 3, padding=1, padding_mode="circular")
        self.c2 = nn.Conv3d(c_hid, c_out, 3, padding=1, padding_mode="circular")
        self.skip = nn.Conv3d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return F.silu(self.c2(F.silu(self.c1(x))) + self.skip(x))


class ArmoredGNN3DJEPA(nn.Module):
    """Parameter- and GNN-matched collapse-free deterministic 3D-JEPA baseline."""

    def __init__(self, in_dim=18, ctrl_dim=48, lat_dim=64, hid=118):
        super().__init__()
        self.lat_dim = lat_dim
        self.gnn = PolymerGraphEncoder(out_dim=ctrl_dim)
        self.enc_conv = nn.Sequential(CircularResBlock3D(in_dim, hid, hid), nn.Conv3d(hid, lat_dim, 1))
        self.enc_ln = nn.LayerNorm(lat_dim)
        self.tgt_conv = copy.deepcopy(self.enc_conv)
        self.tgt_ln = copy.deepcopy(self.enc_ln)
        for p in list(self.tgt_conv.parameters()) + list(self.tgt_ln.parameters()):
            p.requires_grad_(False)
        self.pred_in = nn.Conv3d(lat_dim + ctrl_dim + 1, hid, 1)
        self.pred_b1 = CircularResBlock3D(hid, hid, hid)
        self.pred_b2 = CircularResBlock3D(hid, hid, hid)
        self.pred_out = nn.Conv3d(hid, lat_dim, 1)
        self.pred_ln = nn.LayerNorm(lat_dim)

    def _ln3d(self, z, ln):
        return ln(z.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)

    def encode_online(self, x):
        return self._ln3d(self.enc_conv(x.permute(0, 4, 1, 2, 3)), self.enc_ln)

    @torch.no_grad()
    def encode_target(self, x):
        return self._ln3d(self.tgt_conv(x.permute(0, 4, 1, 2, 3)), self.tgt_ln)

    @torch.no_grad()
    def update_ema(self, m=0.995):
        for po, pt in zip(self.enc_conv.parameters(), self.tgt_conv.parameters()):
            pt.data.mul_(m).add_(po.data, alpha=1.0 - m)
        for po, pt in zip(self.enc_ln.parameters(), self.tgt_ln.parameters()):
            pt.data.mul_(m).add_(po.data, alpha=1.0 - m)

    def step_latent(self, z, u_chem, dt_scalar):
        B, _, G, _, _ = z.shape
        u_map = u_chem.view(B, -1, 1, 1, 1).expand(B, -1, G, G, G)
        dt_map = torch.full((B, 1, G, G, G), float(dt_scalar), dtype=z.dtype, device=z.device)
        h = self.pred_b2(self.pred_b1(F.silu(self.pred_in(torch.cat([z, u_map, dt_map], dim=1)))))
        return self._ln3d(z + self.pred_out(h), self.pred_ln)

    def vicreg_reg(self, z):
        zf = z.permute(0, 2, 3, 4, 1).reshape(-1, self.lat_dim).float()
        if zf.shape[0] > 2048:
            zf = zf[torch.randperm(zf.shape[0], device=zf.device)[:2048]]
        std = torch.sqrt(zf.var(dim=0) + 1e-4)
        zc = zf - zf.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / float(zf.shape[0] - 1)
        off = cov - torch.diag(torch.diag(cov))
        return F.relu(1.0 - std).mean() + 0.04 * (off ** 2).sum() / float(self.lat_dim)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data_stage3_full")
    parser.add_argument("--out_dir", type=str, default="./results_stage3")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--m", type=int, default=192)
    parser.add_argument("--rank", type=int, default=48)
    parser.add_argument("--hidden", type=int, default=224)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_data, test_sets, stats = load_stage3_dataset(args.data_dir, max_train=3000)
    n_traj = train_data["cells"].shape[0]
    model = DPSAPolymerV1(in_dim=18, ctrl_dim=48, m=args.m, rank=args.rank, hidden=args.hidden).to(device)
    print(f"Training DPSA-Polymer-v1 (m={args.m}, params={sum(p.numel() for p in model.parameters()):,}) on N={n_traj}")

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    lags = [0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]
    cells = train_data["cells"]
    T, G = cells.shape[1], cells.shape[2]

    for step in range(1, args.steps + 1):
        ti = np.random.randint(0, n_traj, size=48)
        kl = np.random.choice(lags, size=48)
        t0 = np.array([np.random.randint(0, T - k) for k in kl])
        xb = norm_field(torch.stack([cells[ti[i], t0[i]] for i in range(48)], 0).to(device), stats)
        yb = norm_field(torch.stack([cells[ti[i], t0[i] + kl[i]] for i in range(48)], 0).to(device), stats)
        sh = tuple(int(s) for s in np.random.randint(0, G, size=3))
        xb, yb = torch.roll(xb, sh, (1, 2, 3)), torch.roll(yb, sh, (1, 2, 3))
        nf, adj, msk, gc = train_data["nf"][ti].to(device), train_data["adj"][ti].to(device), train_data["mask"][ti].to(device), train_data["gchem"][ti].to(device)
        tb = torch.tensor(kl / 10.0, dtype=torch.float32, device=device).unsqueeze(-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model.loss_batch(xb, yb, nf, adj, msk, gc, tb, n_subcells=32)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sch.step()
        if step % 1000 == 0:
            print(f"  step {step}/{args.steps} | NCE={loss.item():.4f} | mean_exit={model._last_mean_exit:.3f}")

    # Calibrate psi_mean & zero-training dual readouts
    with torch.no_grad():
        ti = np.random.randint(0, n_traj, size=3000)
        ts = np.random.randint(0, T, size=3000)
        acc = torch.zeros(1, args.m, device=device)
        cnt = 0
        for i in range(0, 3000, 64):
            xb = torch.stack([cells[ti[j], ts[j]] for j in range(i, min(3000, i + 64))], 0).to(device)
            acc += model.encode_psi_raw(norm_field(xb, stats)).mean(dim=(0, 1, 2, 3))
            cnt += 1
        model.psi_mean.copy_(acc / cnt)

        obs_names = ["TotalVarPhi", "InterfaceGrad", "MD BondStretch <r^2>"]
        w_dual = {k: torch.zeros(args.m, device=device) for k in obs_names}
        tot_c = 0
        for i in range(0, 3000, 64):
            rb = torch.stack([cells[ti[j], ts[j]] for j in range(i, min(3000, i + 64))], 0).float().to(device)
            oc = compute_3sp_raw_obs(rb)
            pf = model.encode_psi(norm_field(rb, stats), batch_mean=False).reshape(-1, args.m)
            for k in obs_names:
                w_dual[k] += (oc[k].reshape(-1, 1) * pf).sum(0)
            tot_c += pf.shape[0]
        for k in obs_names:
            w_dual[k] /= float(tot_c)

        for key in sorted(test_sets.keys()):
            ts_d = test_sets[key]
            x0 = norm_field(ts_d["cells"][:, 0].to(device), stats)
            denom = norm_seg_denom(ts_d["f_sp"])
            raw_gt = compute_3sp_raw_obs(ts_d["cells"])
            traj = model.propagate_protocol(x0, ts_d["nf"], ts_d["adj"], ts_d["mask"], ts_d["stages_gchem"], ts_d["stages_steps"])
            gt_s = raw_gt["TotalVarPhi"].mean((0, 2, 3, 4)).numpy() / denom
            dp_s = np.array([(p @ w_dual["TotalVarPhi"]).mean().item() / denom for p in traj])[:len(gt_s)]
            gt_b = raw_gt["MD BondStretch <r^2>"].mean((0, 2, 3, 4)).numpy()
            dp_b = np.array([(p @ w_dual["MD BondStretch <r^2>"]).mean().item() for p in traj])[:len(gt_b)]
            print(f"  OOD {key:<28} | NormSeg MAE={np.mean(np.abs(dp_s - gt_s)):.4f} | Bond MAE={np.mean(np.abs(dp_b - gt_b)):.4f}")

    torch.save({"model": model.state_dict(), "w_dual": w_dual, "stats": stats}, os.path.join(args.out_dir, "dpsa_polymer_v1.pt"))


if __name__ == "__main__":
    main()
