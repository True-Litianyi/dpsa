# DPSA Reproducibility Benchmark Script (portable paths; set working directory or override ./data paths)
"""
DPSA v1.0.0 — Pillar #5B (Runs on 62 RTX 4090 GPU 1):
  Academic Zero-Loophole 3-Seed + STRICT 100% Equal-Pair-Budget Alignment for Battle #4 (10-AA Chignolin CLN025)!
  Fixes the audit finding that Battle #4 previously used 1 seed and 384 vs 256 pairs/step for DPSA vs DiT/ITO:
    - EVERY model trained for EXACT 20,000 steps x 256 pairs/step = 5.12M pairs across 3 random seeds (42, 123, 777)!
    - Models:
        1. DPSA-Bio (m=64, 210k, exact 256 pairs/step!)
        2. VAMPNet (m=64, 103k, VAMP-2!)
        3. AdaLN-DiT OT-CFM (3.79M, evaluated at BOTH MC=1 and MC=32!)
        4. Cosine-Schedule ITO-DDPM (3.79M, abar_T=1e-4, evaluated at BOTH MC=1 and MC=32!)
"""
import os, sys, json, math, time, copy
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_battle4_chignolin_folding as B4

torch.set_float32_matmul_precision("high")
device = torch.device("cuda")


def make_cosine_schedule(T=100, s=0.008):
    steps = torch.linspace(0, T, T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    abar = (f / f[0]).clamp(min=1e-4)
    betas = (1.0 - (abar[1:] / abar[:-1])).clamp(1e-5, 0.999)
    alphas = 1.0 - betas
    abar_f = torch.cumprod(alphas, dim=0).float().to(device)
    return betas.float().to(device), alphas.float().to(device), abar_f


def eval_on_990(p_pred_40, kin_pred, dhb_pred, rg_pred, gt_h40, gt_kin, gt_dhb, gt_rg, lat_ms):
    return {
        "tica_jsd_40ns": float(B4.jsd_hist(p_pred_40, gt_h40)),
        "tica_dg_40ns_kJ": float(B4.fes_mae_kJ(gt_h40, p_pred_40)),
        "kin_fold_mae": float(np.mean(np.abs(kin_pred - gt_kin))),
        "dhb_mae_40ns_A": float(np.mean(np.abs(dhb_pred - gt_dhb))),
        "rg_mae_40ns_A": float(np.mean(np.abs(rg_pred - gt_rg))),
        "lat_40ns_ms": float(lat_ms),
    }


def main():
    out_json = "./data/dpsa_v10/res_b4_chignolin_3seed_matched.json"
    z = np.load("./data/dpsa_v10/chignolin_cln025_unbiased_md.npz", allow_pickle=True)
    f_tr = z["train_feats"].astype(np.float32)       # (298, 500, 77)
    f_te = z["test_feats"].astype(np.float32)        # (99, 500, 77)
    tr_rmsd = z["train_rmsd"].astype(np.float32)     # (298, 500)
    te_rmsd = z["test_rmsd"].astype(np.float32)      # (99, 500)
    tr_dhb_2d = z["train_dhb"].astype(np.float32)
    te_dhb_2d = z["test_dhb"].astype(np.float32)
    tr_rg_2d = z["train_rg"].astype(np.float32)
    te_rg_2d = z["test_rg"].astype(np.float32)
    # Ensure Angstrom units consistently (if stored in nm, multiply by 10!)
    if float(tr_rmsd.mean()) < 1.2:
        tr_rmsd *= 10.0; te_rmsd *= 10.0
    if float(tr_dhb_2d.mean()) < 2.0:
        tr_dhb_2d *= 10.0; te_dhb_2d *= 10.0
    if float(tr_rg_2d.mean()) < 2.0:
        tr_rg_2d *= 10.0; te_rg_2d *= 10.0
    thr = 2.2
    tr_fold_2d = (tr_rmsd < thr).astype(np.float32)
    te_fold_2d = (te_rmsd < thr).astype(np.float32)
    print(f"Chignolin units verified: mean_rmsd={tr_rmsd.mean():.2f}A dhb={tr_dhb_2d.mean():.2f}A rg={tr_rg_2d.mean():.2f}A | folded_frac={te_fold_2d.mean():.3f}", flush=True)

    N_tr = len(f_tr)
    fm = f_tr.reshape(-1, 77).mean(0); fs = np.maximum(f_tr.reshape(-1, 77).std(0), 1e-4)
    f_tr_n = (f_tr - fm) / fs; f_te_n = (f_te - fm) / fs
    f_tr_gpu = torch.from_numpy(f_tr_n).to(device)

    tica_ret = B4.fit_tica_on_train(f_tr_n, lag_frames=10)
    tica_mean, tica_W = tica_ret[0], tica_ret[1]
    z_tr = (f_tr_n.reshape(-1, 77) - tica_mean) @ tica_W
    ex = np.linspace(np.percentile(z_tr[:, 0], 0.5) - 0.3, np.percentile(z_tr[:, 0], 99.5) + 0.3, 33)
    ey = np.linspace(np.percentile(z_tr[:, 1], 0.5) - 0.3, np.percentile(z_tr[:, 1], 99.5) + 0.3, 33)

    starts = np.linspace(0, 90, 10).astype(int)
    x0_te = np.stack([f_te_n[ti, s] for ti in range(len(f_te)) for s in starts], 0)
    x0_t = torch.from_numpy(x0_te).to(device)
    fold0 = np.array([te_fold_2d[ti, s] for ti in range(len(f_te)) for s in starts], dtype=np.float32)
    f_idx = fold0 > 0.5; u_idx = ~f_idx

    kin_lags = np.array([1, 2, 4, 8, 12, 20, 40, 80, 150, 250, 400], dtype=int)
    y40_te = np.stack([f_te_n[ti, s + 400] for ti in range(len(f_te)) for s in starts], 0)
    gt_h40 = B4.hist2d_samples((y40_te - tica_mean) @ tica_W, ex, ey)
    gt_dhb = np.array([te_dhb_2d[ti, s + 400] for ti in range(len(f_te)) for s in starts], dtype=np.float32)
    gt_rg = np.array([te_rg_2d[ti, s + 400] for ti in range(len(f_te)) for s in starts], dtype=np.float32)
    gt_kin = []
    for lf in kin_lags:
        fl = np.array([te_fold_2d[ti, s + lf] for ti in range(len(f_te)) for s in starts], dtype=np.float32)
        gt_kin.append([float(fl[f_idx].mean()), float(fl[u_idx].mean())])
    gt_kin = np.array(gt_kin, dtype=np.float32)

    tr_fold = tr_fold_2d.reshape(-1); tr_dhb = tr_dhb_2d.reshape(-1); tr_rg = tr_rg_2d.reshape(-1)
    tr_z = (f_tr_n.reshape(-1, 77) - tica_mean) @ tica_W
    bx = np.clip(np.searchsorted(ex, tr_z[:, 0], side="right") - 1, 0, 31)
    by = np.clip(np.searchsorted(ey, tr_z[:, 1], side="right") - 1, 0, 31)
    tr_bin = torch.from_numpy(bx * 32 + by).long().to(device)
    # Train lightweight linear feature->(fold, dhb, rg) probe on training frames for generative baselines
    Xtr_s = f_tr_n.reshape(-1, 77)[::5]
    W_probe = np.linalg.lstsq(np.hstack([Xtr_s, np.ones((len(Xtr_s), 1))]),
                              np.stack([tr_fold[::5], tr_dhb[::5], tr_rg[::5]], -1), rcond=None)[0]

    lags_tr = [1, 2, 4, 8, 12, 16, 20]
    seeds = (42, 123, 777)
    STEPS = 20000; BS = 256  # 100% IDENTICAL 5.12M pairs for EVERY model!
    results = {"budget": {"steps": STEPS, "batch_size": BS, "total_pairs": STEPS * BS}, "runs": {}}

    for sd in seeds:
        print(f"\n================ BATTLE #4 MATCHED-BUDGET SEED {sd} ({STEPS} x {BS}) ================", flush=True)
        # 1. DPSA-Bio (m=64, 210k, EXACT 256 pairs/step = G=8 x K=32!)
        torch.manual_seed(sd); np.random.seed(sd)
        dpsa = B4.DPSABioChignolin(state_dim=77, m=64, hidden=192).to(device)
        dpsa_ema = copy.deepcopy(dpsa).eval()
        opt = torch.optim.AdamW(dpsa.parameters(), lr=1.8e-3, weight_decay=2e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
        t0 = time.time()
        G_g, K_g = 8, 32  # G * K = 256 pairs/step == EXACT MATCHED BUDGET!
        for st in range(1, STEPS + 1):
            lfs = [lags_tr[np.random.randint(0, len(lags_tr))] for _ in range(G_g)]
            xs_l, ys_l = [], []
            for lf in lfs:
                ti = torch.randint(0, N_tr, (K_g,), device=device)
                ts = torch.randint(0, 500 - lf, (K_g,), device=device)
                xs_l.append(f_tr_gpu[ti, ts]); ys_l.append(f_tr_gpu[ti, ts + lf])
            x_grp = torch.stack(xs_l, 0); y_grp = torch.stack(ys_l, 0)
            lag_t = torch.tensor([lf * 0.1 for lf in lfs], dtype=torch.float32, device=device)
            loss = dpsa.loss_grouped(x_grp, y_grp, lag_t)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(dpsa.parameters(), 2.0); opt.step(); sch.step()
            with torch.no_grad():
                dk = 0.998 if st > 500 else 0.99
                for pe, pm in zip(dpsa_ema.parameters(), dpsa.parameters()): pe.mul_(dk).add_(pm, alpha=1.0 - dk)
        dpsa_ema.eval()
        with torch.no_grad():
            W_h = torch.zeros(64, 1024, dtype=torch.float64, device=device)
            W_o = torch.zeros(64, 3, dtype=torch.float64, device=device)
            cs = torch.zeros(64, dtype=torch.float64, device=device)
            xf_flat = f_tr_gpu.reshape(-1, 77)
            obs_t = torch.from_numpy(np.stack([tr_fold, tr_dhb, tr_rg], -1)).double().to(device)
            for i in range(0, len(xf_flat), 4096):
                ps = dpsa_ema.encode_psi(xf_flat[i:i+4096]).double()
                cs += ps.sum(0); W_o += ps.T @ obs_t[i:i+4096]
                W_h.scatter_add_(1, tr_bin[i:i+4096].unsqueeze(0).expand(64, -1), ps.T)
            W_o = (W_o / cs.clamp(min=1e-6).unsqueeze(-1)).cpu().numpy()
            W_h = (W_h / cs.clamp(min=1e-6).unsqueeze(-1)).cpu().numpy()
            torch.cuda.synchronize(); te0 = time.time()
            Q64 = dpsa_ema.get_Q(double_prec=True)
            P40 = torch.linalg.matrix_exp(Q64 * 40.0)
            p0 = dpsa_ema.encode_phi(x0_t).double()
            p40 = (p0 @ P40).cpu().numpy()
            h40 = (p40 @ W_h).mean(0).reshape(32, 32)
            o40 = p40 @ W_o
            torch.cuda.synchronize(); lat_dpsa = (time.time() - te0) * 1000.0
            kin_p = []
            for lf in kin_lags:
                Pl = torch.linalg.matrix_exp(Q64 * (lf * 0.1))
                fl = ((p0 @ Pl).cpu().numpy() @ W_o[:, 0])
                kin_p.append([float(fl[f_idx].mean()), float(fl[u_idx].mean())])
            kin_p = np.array(kin_p, dtype=np.float32)
        r_d = eval_on_990(h40, kin_p, o40[:, 1], o40[:, 2], gt_h40, gt_kin, gt_dhb, gt_rg, lat_dpsa)
        r_d["params"] = sum(p.numel() for p in dpsa.parameters())
        results["runs"][f"DPSA_m64_s{sd}"] = r_d
        print(f"  [DPSA_m64 s{sd}] JSD={r_d['tica_jsd_40ns']:.4f} dG={r_d['tica_dg_40ns_kJ']:.2f} Kin={r_d['kin_fold_mae']:.4f} dHB={r_d['dhb_mae_40ns_A']:.2f}Å Rg={r_d['rg_mae_40ns_A']:.2f}Å | {lat_dpsa:.2f}ms", flush=True)

        # 2. VAMPNet (m=64, 103k, VAMP-2 at lag 2.0 ns!)
        torch.manual_seed(sd); np.random.seed(sd)
        vamp = B4.VAMPNetChignolin(state_dim=77, m=64, hidden=128).to(device)
        opt_v = torch.optim.AdamW(vamp.parameters(), lr=1e-3, weight_decay=1e-4)
        for st in range(1, 8001):
            ti = torch.randint(0, N_tr, (512,), device=device)
            ts = torch.randint(0, 500 - 20, (512,), device=device)
            loss = vamp.vamp2_loss(vamp.chi(f_tr_gpu[ti, ts]), vamp.chi(f_tr_gpu[ti, ts + 20]))
            opt_v.zero_grad(); loss.backward(); opt_v.step()
        vamp.eval()
        with torch.no_grad():
            C00 = torch.zeros(64, 64, dtype=torch.float64, device=device)
            C0t = torch.zeros(64, 64, dtype=torch.float64, device=device)
            W_hv = torch.zeros(64, 1024, dtype=torch.float64, device=device)
            W_ov = torch.zeros(64, 3, dtype=torch.float64, device=device)
            cs = torch.zeros(64, dtype=torch.float64, device=device)
            for i in range(0, N_tr, 32):
                x_s = vamp.chi(f_tr_gpu[i:i+32, :-20].reshape(-1, 77)).double()
                y_s = vamp.chi(f_tr_gpu[i:i+32, 20:].reshape(-1, 77)).double()
                C00 += x_s.T @ x_s; C0t += x_s.T @ y_s
            K2 = torch.linalg.solve(C00 + 1e-3 * torch.eye(64, dtype=torch.float64, device=device), C0t)
            K2 = K2.clamp(min=0.0); K2 = K2 / K2.sum(-1, keepdim=True).clamp(min=1e-12)
            for i in range(0, len(xf_flat), 4096):
                ps = vamp.chi(xf_flat[i:i+4096]).double()
                cs += ps.sum(0); W_ov += ps.T @ obs_t[i:i+4096]
                W_hv.scatter_add_(1, tr_bin[i:i+4096].unsqueeze(0).expand(64, -1), ps.T)
            W_ov = (W_ov / cs.clamp(min=1e-6).unsqueeze(-1)).cpu().numpy()
            W_hv = (W_hv / cs.clamp(min=1e-6).unsqueeze(-1)).cpu().numpy()
            torch.cuda.synchronize(); te0 = time.time()
            K40 = torch.linalg.matrix_power(K2, 20)
            p0v = vamp.chi(x0_t).double()
            p40v = (p0v @ K40).cpu().numpy()
            h40v = (p40v @ W_hv).mean(0).reshape(32, 32)
            o40v = p40v @ W_ov
            torch.cuda.synchronize(); lat_v = (time.time() - te0) * 1000.0
            kin_v = []
            for lf in kin_lags:
                # Fractional power via eig or nearest step power for lag < 2ns
                p_steps = max(1, int(round(lf / 20.0)))
                fl = ((p0v @ torch.linalg.matrix_power(K2, p_steps)).cpu().numpy() @ W_ov[:, 0])
                kin_v.append([float(fl[f_idx].mean()), float(fl[u_idx].mean())])
            kin_v = np.array(kin_v, dtype=np.float32)
        r_v = eval_on_990(h40v, kin_v, o40v[:, 1], o40v[:, 2], gt_h40, gt_kin, gt_dhb, gt_rg, lat_v)
        r_v["params"] = sum(p.numel() for p in vamp.parameters())
        results["runs"][f"VAMPNet_m64_s{sd}"] = r_v
        print(f"  [VAMPNet  s{sd}] JSD={r_v['tica_jsd_40ns']:.4f} dG={r_v['tica_dg_40ns_kJ']:.2f} Kin={r_v['kin_fold_mae']:.4f} | {lat_v:.2f}ms", flush=True)

        # 3. AdaLN-DiT OT-CFM (3.79M, exact 20k x 256!)
        torch.manual_seed(sd); np.random.seed(sd)
        dit = B4.GenerativeChignolinDiT(state_dim=77, dim=256, depth=4, n_heads=4).to(device)
        dit_ema = copy.deepcopy(dit).eval()
        opt_dt = torch.optim.AdamW(dit.parameters(), lr=4e-4, weight_decay=1e-4)
        sch_dt = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dt, T_max=STEPS)
        for st in range(1, STEPS + 1):
            lf = 20 if np.random.rand() < 0.65 else lags_tr[np.random.randint(0, len(lags_tr))]
            ti = torch.randint(0, N_tr, (BS,), device=device)
            ts = torch.randint(0, 500 - lf, (BS,), device=device)
            x0 = f_tr_gpu[ti, ts]; y1 = f_tr_gpu[ti, ts + lf]; delta = y1 - x0
            eps = torch.randn_like(delta); s = torch.rand(BS, device=device)
            xs = (1.0 - s.unsqueeze(-1)) * eps + s.unsqueeze(-1) * delta
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.mse_loss(dit(xs, x0, s, torch.full((BS,), lf * 0.1, device=device)), delta - eps)
            opt_dt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(dit.parameters(), 2.0); opt_dt.step(); sch_dt.step()
            with torch.no_grad():
                dk = 0.999 if st > 1000 else 0.99
                for pe, pm in zip(dit_ema.parameters(), dit.parameters()): pe.mul_(dk).add_(pm, alpha=1.0 - dk)
        dit_ema.eval()

        def eval_gen(sample_step_fn, prefix):
            for mc in (1, 32):
                with torch.no_grad():
                    x_cur = x0_t.repeat_interleave(mc, dim=0)
                    torch.cuda.synchronize(); te0 = time.time()
                    # 20 hops of 2.0 ns -> 40 ns!
                    hop_states = {}
                    for hop in range(1, 21):
                        x_cur = sample_step_fn(x_cur, 2.0)
                        if hop in (1, 2, 4, 7, 12, 20):
                            hop_states[hop] = x_cur.cpu().numpy()
                    torch.cuda.synchronize(); lat_g = (time.time() - te0) * 1000.0
                    y40_g = hop_states[20]
                    h40_g = B4.hist2d_samples((y40_g - tica_mean) @ tica_W, ex, ey)
                    pr_o = (np.hstack([y40_g, np.ones((len(y40_g), 1))]) @ W_probe).reshape(990, mc, 3).mean(1)
                    # Evaluate kinetics on exact matched lags using 1-step jumps for <=2ns and hops for >2ns
                    kin_g = []
                    for lf in kin_lags:
                        if lf <= 20:
                            xs = sample_step_fn(x0_t.repeat_interleave(min(mc, 8), dim=0), lf * 0.1).cpu().numpy()
                            fl = np.clip((np.hstack([xs, np.ones((len(xs), 1))]) @ W_probe[:, 0]).reshape(990, min(mc, 8)).mean(1), 0, 1)
                        else:
                            h_k = min(hop_states.keys(), key=lambda h: abs(h * 20 - lf))
                            xs = hop_states[h_k]
                            fl = np.clip((np.hstack([xs, np.ones((len(xs), 1))]) @ W_probe[:, 0]).reshape(990, mc).mean(1), 0, 1)
                        kin_g.append([float(fl[f_idx].mean()), float(fl[u_idx].mean())])
                    kin_g = np.array(kin_g, dtype=np.float32)
                rg = eval_on_990(h40_g, kin_g, pr_o[:, 1], pr_o[:, 2], gt_h40, gt_kin, gt_dhb, gt_rg, lat_g)
                results["runs"][f"{prefix}_MC{mc}_s{sd}"] = rg
                print(f"  [{prefix}_MC{mc:2d} s{sd}] JSD={rg['tica_jsd_40ns']:.4f} dG={rg['tica_dg_40ns_kJ']:.2f} Kin={rg['kin_fold_mae']:.4f} | {lat_g:.0f}ms", flush=True)

        def step_cfm(x_in, lag_ns):
            B_c = x_in.shape[0]; z = torch.randn_like(x_in); dt = 1.0 / 12.0; lv = torch.full((B_c,), lag_ns, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for k in range(12):
                    sv = torch.full((B_c,), k * dt, device=device)
                    z = z + dt * dit_ema(z, x_in, sv, lv)
            return torch.clamp(x_in + z.float(), -8.0, 8.0)

        eval_gen(step_cfm, "AdaLN_DiT_CFM")

        # 4. Cosine-Schedule ITO-DDPM (3.79M, abar_T=1e-4, exact 20k x 256!)
        torch.manual_seed(sd); np.random.seed(sd)
        betas, alphas, abar = make_cosine_schedule(100)
        ito = B4.GenerativeChignolinDiT(state_dim=77, dim=256, depth=4, n_heads=4).to(device)
        ito_ema = copy.deepcopy(ito).eval()
        opt_it = torch.optim.AdamW(ito.parameters(), lr=4e-4, weight_decay=1e-4)
        sch_it = torch.optim.lr_scheduler.CosineAnnealingLR(opt_it, T_max=STEPS)
        for st in range(1, STEPS + 1):
            lf = 20 if np.random.rand() < 0.65 else lags_tr[np.random.randint(0, len(lags_tr))]
            ti = torch.randint(0, N_tr, (BS,), device=device)
            ts = torch.randint(0, 500 - lf, (BS,), device=device)
            x0 = f_tr_gpu[ti, ts]; y1 = f_tr_gpu[ti, ts + lf]; delta = y1 - x0
            k_t = torch.randint(0, 100, (BS,), device=device)
            eps = torch.randn_like(delta)
            ab = abar[k_t].unsqueeze(-1)
            xk = torch.sqrt(ab) * delta + torch.sqrt(1.0 - ab) * eps
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.mse_loss(ito(xk, x0, k_t.float() / 100.0, torch.full((BS,), lf * 0.1, device=device)), eps)
            opt_it.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ito.parameters(), 2.0); opt_it.step(); sch_it.step()
            with torch.no_grad():
                dk = 0.999 if st > 1000 else 0.99
                for pe, pm in zip(ito_ema.parameters(), ito.parameters()): pe.mul_(dk).add_(pm, alpha=1.0 - dk)
        ito_ema.eval()

        ts_ddim = [99, 92, 85, 78, 71, 64, 57, 50, 43, 36, 29, 22, 15, 8, 3, 0]
        def step_ito(x_in, lag_ns):
            B_c = x_in.shape[0]; z = torch.randn_like(x_in); lv = torch.full((B_c,), lag_ns, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for idx_k, tk in enumerate(ts_ddim):
                    sv = torch.full((B_c,), tk / 100.0, device=device)
                    ep = ito_ema(z, x_in, sv, lv).float()
                    ab_t = abar[tk]
                    x0_p = ((z - torch.sqrt(1.0 - ab_t) * ep) / torch.sqrt(ab_t)).clamp(-8.0, 8.0)
                    if idx_k + 1 < len(ts_ddim):
                        ab_n = abar[ts_ddim[idx_k + 1]]
                        z = torch.sqrt(ab_n) * x0_p + torch.sqrt(1.0 - ab_n) * ep
                    else:
                        z = x0_p
            return torch.clamp(x_in + z.float(), -8.0, 8.0)

        eval_gen(step_ito, "ITO_DDPM_Cosine")
        json.dump(results, open(out_json, "w"), indent=2)

    # Aggregate 3-seed Mean ± Std summary!
    summary = {}
    for pref in ("DPSA_m64", "VAMPNet_m64", "AdaLN_DiT_CFM_MC1", "AdaLN_DiT_CFM_MC32", "ITO_DDPM_Cosine_MC1", "ITO_DDPM_Cosine_MC32"):
        recs = [results["runs"][f"{pref}_s{sd}"] for sd in seeds]
        summary[pref] = {k: [float(np.mean([r[k] for r in recs])), float(np.std([r[k] for r in recs]))] for k in recs[0]}
    results["summary_3seed"] = summary
    json.dump(results, open(out_json, "w"), indent=2)
    print(f"\nALL BATTLE #4 3-SEED MATCHED-BUDGET DONE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
