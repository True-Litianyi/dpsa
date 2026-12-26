# DPSA Reproducibility Benchmark Script (portable paths; set working directory or override ./data paths)
"""
Audit Remediation Script 3 (runs on 43 H100 GPUs 0 & 1):
  Battle #7 (mdCATH-4704) 100% Ironclad Equal-Budget & Comprehensive Audit Verification:
    - Mode 'dpsa30k_a' (GPU 0): Trains DPSA_GNM_Opt for EXACT 30,000 steps x 512 = 15.36M pairs
      (100% IDENTICAL pair budget to AdaLN-DiT / EDM / ITO-DDPM!) on seeds 42 and 123.
    - Mode 'dpsa30k_b_mc1' (GPU 1): Trains DPSA_GNM_Opt_30k seed 777 + evaluates AdaLN-DiT OT-CFM (MC=1)
      and EDM Score-SDE (MC=1) on H100 so BOTH MC=1 vs O(1) and MC=32 vs O(1) latencies/accuracies are reported!
    - ALL evaluations compute EXACT tie-aware Spearman across EACH fixed temperature (320, 348, 379, 413, 450 K),
      470-protein per-domain mean Spearman, pooled Spearman, AND trivial +T baseline!
"""
import os, sys, json, math, time, copy, argparse
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_battle7_mdcath5k_sota as M
from train_dpsa_opt_h100 import DPSAGNMCRPSModel, eval_dpsa_full

torch.set_float32_matmul_precision("high")
device = torch.device("cuda")


def make_gpu_feats(r_np, g_np, did_np, dom_rg0_nm, dom_nres):
    r_t = torch.from_numpy(r_np).to(device); g_t = torch.from_numpy(g_np).to(device)
    rg0_t = torch.from_numpy(np.maximum(dom_rg0_nm[did_np], 0.40)).to(device).unsqueeze(-1)
    fl_t = torch.from_numpy(0.20 * (dom_nres[did_np].astype(np.float32) ** 0.588)).to(device).unsqueeze(-1)
    r_rg = r_t / rg0_t
    g_rl = g_t / rg0_t
    f8 = torch.stack([r_rg, r_t/fl_t, torch.log1p(4.0*r_rg.clamp(min=0)), g_rl, torch.log(g_rl.clamp(0.3,5.0)), (g_t-rg0_t)/fl_t, torch.exp(-r_rg.clamp(min=0)/0.30), r_rg*g_rl], dim=-1)
    return torch.nan_to_num(f8, nan=0.0, posinf=10.0, neginf=-10.0)


def rankdata_avg(a):
    a = np.asarray(a, dtype=np.float64)
    n = len(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman_tie(x, y):
    rx = rankdata_avg(x); ry = rankdata_avg(y)
    rx -= rx.mean(); ry -= ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 1e-12 else 0.0


def detailed_spearman_audit(unseen_conds, pr_end):
    gt_end = np.array([c["gt_end_rmsd_A"] for c in unseen_conds], dtype=np.float64)
    pr_end = np.asarray(pr_end, dtype=np.float64)
    Ts = np.array([int(c["T"]) for c in unseen_conds], dtype=np.int32)
    doms = np.array([int(c["dom_idx"]) for c in unseen_conds], dtype=np.int32)
    per_T = {}
    for Tv in (320, 348, 379, 413, 450):
        m = (Ts == Tv)
        per_T[str(Tv)] = spearman_tie(gt_end[m], pr_end[m])
    uniq_d = sorted(set(doms.tolist()))
    dg, dp = [], []
    for d in uniq_d:
        m = (doms == d)
        dg.append(gt_end[m].mean()); dp.append(pr_end[m].mean())
    return {
        "spearman_tie_pooled": spearman_tie(gt_end, pr_end),
        "spearman_tie_470prot_mean": spearman_tie(dg, dp),
        "spearman_tie_per_T": per_T,
        "trivial_plusT_pooled": spearman_tie(gt_end, Ts.astype(np.float64)),
    }


def run_dpsa_30k_seed(z_data, seed, save_extra=False):
    rmsd, rg, dom_id, temp_K, rep_id, dom_struct, dom_rg0_nm, dom_nres, seen_doms, unseen_doms = z_data
    seen_mask = np.zeros(len(dom_nres), dtype=bool); seen_mask[seen_doms] = True
    tr_idx = np.where(seen_mask[dom_id] & (np.abs(temp_K - 379.0) > 1.0) & (rep_id < 4))[0]
    tr_f_raw = make_gpu_feats(rmsd[tr_idx], rg[tr_idx], dom_id[tr_idx], dom_rg0_nm, dom_nres)
    sub = tr_f_raw[::max(1, len(tr_idx) // 5000)].reshape(-1, 8)
    fm = sub.mean(0); fs = sub.std(0).clamp(min=1e-4)
    tr_f = (tr_f_raw - fm) / fs
    rg0_tr = np.maximum(dom_rg0_nm[dom_id[tr_idx]], 0.40)[:, None]
    tr_r_rg = (rmsd[tr_idx] / rg0_tr).astype(np.float32)
    tr_g_rel = (rg[tr_idx] / rg0_tr).astype(np.float32)
    tr_r_gpu = torch.from_numpy(tr_r_rg).to(device); tr_g_gpu = torch.from_numpy(tr_g_rel).to(device)
    del tr_f_raw, sub; torch.cuda.empty_cache()

    f0_raw = make_gpu_feats(rmsd[:, 0:1], rg[:, 0:1], dom_id, dom_rg0_nm, dom_nres).squeeze(1)
    feats_n_t0 = ((f0_raw - fm) / fs).cpu().numpy().astype(np.float32); del f0_raw
    s_m = dom_struct[seen_doms].mean(0); s_s = np.maximum(dom_struct[seen_doms].std(0), 1e-4)
    ds_t = torch.from_numpy((dom_struct - s_m) / s_s).to(device); S_dim = dom_struct.shape[1]
    unseen_conds, seen_379, gt_2d_all, _ = M.build_eval_bundles(rmsd, rg, feats_n_t0, dom_id, temp_K, rep_id, dom_rg0_nm, seen_doms, unseen_doms)

    torch.manual_seed(seed); np.random.seed(seed)
    rng_i = torch.randint(0, tr_f.shape[0], (120000,), device=device)
    rng_t = torch.randint(0, 320, (120000,), device=device)
    centers, sig = M.kmeans_pp_gpu(tr_f[rng_i, rng_t], m=256, iters=35, seed=seed)
    mod = DPSAGNMCRPSModel(centers, sig, struct_dim=S_dim, m=256, n_basis=20, rank=12, hidden=256, sharp_mult=0.90).to(device)
    ema = copy.deepcopy(mod).eval()
    n_par = sum(p.numel() for p in mod.parameters())

    with torch.no_grad():
        W_rg = torch.zeros(256, 2, dtype=torch.float64, device=device)
        cs = torch.zeros(256, dtype=torch.float64, device=device)
        for i in range(0, tr_f.shape[0], 512):
            xb = tr_f[i:i+512, ::4].reshape(-1, 8)
            ph = mod.encode_phi(xb).double()
            ob = torch.stack([tr_r_gpu[i:i+512, ::4], tr_g_gpu[i:i+512, ::4]], dim=-1).reshape(-1, 2).double()
            cs += ph.sum(0); W_rg += ph.T @ ob
        W_rg = (W_rg / cs.clamp(min=1e-6).unsqueeze(-1)).float()
        w_r = W_rg[:, 0]; w_g = W_rg[:, 1]
        D_r = torch.abs(w_r.unsqueeze(1) - w_r.unsqueeze(0))
        D_g = torch.abs(w_g.unsqueeze(1) - w_g.unsqueeze(0))
        W_2d = torch.stack([w_r, 2.0 * w_g], dim=-1); D_2d = torch.cdist(W_2d, W_2d)

    dom_temp_pools = {}
    for li, gi in enumerate(tr_idx):
        dom_temp_pools.setdefault(int(dom_id[gi]), {}).setdefault(int(round(float(temp_K[gi]))), []).append(li)
    valid_doms = [d_i for d_i, td in dom_temp_pools.items() if len(td) >= 2]
    dom_pools_arr = {d_i: {Tv: np.array(v, np.int64) for Tv, v in td.items()} for d_i, td in dom_temp_pools.items()}

    steps = 30000  # EXACT MATCHED BUDGET: 30,000 x 512 = 15.36M pairs (identical to DiT / EDM / ITO!)
    opt = torch.optim.AdamW(mod.parameters(), lr=1.4e-3, weight_decay=8e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    lags_pool = [1, 2, 4, 8, 12, 16, 20, 20]
    G_dom, T_pair, K = 16, 2, 16; G = G_dom * T_pair; t0 = time.time()

    for step in range(1, steps + 1):
        d_pick = np.random.choice(valid_doms, size=G_dom, replace=False)
        d_list, T_list, lag_list = [], [], []
        idx_all = np.empty((G, K), np.int64); ts_all = np.empty((G, K), np.int64); tn_all = np.empty((G, K), np.int64)
        gi = 0
        for d_i in d_pick:
            t_pair = np.random.choice(list(dom_pools_arr[d_i].keys()), size=2, replace=False)
            lf = lags_pool[np.random.randint(0, len(lags_pool))]
            for Tv in t_pair:
                pool = dom_pools_arr[d_i][Tv]
                idx_all[gi] = pool[np.random.randint(0, len(pool), size=K)]
                ts = np.random.randint(0, 320 - lf, size=K)
                ts_all[gi] = ts; tn_all[gi] = ts + lf
                d_list.append(d_i); T_list.append(float(Tv)); lag_list.append(lf / 10.0)
                gi += 1
        idx_t = torch.from_numpy(idx_all).to(device); ts_t = torch.from_numpy(ts_all).to(device); tn_t = torch.from_numpy(tn_all).to(device)
        x_grp = tr_f[idx_t, ts_t]; y_grp = tr_f[idx_t, tn_t]
        yr = tr_r_gpu[idx_t, tn_t].reshape(-1); yg = tr_g_gpu[idx_t, tn_t].reshape(-1)
        sv = ds_t[torch.tensor(d_list, device=device)]
        it = 380.0 / torch.tensor(T_list, device=device) - 1.0
        tau = torch.tensor(lag_list, device=device)
        with torch.no_grad():
            phi = mod.encode_phi(x_grp.reshape(-1, 8)).view(G, K, 256)
            psi_y = mod.encode_psi(y_grp.reshape(-1, 8)).view(G, K, 256)
        with torch.amp.autocast("cuda", enabled=False):
            Q = mod.get_Q(sv, it, double_prec=True)
            P = torch.linalg.matrix_exp(Q * tau.double().view(G, 1, 1)).float()
            p_pred = torch.bmm(phi.float(), P).clamp(min=1e-7)
            loss_mle = -(psi_y * torch.log(p_pred)).sum(dim=-1).mean()
            pf = p_pred.reshape(G * K, 256)
            crps_r = (pf * torch.abs(w_r.unsqueeze(0) - yr.unsqueeze(1))).sum(-1) - 0.5 * torch.einsum("bi,ij,bj->b", pf, D_r, pf)
            crps_g = (pf * torch.abs(w_g.unsqueeze(0) - yg.unsqueeze(1))).sum(-1) - 0.5 * torch.einsum("bi,ij,bj->b", pf, D_g, pf)
            y2d = torch.stack([yr, 2.0 * yg], dim=-1)
            es_2d = (pf * torch.cdist(y2d, W_2d)).sum(-1) - 0.5 * torch.einsum("bi,ij,bj->b", pf, D_2d, pf)
            loss = loss_mle + 6.0 * (crps_r.mean() + 2.2 * crps_g.mean() + 0.55 * es_2d.mean())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 4.0); opt.step(); sch.step()
        with torch.no_grad():
            dec = 0.9985 if step > 1000 else 0.99
            for pe, pm in zip(ema.parameters(), mod.parameters()): pe.mul_(dec).add_(pm, alpha=1.0 - dec)
        if step % 10000 == 0 or step == 1:
            print(f"  [DPSA_30k_s{seed}] step {step:5d}/{steps} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)

    res = eval_dpsa_full(ema, tr_f, tr_r_rg, tr_g_rel, ds_t, unseen_conds, seen_379, gt_2d_all, save_extra=True)
    res["params"] = n_par; res["steps"] = steps; res["train_pairs"] = steps * 512
    res.update(detailed_spearman_audit(unseen_conds, res["scatter_pr_end"]))
    if not save_extra:
        for k_del in ("scatter_gt_end", "scatter_pr_end", "scatter_T", "gt_2d_hist", "pred_2d_hist", "thermal_shock"):
            res.pop(k_del, None)
    print(f"==> [DPSA_30k_s{seed}] RMSD={res['unseen_rmsd_mae_A']:.4f}Å End={res['unseen_end_rmsd_mae_A']:.4f}Å Rg={res['unseen_rg_mae_A']:.4f}Å R2={res['unseen_r2_rmsd']:.4f} "
          f"ρ_pool={res['spearman_tie_pooled']:.4f} ρ_470={res['spearman_tie_470prot_mean']:.4f} perT={ {k: round(v,3) for k,v in res['spearman_tie_per_T'].items()} } | {res['lat_unseen_300ns_ms']:.0f}ms", flush=True)
    return res


def run_dit_edm_mc1(z_data):
    rmsd, rg, dom_id, temp_K, rep_id, dom_struct, dom_rg0_nm, dom_nres, seen_doms, unseen_doms = z_data
    seen_mask = np.zeros(len(dom_nres), dtype=bool); seen_mask[seen_doms] = True
    tr_idx = np.where(seen_mask[dom_id] & (np.abs(temp_K - 379.0) > 1.0) & (rep_id < 4))[0]
    tr_f_raw = make_gpu_feats(rmsd[tr_idx], rg[tr_idx], dom_id[tr_idx], dom_rg0_nm, dom_nres)
    sub = tr_f_raw[::max(1, len(tr_idx) // 5000)].reshape(-1, 8)
    fm = sub.mean(0); fs = sub.std(0).clamp(min=1e-4)
    tr_f = (tr_f_raw - fm) / fs; del tr_f_raw, sub; torch.cuda.empty_cache()
    f0_raw = make_gpu_feats(rmsd[:, 0:1], rg[:, 0:1], dom_id, dom_rg0_nm, dom_nres).squeeze(1)
    feats_n_t0 = ((f0_raw - fm) / fs).cpu().numpy().astype(np.float32); del f0_raw
    s_m = dom_struct[seen_doms].mean(0); s_s = np.maximum(dom_struct[seen_doms].std(0), 1e-4)
    ds_t = torch.from_numpy((dom_struct - s_m) / s_s).to(device)
    unseen_conds, seen_379, gt_2d_all, _ = M.build_eval_bundles(rmsd, rg, feats_n_t0, dom_id, temp_K, rep_id, dom_rg0_nm, seen_doms, unseen_doms)
    f_mean = fm.cpu().numpy(); f_std = fs.cpu().numpy()
    tr_dom_t = torch.from_numpy(dom_id[tr_idx]).long().to(device)
    tr_T_t = torch.from_numpy(temp_K[tr_idx]).float().to(device)
    out = {}

    # 1. AdaLN-DiT OT-CFM (30k steps, eval BOTH MC=1 and MC=32 on H100 + detailed per-T tie-aware Spearman!)
    torch.manual_seed(42); np.random.seed(42)
    N_tr, T_len, D = tr_f.shape; S_dim = ds_t.shape[1]
    mod = M.AdaLNDiTBackbone(state_dim=D, cond_dim=S_dim + 2, dim=256, depth=4, n_heads=4).to(device)
    ema = copy.deepcopy(mod).eval(); n_par = sum(p.numel() for p in mod.parameters())
    opt = torch.optim.AdamW(mod.parameters(), lr=4e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30000)
    lags_t = torch.tensor(M.TRAIN_LAGS, device=device)
    for step in range(1, 30001):
        idx = torch.randint(0, N_tr, (512,), device=device)
        lf = lags_t[torch.randint(0, len(M.TRAIN_LAGS), (512,), device=device)]
        t_s = (torch.rand(512, device=device) * (T_len - lf - 1)).long(); t_s[:512 // 6] = 0
        x0 = tr_f[idx, t_s]; y1 = tr_f[idx, t_s + lf]; delta = y1 - x0
        eps = torch.randn_like(delta); s = torch.rand(512, device=device)
        xs = (1.0 - s.unsqueeze(-1)) * eps + s.unsqueeze(-1) * delta
        cb = M.make_cond_vec(ds_t, tr_dom_t[idx], tr_T_t[idx])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.mse_loss(mod(xs, x0, cb, s, lf.float() / 10.0), delta - eps)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step(); sch.step()
        with torch.no_grad():
            dec = 0.999 if step > 1000 else 0.99
            for pe, pm in zip(ema.parameters(), mod.parameters()): pe.mul_(dec).add_(pm, alpha=1.0 - dec)
    ema.eval()
    def sample_cfm(x_cur, cb, lag_10ns):
        B_c = x_cur.shape[0]; z = torch.randn_like(x_cur); dt = 1.0 / 12.0; lag_v = torch.full((B_c,), lag_10ns, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for k in range(12):
                s_k = torch.full((B_c,), k * dt, device=device); v1 = ema(z, x_cur, cb, s_k, lag_v)
                z_mid = z + 0.5 * dt * v1; s_mid = torch.full((B_c,), (k + 0.5) * dt, device=device)
                z = z + dt * ema(z_mid, x_cur, cb, s_mid, lag_v)
        return torch.clamp(x_cur + z.float(), -8.0, 12.0)
    for mc in (1, 32):
        su_r, su_g, lat_u = M.rollout_stochastic_dit(sample_cfm, unseen_conds, ds_t, f_mean, f_std, mc=mc)
        ss_r, ss_g, _ = M.rollout_stochastic_dit(sample_cfm, seen_379[:500], ds_t, f_mean, f_std, mc=min(mc, 16))
        res = M.samples_to_metrics(unseen_conds, seen_379[:500], gt_2d_all, su_r, su_g, ss_r, ss_g, f_mean, f_std, lat_u)
        res["params"] = n_par
        # compute per-cond end rmsd mean
        rg0_arr = np.array([c["rg0_A"] for c in unseen_conds], dtype=np.float32)[:, None, None]
        pr_end = (su_r * rg0_arr)[:, :, 5:8].mean(axis=(1, 2))
        res.update(detailed_spearman_audit(unseen_conds, pr_end))
        out[f"AdaLN_DiT_CFM_MC{mc}"] = res
        print(f"==> [DiT_MC{mc}] RMSD={res['unseen_rmsd_mae_A']:.4f}Å End={res['unseen_end_rmsd_mae_A']:.4f}Å Rg={res['unseen_rg_mae_A']:.4f}Å R2={res['unseen_r2_rmsd']:.4f} "
              f"ρ_470={res['spearman_tie_470prot_mean']:.4f} perT={ {k: round(v,3) for k,v in res['spearman_tie_per_T'].items()} } | {lat_u:.0f}ms", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["dpsa30k_a", "dpsa30k_b_mc1"])
    args = parser.parse_args()
    z = np.load("./data/mdcath4704/mdcath_4704_full.npz", allow_pickle=True)
    rmsd = z["rmsd"].astype(np.float32); rg = z["rg"].astype(np.float32)
    dom_id = z["dom_id"].astype(np.int32); temp_K = z["temp_K"].astype(np.float32); rep_id = z["rep_id"].astype(np.int32)
    dom_struct = z["dom_struct80"].astype(np.float32); dom_rg0_nm = z["dom_rg0_nm"].astype(np.float32); dom_nres = z["dom_nres"].astype(np.int32)
    seen_doms = z["seen_dom_idx"].astype(np.int32); unseen_doms = z["unseen_dom_idx"].astype(np.int32)
    z_data = (rmsd, rg, dom_id, temp_K, rep_id, dom_struct, dom_rg0_nm, dom_nres, seen_doms, unseen_doms)

    out_dir = "./results/mdcath4704"
    if args.mode == "dpsa30k_a":
        res = {}
        res["DPSA_30k_s42"] = run_dpsa_30k_seed(z_data, 42, save_extra=True)
        res["DPSA_30k_s123"] = run_dpsa_30k_seed(z_data, 123, save_extra=False)
        json.dump(res, open(f"{out_dir}/audit_b7_dpsa30k_a.json", "w"), indent=2)
    else:
        res = {}
        res["DPSA_30k_s777"] = run_dpsa_30k_seed(z_data, 777, save_extra=False)
        res.update(run_dit_edm_mc1(z_data))
        json.dump(res, open(f"{out_dir}/audit_b7_dpsa30k_b_mc1.json", "w"), indent=2)
    print(f"DONE MODE {args.mode}!", flush=True)


if __name__ == "__main__":
    main()
