"""
DPSA v3.0 — Official 3-Seed (42, 123, 777) All-Column Sweep on mdCATH-4704:
  Pairs exact 30k x 512 matched-budget Markov Semigroups (Q trained STRICTLY on dt <= 20 ns!)
  with strictly Markovian CholeskyHellingerFlow2D(p_tau) (ZERO u_struct, ZERO T, ZERO tau shortcuts;
  exact 2x2 Cholesky base + Logit-Normal flow time + analytical CDF quantiles + Hellinger map sqrt(p)).
  Supports --jobs for multi-GPU parallel execution and saves s42 checkpoints.
"""
import argparse, os, sys, json, math, time, copy
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_9paradigm_baselines as M
from train_dpsa_opt import DPSAGNMCRPSModel
from train_thermodb_gmm import (
    DPSAThermoDBModel, Continuous2DGMMHead, compute_empirical_gmm_init,
)
from train_frontier1_sqrtflow_3seeds import build_shared_tensors
from train_v30_cholflow_sweep import CholeskyHellingerFlow2D, train_chol_flow_on_semigroup

torch.set_float32_matmul_precision("high")
device = torch.device("cuda")


def run_seed(rkey, data_z, esm2_raw, arch="gnm", seed=42, steps_q=30000, steps_flow=32000, save_ckpt=None):
    tr_idx, tr_f, tr_r_gpu, tr_g_gpu, ds_t, S_dim, s_m, s_s, fm, fs, unseen_conds, seen_379, gt_2d_all, valid_doms, dom_pools_arr = build_shared_tensors(data_z, esm2_raw)
    torch.manual_seed(seed); np.random.seed(seed)
    rng_i = torch.randint(0, tr_f.shape[0], (120000,), device=device)
    rng_t = torch.randint(0, 320, (120000,), device=device)
    centers, sig = M.kmeans_pp_gpu(tr_f[rng_i, rng_t], m=256, iters=35, seed=seed)

    is_db = (arch == "thermodb")
    mod = (DPSAThermoDBModel(centers, sig, struct_dim=S_dim, m=256, n_basis=20, rank=16, hidden=256, sharp_mult=0.90)
           if is_db else DPSAGNMCRPSModel(centers, sig, struct_dim=S_dim, m=256, n_basis=20, rank=12, hidden=256, sharp_mult=0.90)).to(device)
    mu_init, chol_init = compute_empirical_gmm_init(mod, tr_f, tr_r_gpu, tr_g_gpu)
    gmm = Continuous2DGMMHead(256, mu_init, chol_init).to(device)
    ema = copy.deepcopy(mod).eval(); gmm_ema = copy.deepcopy(gmm).eval()

    all_p = list(mod.parameters()) + list(gmm.parameters())
    opt = torch.optim.AdamW(all_p, lr=1.4e-3, weight_decay=8e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_q)
    lags_pool = [1, 2, 4, 8, 12, 16, 20, 20]
    G_dom, T_pair, K = 16, 2, 16; G = G_dom * T_pair
    t0 = time.time()
    print(f"\n=== [{rkey}] Stage 1 Semigroup ({steps_q}, dt<=20ns) + Stage 2 CholeskyHellingerFlow ({steps_flow}) ===", flush=True)
    for st in range(1, steps_q + 1):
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
                if np.random.rand() < 0.08: ts[0] = 0
                ts_all[gi] = ts; tn_all[gi] = ts + lf
                d_list.append(d_i); T_list.append(float(Tv)); lag_list.append(lf / 10.0); gi += 1
        it_idx = torch.from_numpy(idx_all).to(device); ts_idx = torch.from_numpy(ts_all).to(device); tn_idx = torch.from_numpy(tn_all).to(device)
        xg = tr_f[it_idx, ts_idx]; yg = tr_f[it_idx, tn_idx]
        yr = tr_r_gpu[it_idx, tn_idx].reshape(-1); yg_rel = tr_g_gpu[it_idx, tn_idx].reshape(-1)
        sv = ds_t[torch.tensor(d_list, device=device)]
        it = 380.0 / torch.tensor(T_list, device=device) - 1.0
        tau = torch.tensor(lag_list, device=device)
        with torch.no_grad():
            phi = mod.encode_phi(xg.reshape(-1, 8)).view(G, K, 256)
            psi_y = mod.encode_psi(yg.reshape(-1, 8)).view(G, K, 256)
        with torch.amp.autocast("cuda", enabled=False):
            Q = mod.get_Q(sv, it, double_prec=True)
            P = torch.linalg.matrix_exp(Q * tau.double().view(G, 1, 1)).float()
            p_pred = torch.bmm(phi.float(), P).clamp(min=1e-7)
            loss_mle = -(psi_y * torch.log(p_pred)).sum(-1).mean()
            pf = p_pred.reshape(G * K, 256)
            mu_cur = gmm.get_params()[0]
            wr_c, wg_c = mu_cur[:, 0], mu_cur[:, 1]
            Dr_c = torch.abs(wr_c.unsqueeze(1) - wr_c.unsqueeze(0))
            Dg_c = torch.abs(wg_c.unsqueeze(1) - wg_c.unsqueeze(0))
            W2_c = torch.stack([wr_c, 2.0 * wg_c], dim=-1); D2_c = torch.cdist(W2_c, W2_c)
            crps_r = (pf * torch.abs(wr_c.unsqueeze(0) - yr.unsqueeze(1))).sum(-1).mean() - 0.5 * (pf * (pf @ Dr_c)).sum(-1).mean()
            crps_g = (pf * torch.abs(wg_c.unsqueeze(0) - yg_rel.unsqueeze(1))).sum(-1).mean() - 0.5 * (pf * (pf @ Dg_c)).sum(-1).mean()
            es_2d = (pf * torch.cdist(torch.stack([yr, 2.0 * yg_rel], dim=-1), W2_c)).sum(-1).mean() - 0.5 * (pf * (pf @ D2_c)).sum(-1).mean()
            loss_gmm = gmm.nll(pf, torch.stack([yr, yg_rel], dim=-1))
            loss = loss_mle + 6.0 * (crps_r + 1.5 * crps_g + 0.5 * es_2d) + 0.45 * loss_gmm
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(all_p, 3.0); opt.step(); sch.step()
        with torch.no_grad():
            dk = 0.999 if st > 1500 else 0.99
            for pe, pm in zip(ema.parameters(), mod.parameters()): pe.mul_(dk).add_(pm, alpha=1.0 - dk)
            for pe, pm in zip(gmm_ema.parameters(), gmm.parameters()): pe.mul_(dk).add_(pm, alpha=1.0 - dk)
    ema.eval(); gmm_ema.eval()

    out, sf_ema, proto_u = train_chol_flow_on_semigroup(
        ema, gmm_ema, 256, tr_idx, tr_f, tr_r_gpu, tr_g_gpu, ds_t, unseen_conds, seen_379, gt_2d_all,
        valid_doms, dom_pools_arr, is_db=is_db, seed=seed, steps_flow=steps_flow, n_steps_ode=24
    )
    n_sem = sum(p.numel() for p in mod.parameters()) + sum(p.numel() for p in gmm.parameters())
    n_fl = sum(p.numel() for p in sf_ema.parameters())
    out["params_sem"] = n_sem; out["params_flow"] = n_fl; out["params"] = n_sem + n_fl; out["train_s"] = time.time() - t0
    q32 = out.get("sobol_qmc32", {}); q64 = out.get("sobol_qmc64", {})
    print(f"  >>> [{rkey:28s}] RMSD={out['unseen_rmsd_mae_A']:.3f}Å flEnd={out['flow_end_rmsd_mae_A']:.3f}Å Rg={out['unseen_rg_mae_A']:.3f}Å "
          f"R2={out['unseen_r2_rmsd']:.3f} ρ470={out['spearman_tie_470prot_mean']:.3f} | W1={out['unseen_w1_rmsd_A']:.3f}Å "
          f"2D-JSD={out['unseen_2d_jsd']:.5f} (QMC32={q32.get('unseen_2d_jsd',0):.5f} QMC64={q64.get('unseen_2d_jsd',0):.5f} W1_64={q64.get('unseen_w1_rmsd_A',0):.3f}Å) "
          f"| DB={out['db_residual']:.1e} Lat={out['lat_unseen_300ns_ms']:.0f}ms ({out['lat_semigroup_ms']:.0f}+{out['lat_decode_ms']:.0f})", flush=True)
    if save_ckpt:
        torch.save({"model_state": ema.state_dict(), "gmm_state": gmm_ema.state_dict(), "flow_state": sf_ema.state_dict(),
                    "proto_u": proto_u.cpu(), "centers": centers.cpu(), "sigma": float(sig), "arch": arch, "s_m": s_m, "s_s": s_s,
                    "fm": fm.cpu(), "fs": fs.cpu()}, save_ckpt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=str, default="all")
    ap.add_argument("--out", type=str, default="./data/v30/res_v30_cholflow_3seeds.json")
    args = ap.parse_args()
    os.makedirs("./data/v30", exist_ok=True)
    z_np = np.load("./data/mdcath4704/mdcath_4704_full.npz")
    data_z = {k: z_np[k].astype(np.float32) if k in ("rmsd","rg","temp_K","dom_rg0_nm","dom_struct80") else z_np[k].astype(np.int32)
              for k in ("rmsd","rg","dom_id","temp_K","rep_id","dom_nres","dom_rg0_nm","dom_struct80","seen_dom_idx","unseen_dom_idx")}
    esm2_raw = np.load("./data/mdcath4704/mdcath4704_esm2_150m.npz")["emb"].astype(np.float32)
    job_map = {}
    for code, fam, arch, use_esm in [
        ("esm2", "DPSA_ESM2_GNM_CholFlow", "gnm", True),
        ("gnm", "DPSA_GNM_CholFlow", "gnm", False),
        ("tdb", "DPSA_ThermoDB_CholFlow", "thermodb", False),
    ]:
        for seed in (42, 123, 777):
            job_map[f"{code}_{seed}"] = (fam, arch, use_esm, seed)
    sel = list(job_map.keys()) if args.jobs == "all" else [j.strip() for j in args.jobs.split(",") if j.strip()]
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for jkey in sel:
        fam, arch, use_esm, seed = job_map[jkey]
        rkey = f"{fam}_s{seed}"
        ckpt = f"./data/v30/ckpt_{fam}_s42.pt" if seed == 42 else None
        results[rkey] = run_seed(rkey, data_z, esm2_raw if use_esm else None, arch=arch, seed=seed, save_ckpt=ckpt)
        json.dump(results, open(args.out, "w"), indent=2)
    print(f"COMPLETED {sel} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
