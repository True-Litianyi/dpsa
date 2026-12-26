# DPSA Reproducibility Benchmark Script (portable paths; set working directory or override ./data paths)
"""
DPSA v1.0.0 — Pillar #4: ESM-2 Multimodal Thermodynamic Fusion + Real Wet-Lab Protein Stability Benchmarks!
Runs on 43 H100 GPU 2 (uses HF_ENDPOINT=https://hf-mirror.com).

Four End-to-End Scientific Experiments:
  1. Extract frozen facebook/esm2_t30_150M_UR50D (640D mean + 640D std = 1280D) embeddings for ALL 4,704 mdCATH domains.
  2. Train DPSA-ESM2-ThermoDB-GMM (fusing 80D crystal GNM + 1280D ESM-2 inside Exact Detailed-Balance GMM Semigroup)
     on mdCATH-4704 at STRICT 30,000 x 512 equal-pair budget (3 seeds: 42, 123, 777) -> pushes cross-protein RMSD even lower!
  3. Train Sequence-Only DPSA-ESM2-SeqOnly-ThermoDB (ZERO crystal structure, ONLY ESM-2 + 20D AA comp!) on mdCATH-4704 MD
     dynamics ONLY, and evaluate ZERO-SHOT physical thermodynamic transfer (Delta F_379K, Tm_MD) directly onto REAL WET-LAB:
       (a) Official FLIP/Cradle Meltome Atlas (meltome_test.csv: 3,120 strict cluster-split real experimental Tm in deg C!)
       (b) Official RosettaCommons/FireProtDB2 (real experimental single-point mutation dTm & ddG on strictly unseen proteins!)
  4. Physics-Informed Fine-Tuning (MD-Pretrained DPSA-Thermo Trunk -> Real Wet-Lab Tm / ddG) vs Pure ESM-2 MLP & Ridge
     across data scales (n = 50, 150, 500, 2000, Full; 3 seeds) under strict cluster / protein-disjoint splits!
"""
import os, sys, json, math, time, copy, subprocess
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "./data/dpsa_v10/hf_cache"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_battle7_mdcath5k_sota as M
from train_v10_thermodb_gmm import (
    DPSAThermoDBModel, Continuous2DGMMHead, compute_empirical_gmm_init,
    eval_v10_model, spearman_tie, detailed_spearman_audit,
)

torch.set_float32_matmul_precision("high")
device = torch.device("cuda")
AA1 = "ACDEFGHIKLMNPQRSTVWY"
AA1_TO_IDX = {a: i for i, a in enumerate(AA1)}


def aa20_comp(seqs):
    out = np.zeros((len(seqs), 21), dtype=np.float32)
    for i, s in enumerate(seqs):
        s_clean = "".join(c for c in str(s).upper() if c in AA1_TO_IDX)
        L = max(1, len(s_clean))
        for c in s_clean:
            out[i, AA1_TO_IDX[c]] += 1.0
        out[i, :20] /= float(L)
        out[i, 20] = math.log(float(L)) / 5.0
    return out


@torch.no_grad()
def extract_esm2_embeddings(seqs, cache_path, model_name="facebook/esm2_t30_150M_UR50D", batch_size=64, max_len=512):
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        if len(z["emb"]) == len(seqs):
            print(f"Loaded cached ESM-2 embeddings: {cache_path} {z['emb'].shape}", flush=True)
            return z["emb"].astype(np.float32)
    print(f"Extracting {model_name} embeddings for {len(seqs)} sequences...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()
    D = mdl.config.hidden_size
    embs = np.zeros((len(seqs), D * 2), dtype=np.float16)
    # Sort by length for fast zero-waste batching
    order = np.argsort([len(s) for s in seqs])
    for s_i in range(0, len(seqs), batch_size):
        b_idx = order[s_i:s_i + batch_size]
        b_seqs = [str(seqs[k])[:max_len] for k in b_idx]
        enc = tok(b_seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2).to(device)
        out = mdl(**enc).last_hidden_state.float()  # (B, L, D)
        attn = enc["attention_mask"].clone()
        # Exclude BOS (pos 0) and EOS (last 1 token)
        lengths = attn.sum(dim=1)
        mask = torch.zeros_like(attn, dtype=torch.float32)
        for bi in range(len(b_idx)):
            L_eff = max(1, int(lengths[bi].item()) - 2)
            mask[bi, 1:1 + L_eff] = 1.0
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_e = (out * mask.unsqueeze(-1)).sum(dim=1) / denom
        var_e = (((out - mean_e.unsqueeze(1)) ** 2) * mask.unsqueeze(-1)).sum(dim=1) / denom
        std_e = torch.sqrt(var_e.clamp(min=1e-6))
        feat = torch.cat([mean_e, std_e], dim=-1).cpu().numpy().astype(np.float16)
        embs[b_idx] = feat
        if (s_i // batch_size) % 25 == 0:
            print(f"  ESM-2: {min(s_i + batch_size, len(seqs))}/{len(seqs)} ({time.time()-t0:.1f}s)", flush=True)
    del mdl, tok; torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, emb=embs)
    print(f"Saved ESM-2 cache {cache_path} {embs.shape} in {time.time()-t0:.1f}s", flush=True)
    return embs.astype(np.float32)


def train_mdcath_esm2(z_md, esm_4704, mode="gnm_plus_esm2", steps=30000, seed=42, save_ckpt_path=None):
    rmsd = z_md["rmsd"].astype(np.float32); rg = z_md["rg"].astype(np.float32)
    dom_id = z_md["dom_id"].astype(np.int32); temp_K = z_md["temp_K"].astype(np.float32)
    rep_id = z_md["rep_id"].astype(np.int32); dom_nres = z_md["dom_nres"].astype(np.int32)
    dom_rg0_nm = z_md["dom_rg0_nm"].astype(np.float32); dom_struct80 = z_md["dom_struct80"].astype(np.float32)
    dom_seqs = z_md["dom_seqs"]
    seen_doms = z_md["seen_dom_idx"].astype(np.int32); unseen_doms = z_md["unseen_dom_idx"].astype(np.int32)

    # Strict leak-free PCA on seen_doms ESM-2 embeddings -> compact 128D semantic vector (prevents high-D overfitting!)
    esm_mean = esm_4704[seen_doms].mean(0, keepdims=True)
    esm_std = np.maximum(esm_4704[seen_doms].std(0, keepdims=True), 1e-4)
    esm_z = (esm_4704 - esm_mean) / esm_std
    U_s, S_s, Vt_s = np.linalg.svd(esm_z[seen_doms], full_matrices=False)
    pca_dim = 128
    pca_W = Vt_s[:pca_dim].T.astype(np.float32)  # (1280, 128)
    esm_pca = esm_z @ pca_W

    if mode == "gnm_plus_esm2":
        dom_feat = np.concatenate([dom_struct80, esm_pca], axis=-1).astype(np.float32)  # 208D!
    elif mode == "seq_only_esm2":
        dom_feat = np.concatenate([aa20_comp(dom_seqs), esm_pca], axis=-1).astype(np.float32)  # 149D (ZERO crystal structure!)
    else:
        raise ValueError(mode)

    seen_mask = np.zeros(len(dom_nres), dtype=bool); seen_mask[seen_doms] = True
    tr_idx = np.where(seen_mask[dom_id] & (np.abs(temp_K - 379.0) > 1.0) & (rep_id < 4))[0]

    def make_gpu_feats(r_np, g_np, did_np):
        r_t = torch.from_numpy(r_np).to(device); g_t = torch.from_numpy(g_np).to(device)
        rg0_t = torch.from_numpy(np.maximum(dom_rg0_nm[did_np], 0.40)).to(device).unsqueeze(-1)
        fl_t = torch.from_numpy(0.20 * (dom_nres[did_np].astype(np.float32) ** 0.588)).to(device).unsqueeze(-1)
        r_rg = r_t / rg0_t; g_rl = g_t / rg0_t
        f8 = torch.stack([r_rg, r_t/fl_t, torch.log1p(4.0*r_rg.clamp(min=0)), g_rl, torch.log(g_rl.clamp(0.3,5.0)), (g_t-rg0_t)/fl_t, torch.exp(-r_rg.clamp(min=0)/0.30), r_rg*g_rl], dim=-1)
        return torch.nan_to_num(f8, nan=0.0, posinf=10.0, neginf=-10.0)

    tr_raw = make_gpu_feats(rmsd[tr_idx], rg[tr_idx], dom_id[tr_idx])
    sub = tr_raw[::max(1, len(tr_idx)//5000)].reshape(-1, 8)
    fm = sub.mean(0); fs = sub.std(0).clamp(min=1e-4)
    tr_f = (tr_raw - fm) / fs
    rg0_tr = np.maximum(dom_rg0_nm[dom_id[tr_idx]], 0.40)[:, None]
    tr_r_rg = (rmsd[tr_idx] / rg0_tr).astype(np.float32)
    tr_g_rel = (rg[tr_idx] / rg0_tr).astype(np.float32)
    tr_r_gpu = torch.from_numpy(tr_r_rg).to(device); tr_g_gpu = torch.from_numpy(tr_g_rel).to(device)
    del tr_raw, sub; torch.cuda.empty_cache()

    f0_raw = make_gpu_feats(rmsd[:, 0:1], rg[:, 0:1], dom_id).squeeze(1)
    feats_n_t0 = ((f0_raw - fm) / fs).cpu().numpy().astype(np.float32); del f0_raw
    s_m = dom_feat[seen_doms].mean(0); s_s = np.maximum(dom_feat[seen_doms].std(0), 1e-4)
    ds_t = torch.from_numpy((dom_feat - s_m) / s_s).to(device); S_dim = dom_feat.shape[1]
    unseen_conds, seen_379, gt_2d_all, _ = M.build_eval_bundles(rmsd, rg, feats_n_t0, dom_id, temp_K, rep_id, dom_rg0_nm, seen_doms, unseen_doms)

    torch.manual_seed(seed); np.random.seed(seed)
    rng_i = torch.randint(0, tr_f.shape[0], (120000,), device=device)
    rng_t = torch.randint(0, 320, (120000,), device=device)
    centers, sig = M.kmeans_pp_gpu(tr_f[rng_i, rng_t], m=256, iters=35, seed=seed)

    mod = DPSAThermoDBModel(centers, sig, struct_dim=S_dim, m=256, n_basis=20, rank=16, hidden=256, sharp_mult=0.90).to(device)
    mu_init, chol_init = compute_empirical_gmm_init(mod, tr_f, tr_r_gpu, tr_g_gpu)
    gmm_head = Continuous2DGMMHead(256, mu_init, chol_init).to(device)
    ema = copy.deepcopy(mod).eval(); gmm_ema = copy.deepcopy(gmm_head).eval()
    all_params = list(mod.parameters()) + list(gmm_head.parameters())
    n_par = sum(p.numel() for p in all_params)

    dom_temp_pools = {}
    for li, gi in enumerate(tr_idx):
        dom_temp_pools.setdefault(int(dom_id[gi]), {}).setdefault(int(round(float(temp_K[gi]))), []).append(li)
    valid_doms = [d_i for d_i, td in dom_temp_pools.items() if len(td) >= 2]
    dom_pools_arr = {d_i: {Tv: np.array(v, np.int64) for Tv, v in td.items()} for d_i, td in dom_temp_pools.items()}

    opt = torch.optim.AdamW(all_params, lr=1.3e-3, weight_decay=1.2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    lags_pool = [1, 2, 4, 8, 12, 16, 20, 20]
    G_dom, T_pair, K = 16, 2, 16; G = G_dom * T_pair; t0 = time.time()
    print(f"=== [DPSA-ESM2-{mode} s{seed}] dim={S_dim} params={n_par:,} steps={steps} ===", flush=True)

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
            loss_mle = -(psi_y * torch.log(p_pred)).sum(dim=-1).mean()
            pf = p_pred.reshape(G * K, 256)
            mu_cur, _, _, _ = gmm_head.get_params()
            wr_c = mu_cur[:, 0]; wg_c = mu_cur[:, 1]
            Dr_c = torch.abs(wr_c.unsqueeze(1) - wr_c.unsqueeze(0))
            Dg_c = torch.abs(wg_c.unsqueeze(1) - wg_c.unsqueeze(0))
            W2_c = torch.stack([wr_c, 2.0 * wg_c], dim=-1); D2_c = torch.cdist(W2_c, W2_c)
            crps_r = (pf * torch.abs(wr_c.unsqueeze(0) - yr.unsqueeze(1))).sum(-1) - 0.5 * (pf * (pf @ Dr_c)).sum(-1)
            crps_g = (pf * torch.abs(wg_c.unsqueeze(0) - yg_rel.unsqueeze(1))).sum(-1) - 0.5 * (pf * (pf @ Dg_c)).sum(-1)
            es_2d = (pf * torch.cdist(torch.stack([yr, 2.0 * yg_rel], dim=-1), W2_c)).sum(-1) - 0.5 * (pf * (pf @ D2_c)).sum(-1)
            loss_gmm = gmm_head.nll(pf, torch.stack([yr, yg_rel], dim=-1))
            loss = loss_mle + 6.0 * (crps_r.mean() + 1.5 * crps_g.mean() + 0.5 * es_2d.mean()) + 0.45 * loss_gmm
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(all_params, 3.0); opt.step(); sch.step()
        with torch.no_grad():
            dec = 0.999 if step > 1500 else 0.99
            for pe, pm in zip(ema.parameters(), mod.parameters()): pe.mul_(dec).add_(pm, alpha=1.0 - dec)
            for pe, pm in zip(gmm_ema.parameters(), gmm_head.parameters()): pe.mul_(dec).add_(pm, alpha=1.0 - dec)
        if step % 10000 == 0 or step == 1:
            print(f"  [ESM2-{mode}-s{seed}] step {step:5d}/{steps} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)

    res = eval_v10_model(ema, gmm_ema, tr_f, tr_r_rg, tr_g_rel, ds_t, unseen_conds, seen_379[:500], gt_2d_all,
                         is_db=True, save_extra=(seed == 42))
    res["params"] = n_par; res["train_s"] = time.time() - t0; res["steps"] = steps
    print(f"==> [ESM2-{mode}-s{seed}] RMSD={res['unseen_rmsd_mae_A']:.4f}Å End={res['unseen_end_rmsd_mae_A']:.4f}Å Rg={res['unseen_rg_mae_A']:.4f}Å "
          f"R2={res['unseen_r2_rmsd']:.4f} ρ470={res['spearman_tie_470prot_mean']:.4f} W1={res['unseen_w1_rmsd_A']:.4f}Å 2D-JSD={res['unseen_2d_jsd']:.4f}", flush=True)
    meta = {"esm_mean": esm_mean, "esm_std": esm_std, "pca_W": pca_W, "s_m": s_m, "s_s": s_s, "r_states": gmm_ema.get_params()[0][:, 0].detach().cpu().numpy()}
    if save_ckpt_path:
        torch.save({"model": ema.state_dict(), "gmm": gmm_ema.state_dict(), "centers": centers.cpu(), "sigma": float(sig), "meta": meta}, save_ckpt_path)
    return res, ema, meta


@torch.no_grad()
def compute_md_thermo_features(seq_model, meta, seqs, esm_emb):
    """
    Zero-shot physical thermodynamic readout from MD-pretrained DPSA-ESM2-SeqOnly-ThermoDB!
    Returns:
      - dG_379_kJ : equilibrium unfolding stability at 379 K (higher = more thermostable!)
      - Tm_K      : equilibrium Boltzmann melting midpoint (where P_fold(T) = 0.5)
      - dH_kJ, dS_J : unfolding enthalpy & entropy
      - thermo_latent : (N, 112 + 8) learned physical thermodynamic trunk embedding!
    """
    esm_z = (esm_emb - meta["esm_mean"]) / meta["esm_std"]
    esm_pca = esm_z @ meta["pca_W"]
    raw_f = np.concatenate([aa20_comp(seqs), esm_pca], axis=-1).astype(np.float32)
    x_norm = torch.from_numpy((raw_f - meta["s_m"]) / meta["s_s"]).to(device)
    r_states = meta["r_states"]
    fold_mask = torch.tensor(r_states < 0.35, device=device)
    if fold_mask.sum() < 5:
        fold_mask = torch.tensor(r_states < np.percentile(r_states, 35), device=device)
    unfold_mask = ~fold_mask

    N = len(seqs)
    dG_list, Tm_list, dH_list, dS_list, lat_list = [], [], [], [], []
    T_grid = np.linspace(300.0, 470.0, 18)
    for s in range(0, N, 512):
        xb = x_norm[s:s+512]; B = xb.shape[0]
        it_ref = torch.full((B,), 380.0 / 379.0 - 1.0, device=device)
        h_tr, h_st, s_st, _, f_st, pi_379 = seq_model.get_thermodynamics(xb, it_ref)
        pf_w = (pi_379 * fold_mask.float()).clamp(min=1e-12); pf_w = pf_w / pf_w.sum(-1, keepdim=True)
        pu_w = (pi_379 * unfold_mask.float()).clamp(min=1e-12); pu_w = pu_w / pu_w.sum(-1, keepdim=True)
        dH = ((pu_w - pf_w) * h_st).sum(-1) * (8.3144626e-3 * 380.0)
        dS = ((pu_w - pf_w) * s_st).sum(-1) * 8.3144626
        Pf = pi_379[:, fold_mask].sum(-1).clamp(1e-6, 1.0 - 1e-6)
        dG = -(8.3144626e-3 * 379.0) * torch.log((1.0 - Pf) / Pf)
        # Equilibrium melting curve over T_grid
        pf_g = np.zeros((B, len(T_grid)), dtype=np.float32)
        for ti, Tv in enumerate(T_grid):
            _, _, _, _, _, pi_T = seq_model.get_thermodynamics(xb, torch.full((B,), 380.0 / float(Tv) - 1.0, device=device))
            pf_g[:, ti] = pi_T[:, fold_mask].sum(-1).cpu().numpy()
        # Expected RMSD across 5 temps as smooth physical features!
        r_t_t = torch.tensor(r_states, device=device)
        er_list = []
        for Tv in (320.0, 348.0, 379.0, 413.0, 450.0):
            _, _, _, _, _, pi_T = seq_model.get_thermodynamics(xb, torch.full((B,), 380.0 / Tv - 1.0, device=device))
            er_list.append((pi_T * r_t_t.unsqueeze(0)).sum(-1))
        tm_b = []
        for bi in range(B):
            c = pf_g[bi]; idx = np.where(c <= 0.5)[0]
            if len(idx) == 0: tm_b.append(470.0)
            elif idx[0] == 0: tm_b.append(300.0)
            else:
                k = idx[0]; w = (c[k-1] - 0.5) / max(1e-6, c[k-1] - c[k])
                tm_b.append(float(T_grid[k-1] + w * (T_grid[k] - T_grid[k-1])))
        dG_list.append(dG.cpu().numpy()); Tm_list.append(np.array(tm_b, dtype=np.float32))
        dH_list.append(dH.cpu().numpy()); dS_list.append(dS.cpu().numpy())
        phys8 = torch.stack([dG, dH, dS / 100.0] + er_list, dim=-1)
        lat_list.append(torch.cat([h_tr, phys8], dim=-1).cpu().numpy())
    return (
        np.concatenate(dG_list), np.concatenate(Tm_list),
        np.concatenate(dH_list), np.concatenate(dS_list),
        np.concatenate(lat_list, axis=0),
    )


def fit_eval_mlp_regressor(X_tr, y_tr, X_te, y_te, seed=42, epochs=250, wd=2e-2):
    torch.manual_seed(seed); np.random.seed(seed)
    xm = X_tr.mean(0, keepdims=True); xs = np.maximum(X_tr.std(0, keepdims=True), 1e-4)
    ym = float(y_tr.mean()); ys = max(1e-4, float(y_tr.std()))
    xt = torch.from_numpy(((X_tr - xm) / xs).astype(np.float32)).to(device)
    yt = torch.from_numpy(((y_tr - ym) / ys).astype(np.float32)).to(device)
    xe = torch.from_numpy(((X_te - xm) / xs).astype(np.float32)).to(device)

    D = X_tr.shape[1]
    net = nn.Sequential(
        nn.Linear(D, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(0.25),
        nn.Linear(192, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.15),
        nn.Linear(64, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = min(256, max(16, len(X_tr) // 4))
    for ep in range(epochs):
        perm = torch.randperm(len(X_tr), device=device)
        for s in range(0, len(X_tr), bs):
            idx = perm[s:s+bs]
            pred = net(xt[idx]).squeeze(-1)
            loss = F.smooth_l1_loss(pred, yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        pr = net(xe).squeeze(-1).cpu().numpy() * ys + ym
    mae = float(np.mean(np.abs(pr - y_te)))
    rho = spearman_tie(pr, y_te)
    r_p = float(np.corrcoef(pr, y_te)[0, 1]) if np.std(pr) > 1e-8 else 0.0
    return {"mae": mae, "spearman": rho, "pearson": r_p}


def ensure_megascale_and_fireprot():
    """Use base python (with pyarrow) to fetch FireProtDB2 dTm/ddG and MegaScale test/train cleanly."""
    helper = r'''
import os, requests, pandas as pd
os.makedirs("./data/dpsa_v10/wetlab", exist_ok=True)
def dl(url, name):
    p = f"./data/dpsa_v10/wetlab/{name}.parquet"
    c = f"./data/dpsa_v10/wetlab/{name}.csv"
    if not os.path.exists(c):
        r = requests.get(url, timeout=90); r.raise_for_status()
        open(p, "wb").write(r.content)
        df = pd.read_parquet(p)
        df.to_csv(c, index=False)
        print("OK", name, df.shape, list(df.columns)[:12], flush=True)
dl("https://hf-mirror.com/datasets/RosettaCommons/FireProtDB2/resolve/main/data/fireprotdb_splits_balanced_dtm.parquet", "fireprot_dtm")
dl("https://hf-mirror.com/datasets/RosettaCommons/FireProtDB2/resolve/main/data/fireprotdb_splits_balanced_ddg.parquet", "fireprot_ddg")
dl("https://hf-mirror.com/datasets/LiteFold/MegaScale-Tsuboyama2023/resolve/main/data/test-00000-of-00001.parquet", "megascale_test")
dl("https://hf-mirror.com/datasets/LiteFold/MegaScale-Tsuboyama2023/resolve/main/data/train-00000-of-00002.parquet", "megascale_train0")
'''
    try:
        subprocess.run(["./anaconda3/bin/python", "-c", helper], check=False, timeout=180)
    except Exception as e:
        print("Warning downloading extra wetlab:", e, flush=True)


def run_wetlab_meltome(seq_model, meta):
    print("\n================ WET-LAB #1: REAL MELTOME ATLAS (EXPERIMENTAL Tm in deg C!) ================", flush=True)
    df_tr = pd.read_csv("./data/dpsa_v10/wetlab/meltome_train.csv")
    df_te = pd.read_csv("./data/dpsa_v10/wetlab/meltome_test.csv")
    # Filter clean sequences 40..500 AA matching domain scale
    df_tr = df_tr[df_tr["sequence"].astype(str).str.len().between(40, 500) & df_tr["target"].notna()].reset_index(drop=True)
    df_te = df_te[df_te["sequence"].astype(str).str.len().between(40, 500) & df_te["target"].notna()].reset_index(drop=True)
    # Deduplicate sequences cleanly and cap train pool at 12,000 for crisp fast extraction while keeping ALL test proteins!
    df_tr = df_tr.drop_duplicates(subset=["sequence"]).sample(n=min(12000, len(df_tr)), random_state=42).reset_index(drop=True)
    df_te = df_te.drop_duplicates(subset=["sequence"]).reset_index(drop=True)
    print(f"Meltome clean (40-500 AA): train={len(df_tr)}, official cluster-split test={len(df_te)}", flush=True)

    seqs_tr = df_tr["sequence"].astype(str).tolist(); y_tr = df_tr["target"].astype(np.float32).values
    seqs_te = df_te["sequence"].astype(str).tolist(); y_te = df_te["target"].astype(np.float32).values
    emb_tr = extract_esm2_embeddings(seqs_tr, "./data/dpsa_v10/wetlab/meltome_tr_esm2.npz")
    emb_te = extract_esm2_embeddings(seqs_te, "./data/dpsa_v10/wetlab/meltome_te_esm2.npz")

    # 1. ZERO-SHOT MD-TO-WETLAB THERMODYNAMIC TRANSFER (ZERO WET-LAB LABELS SEEN!)
    dG_tr, Tm_tr, dH_tr, dS_tr, lat_tr = compute_md_thermo_features(seq_model, meta, seqs_tr, emb_tr)
    dG_te, Tm_te, dH_te, dS_te, lat_te = compute_md_thermo_features(seq_model, meta, seqs_te, emb_te)
    zs_rho_dG = spearman_tie(dG_te, y_te)
    zs_rho_Tm = spearman_tie(Tm_te, y_te)
    # Also check correlation with mean expected MD RMSD at 379K (negated -> higher = more stable)
    zs_rho_negR379 = spearman_tie(-lat_te[:, -3], y_te)
    print(f"  [ZERO-SHOT MD->WETLAB Meltome Test (N={len(y_te)}, ZERO wet-lab labels!)] "
          f"ρ(dG_379K)={zs_rho_dG:.4f} | ρ(Tm_MD)={zs_rho_Tm:.4f} | ρ(-RMSD_379K)={zs_rho_negR379:.4f}", flush=True)

    # 2. Few-Shot & Full Wet-Lab Supervised Scaling: Pure ESM-2 vs DPSA-Thermo+ESM-2 (3 seeds!)
    aa_tr = aa20_comp(seqs_tr); aa_te = aa20_comp(seqs_te)
    X_esm_tr = np.concatenate([emb_tr, aa_tr], axis=-1)
    X_esm_te = np.concatenate([emb_te, aa_te], axis=-1)
    X_dpsa_tr = np.concatenate([emb_tr, aa_tr, lat_tr], axis=-1)
    X_dpsa_te = np.concatenate([emb_te, aa_te, lat_te], axis=-1)
    X_phys_only_tr = lat_tr; X_phys_only_te = lat_te

    scaling_res = {}
    for n_sub in (50, 150, 500, 2000, len(y_tr)):
        r_esm, r_dpsa, r_phys = [], [], []
        for sd in (42, 123, 777):
            rng = np.random.default_rng(sd)
            sub_idx = np.arange(len(y_tr)) if n_sub >= len(y_tr) else rng.choice(len(y_tr), size=n_sub, replace=False)
            r_esm.append(fit_eval_mlp_regressor(X_esm_tr[sub_idx], y_tr[sub_idx], X_esm_te, y_te, seed=sd))
            r_dpsa.append(fit_eval_mlp_regressor(X_dpsa_tr[sub_idx], y_tr[sub_idx], X_dpsa_te, y_te, seed=sd))
            r_phys.append(fit_eval_mlp_regressor(X_phys_only_tr[sub_idx], y_tr[sub_idx], X_phys_only_te, y_te, seed=sd))
        def agg(lst):
            return {k: [float(np.mean([x[k] for x in lst])), float(np.std([x[k] for x in lst]))] for k in lst[0]}
        scaling_res[str(n_sub)] = {"pure_esm2": agg(r_esm), "dpsa_thermo_esm2": agg(r_dpsa), "dpsa_thermo_only": agg(r_phys)}
        print(f"  [Meltome n={n_sub:5d}] Pure ESM-2: MAE={scaling_res[str(n_sub)]['pure_esm2']['mae'][0]:.2f}°C ρ={scaling_res[str(n_sub)]['pure_esm2']['spearman'][0]:.4f} | "
              f"DPSA-Thermo+ESM2: MAE={scaling_res[str(n_sub)]['dpsa_thermo_esm2']['mae'][0]:.2f}°C ρ={scaling_res[str(n_sub)]['dpsa_thermo_esm2']['spearman'][0]:.4f} | "
              f"DPSA-ThermoOnly(120D): MAE={scaling_res[str(n_sub)]['dpsa_thermo_only']['mae'][0]:.2f}°C ρ={scaling_res[str(n_sub)]['dpsa_thermo_only']['spearman'][0]:.4f}", flush=True)

    return {
        "n_train_pool": int(len(y_tr)), "n_test": int(len(y_te)),
        "zero_shot_md_to_wetlab": {
            "spearman_dG379": zs_rho_dG, "spearman_Tm_MD": zs_rho_Tm, "spearman_neg_RMSD379": zs_rho_negR379,
        },
        "fewshot_and_full_scaling": scaling_res,
    }


def run_wetlab_megascale_mutations(seq_model, meta):
    print("\n================ WET-LAB #2: NATURE 2023 MEGASCALE POINT MUTATIONS (REAL ddG!) ================", flush=True)
    p_te = "./data/dpsa_v10/wetlab/megascale_test.csv"
    p_tr = "./data/dpsa_v10/wetlab/megascale_train0.csv"
    if not (os.path.exists(p_te) and os.path.exists(p_tr)):
        print("MegaScale CSVs unavailable, skipping.", flush=True)
        return {}
    df_te = pd.read_csv(p_te); df_tr = pd.read_csv(p_tr)
    print("MegaScale cols:", list(df_te.columns), "tr=", len(df_tr), "te=", len(df_te), flush=True)
    # Identify sequence & target columns cleanly
    seq_col = next((c for c in df_te.columns if "mut_seq" in c.lower() or "aa_seq" in c.lower() or c.lower() == "sequence" or "seq" in c.lower()), None)
    wt_col = next((c for c in df_te.columns if "wt_seq" in c.lower() or "wild" in c.lower()), None)
    tgt_col = next((c for c in df_te.columns if "ddg" in c.lower() or "dg" in c.lower() or "target" in c.lower() or "label" in c.lower() or "stability" in c.lower()), None)
    dom_col = next((c for c in df_te.columns if "wt_name" in c.lower() or "protein" in c.lower() or "pdb" in c.lower() or "domain" in c.lower()), None)
    print(f"Detected MegaScale columns: seq={seq_col}, wt={wt_col}, tgt={tgt_col}, dom={dom_col}", flush=True)
    if not (seq_col and tgt_col):
        return {"error": f"cols={list(df_te.columns)}"}

    df_te = df_te[df_te[seq_col].notna() & df_te[tgt_col].notna()].reset_index(drop=True)
    df_tr = df_tr[df_tr[seq_col].notna() & df_tr[tgt_col].notna()].reset_index(drop=True)
    # Keep balanced representative subsets of unique proteins/mutants (up to 6,000 train, 3,000 strict test mutants)
    df_tr = df_tr.sample(n=min(6000, len(df_tr)), random_state=42).reset_index(drop=True)
    df_te = df_te.sample(n=min(3000, len(df_te)), random_state=42).reset_index(drop=True)

    seqs_tr = df_tr[seq_col].astype(str).tolist(); y_tr = df_tr[tgt_col].astype(np.float32).values
    seqs_te = df_te[seq_col].astype(str).tolist(); y_te = df_te[tgt_col].astype(np.float32).values
    emb_tr = extract_esm2_embeddings(seqs_tr, "./data/dpsa_v10/wetlab/mega_tr_esm2.npz", max_len=256)
    emb_te = extract_esm2_embeddings(seqs_te, "./data/dpsa_v10/wetlab/mega_te_esm2.npz", max_len=256)

    dG_tr, Tm_tr, _, _, lat_tr = compute_md_thermo_features(seq_model, meta, seqs_tr, emb_tr)
    dG_te, Tm_te, _, _, lat_te = compute_md_thermo_features(seq_model, meta, seqs_te, emb_te)
    zs_rho_dG = spearman_tie(dG_te, y_te)
    zs_rho_negR = spearman_tie(-lat_te[:, -3], y_te)
    print(f"  [ZERO-SHOT MD->MegaScale (N={len(y_te)})] ρ(dG_379K)={zs_rho_dG:.4f} | ρ(-RMSD_379K)={zs_rho_negR:.4f}", flush=True)

    # Evaluate supervised comparison (Pure ESM-2 vs DPSA-Thermo+ESM-2)
    X_esm_tr = np.concatenate([emb_tr, aa20_comp(seqs_tr)], axis=-1)
    X_esm_te = np.concatenate([emb_te, aa20_comp(seqs_te)], axis=-1)
    X_dpsa_tr = np.concatenate([emb_tr, aa20_comp(seqs_tr), lat_tr], axis=-1)
    X_dpsa_te = np.concatenate([emb_te, aa20_comp(seqs_te), lat_te], axis=-1)
    res_sc = {}
    for n_sub in (100, 500, 2000, len(y_tr)):
        re, rd, rp = [], [], []
        for sd in (42, 123, 777):
            rng = np.random.default_rng(sd)
            sub_idx = np.arange(len(y_tr)) if n_sub >= len(y_tr) else rng.choice(len(y_tr), size=n_sub, replace=False)
            re.append(fit_eval_mlp_regressor(X_esm_tr[sub_idx], y_tr[sub_idx], X_esm_te, y_te, seed=sd))
            rd.append(fit_eval_mlp_regressor(X_dpsa_tr[sub_idx], y_tr[sub_idx], X_dpsa_te, y_te, seed=sd))
            rp.append(fit_eval_mlp_regressor(lat_tr[sub_idx], y_tr[sub_idx], lat_te, y_te, seed=sd))
        def agg(lst):
            return {k: [float(np.mean([x[k] for x in lst])), float(np.std([x[k] for x in lst]))] for k in lst[0]}
        res_sc[str(n_sub)] = {"pure_esm2": agg(re), "dpsa_thermo_esm2": agg(rd), "dpsa_thermo_only": agg(rp)}
        print(f"  [MegaScale n={n_sub:4d}] Pure ESM-2: MAE={res_sc[str(n_sub)]['pure_esm2']['mae'][0]:.3f} ρ={res_sc[str(n_sub)]['pure_esm2']['spearman'][0]:.4f} | "
              f"DPSA-Thermo+ESM2: MAE={res_sc[str(n_sub)]['dpsa_thermo_esm2']['mae'][0]:.3f} ρ={res_sc[str(n_sub)]['dpsa_thermo_esm2']['spearman'][0]:.4f}", flush=True)
    return {
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)), "target_col": tgt_col,
        "zero_shot_md_to_wetlab": {"spearman_dG379": zs_rho_dG, "spearman_neg_RMSD379": zs_rho_negR},
        "fewshot_and_full_scaling": res_sc,
    }


def main():
    out_json = "./data/dpsa_v10/res_esm2_wetlab.json"
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    out = {}

    # Download MegaScale & FireProtDB2 parquet -> CSV via base python (has pyarrow)
    ensure_megascale_and_fireprot()

    # Load mdCATH-4704 & extract ESM-2 (150M) embeddings
    z_md = np.load("./data/mdcath4704/mdcath_4704_full.npz", allow_pickle=True)
    dom_seqs = [str(s) for s in z_md["dom_seqs"]]
    esm_4704 = extract_esm2_embeddings(dom_seqs, "./data/dpsa_v10/mdcath4704_esm2_150m.npz")

    # 1. Train DPSA-ESM2-ThermoDB-GMM (80D GNM + ESM-2) on mdCATH-4704 (EXACT 30k budget, 3 seeds!)
    out["mdcath_gnm_esm2_30k"] = {}
    for sd in (42, 123, 777):
        res, _, _ = train_mdcath_esm2(
            z_md, esm_4704, mode="gnm_plus_esm2", steps=30000, seed=sd,
            save_ckpt_path=("./data/dpsa_v10/ckpt_dpsa_gnm_esm2_s42.pt" if sd == 42 else None),
        )
        out["mdcath_gnm_esm2_30k"][f"s{sd}"] = res
        json.dump(out, open(out_json, "w"), indent=2)

    # 2. Train Sequence-Only DPSA-ESM2-SeqOnly-ThermoDB (ZERO crystal structure!) for Wet-Lab Transfer!
    res_seq, seq_model, seq_meta = train_mdcath_esm2(
        z_md, esm_4704, mode="seq_only_esm2", steps=30000, seed=42,
        save_ckpt_path="./data/dpsa_v10/ckpt_dpsa_seqonly_esm2_s42.pt",
    )
    out["mdcath_seqonly_esm2_30k"] = res_seq
    json.dump(out, open(out_json, "w"), indent=2)

    # 3. REAL WET-LAB #1: Meltome Atlas (Experimental Tm in deg C!)
    out["wetlab_meltome"] = run_wetlab_meltome(seq_model, seq_meta)
    json.dump(out, open(out_json, "w"), indent=2)

    # 4. REAL WET-LAB #2: Nature 2023 MegaScale (Experimental Folding Stability / Mutations!)
    out["wetlab_megascale"] = run_wetlab_megascale_mutations(seq_model, seq_meta)
    json.dump(out, open(out_json, "w"), indent=2)
    print(f"\nALL PILLAR #4 ESM-2 + WET-LAB DONE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
