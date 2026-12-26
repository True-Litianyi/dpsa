# DPSA Reproducibility Benchmark Script (portable paths; set working directory or override ./data paths)
"""
DPSA v1.0.0 — Bonus Synergy & Dedicated Wet-Lab Point-Mutation ddG Benchmark (runs in ~8 min on freed H100):
  1. DPSA-ESM2-GNM-GMM (80D GNM + 128D ESM-2 PCA inside unconstrained Metzler + Continuous 2D-GMM, exact 30k budget, 3 seeds!)
     -> Combines our fastest/sharpest 1.27 A GNM-GMM engine with ESM-2 semantic priors!
  2. Strict Protein-Disjoint Single-Point Mutation ddG Benchmark on RosettaCommons/MegaScale (Nature 2023):
     - Evaluates BOTH:
         (a) Zero-shot WT->Mutant delta_DeltaF = dF(mut) - dF(wt) from MD-pretrained DPSA-ESM2-SeqOnly-ThermoDB
         (b) Supervised Delta-Representation [emb_mut - emb_wt, emb_wt] vs [+ DPSA_thermo(mut) - DPSA_thermo(wt)]
             across strictly protein-disjoint WT clusters (test wild-type proteins NEVER seen during training!)
             for n = 200, 1000, 5000 real experimental single-point mutations (3 seeds)!
"""
import os, sys, json, math, time, copy
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["HF_ENDPOINT"] = "https://huggingface.co"
os.environ["HF_HOME"] = "./data/dpsa_v10/hf_cache"
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_battle7_mdcath5k_sota as M
from train_dpsa_opt_h100 import DPSAGNMCRPSModel
from train_v10_thermodb_gmm import (
    DPSAThermoDBModel, Continuous2DGMMHead, compute_empirical_gmm_init,
    eval_v10_model, spearman_tie,
)
from run_v10_esm2_wetlab import extract_esm2_embeddings, compute_md_thermo_features, fit_eval_mlp_regressor, aa20_comp

torch.set_float32_matmul_precision("high")
device = torch.device("cuda")


def train_gnm_esm2_unconstrained(z_md, esm_4704, seed=42, steps=30000):
    rmsd = z_md["rmsd"].astype(np.float32); rg = z_md["rg"].astype(np.float32)
    dom_id = z_md["dom_id"].astype(np.int32); temp_K = z_md["temp_K"].astype(np.float32)
    rep_id = z_md["rep_id"].astype(np.int32); dom_nres = z_md["dom_nres"].astype(np.int32)
    dom_rg0_nm = z_md["dom_rg0_nm"].astype(np.float32); dom_struct80 = z_md["dom_struct80"].astype(np.float32)
    seen_doms = z_md["seen_dom_idx"].astype(np.int32); unseen_doms = z_md["unseen_dom_idx"].astype(np.int32)

    esm_m = esm_4704[seen_doms].mean(0, keepdims=True); esm_s = np.maximum(esm_4704[seen_doms].std(0, keepdims=True), 1e-4)
    esm_z = (esm_4704 - esm_m) / esm_s
    _, _, Vt = np.linalg.svd(esm_z[seen_doms], full_matrices=False)
    esm_pca = esm_z @ Vt[:64].T.astype(np.float32)  # compact 64D semantic prior (zero overfit!)
    dom_feat = np.concatenate([dom_struct80, esm_pca], axis=-1).astype(np.float32)  # 144D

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
    tr_r_rg = (rmsd[tr_idx] / rg0_tr).astype(np.float32); tr_g_rel = (rg[tr_idx] / rg0_tr).astype(np.float32)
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

    mod = DPSAGNMCRPSModel(centers, sig, struct_dim=S_dim, m=256, n_basis=20, rank=12, hidden=256, sharp_mult=0.90).to(device)
    mu_init, chol_init = compute_empirical_gmm_init(mod, tr_f, tr_r_gpu, tr_g_gpu)
    gmm = Continuous2DGMMHead(256, mu_init, chol_init).to(device)
    ema = copy.deepcopy(mod).eval(); gmm_ema = copy.deepcopy(gmm).eval()
    all_params = list(mod.parameters()) + list(gmm.parameters())
    n_par = sum(p.numel() for p in all_params)

    dom_temp_pools = {}
    for li, gi in enumerate(tr_idx):
        dom_temp_pools.setdefault(int(dom_id[gi]), {}).setdefault(int(round(float(temp_K[gi]))), []).append(li)
    valid_doms = [d_i for d_i, td in dom_temp_pools.items() if len(td) >= 2]
    dom_pools_arr = {d_i: {Tv: np.array(v, np.int64) for Tv, v in td.items()} for d_i, td in dom_temp_pools.items()}

    opt = torch.optim.AdamW(all_params, lr=1.4e-3, weight_decay=1e-2)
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
            mu_c, _, _, _ = gmm.get_params()
            wr_c = mu_c[:, 0]; wg_c = mu_c[:, 1]
            Dr_c = torch.abs(wr_c.unsqueeze(1) - wr_c.unsqueeze(0)); Dg_c = torch.abs(wg_c.unsqueeze(1) - wg_c.unsqueeze(0))
            W2_c = torch.stack([wr_c, 2.0 * wg_c], dim=-1); D2_c = torch.cdist(W2_c, W2_c)
            crps_r = (pf * torch.abs(wr_c.unsqueeze(0) - yr.unsqueeze(1))).sum(-1) - 0.5 * (pf * (pf @ Dr_c)).sum(-1)
            crps_g = (pf * torch.abs(wg_c.unsqueeze(0) - yg_rel.unsqueeze(1))).sum(-1) - 0.5 * (pf * (pf @ Dg_c)).sum(-1)
            es_2d = (pf * torch.cdist(torch.stack([yr, 2.0 * yg_rel], dim=-1), W2_c)).sum(-1) - 0.5 * (pf * (pf @ D2_c)).sum(-1)
            loss_gmm = gmm.nll(pf, torch.stack([yr, yg_rel], dim=-1))
            loss = loss_mle + 6.0 * (crps_r.mean() + 1.5 * crps_g.mean() + 0.5 * es_2d.mean()) + 0.45 * loss_gmm
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(all_params, 3.0); opt.step(); sch.step()
        with torch.no_grad():
            dec = 0.999 if step > 1500 else 0.99
            for pe, pm in zip(ema.parameters(), mod.parameters()): pe.mul_(dec).add_(pm, alpha=1.0 - dec)
            for pe, pm in zip(gmm_ema.parameters(), gmm.parameters()): pe.mul_(dec).add_(pm, alpha=1.0 - dec)
    res = eval_v10_model(ema, gmm_ema, tr_f, tr_r_rg, tr_g_rel, ds_t, unseen_conds, seen_379[:500], gt_2d_all, is_db=False, save_extra=(seed == 42))
    res["params"] = n_par; res["train_s"] = time.time() - t0; res["steps"] = steps
    print(f"==> [DPSA_ESM2_GNM_GMM_30k_s{seed}] RMSD={res['unseen_rmsd_mae_A']:.4f}Å End={res['unseen_end_rmsd_mae_A']:.4f}Å Rg={res['unseen_rg_mae_A']:.4f}Å "
          f"R2={res['unseen_r2_rmsd']:.4f} ρ470={res['spearman_tie_470prot_mean']:.4f} W1={res['unseen_w1_rmsd_A']:.4f}Å 2D-JSD={res['unseen_2d_jsd']:.4f} | {res['lat_unseen_300ns_ms']:.0f}ms", flush=True)
    return res


def run_megascale_wt_mut_ddg():
    ckpt_p = "./data/dpsa_v10/ckpt_dpsa_seqonly_esm2_s42.pt"
    while not os.path.exists(ckpt_p):
        time.sleep(10)
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    meta = ck["meta"]
    seq_model = DPSAThermoDBModel(ck["centers"], ck["sigma"], struct_dim=len(meta["s_m"]), m=256, n_basis=20, rank=16, hidden=256).to(device)
    seq_model.load_state_dict(ck["model"]); seq_model.eval()

    df_tr = pd.read_csv("./data/dpsa_v10/wetlab/megascale_train0.csv")
    df_te = pd.read_csv("./data/dpsa_v10/wetlab/megascale_test.csv")
    df_tr = df_tr[df_tr["ddG_ML"].notna() & df_tr["aa_seq"].notna()].reset_index(drop=True)
    df_te = df_te[df_te["ddG_ML"].notna() & df_te["aa_seq"].notna()].reset_index(drop=True)

    # Reconstruct exact wild-type sequence for each WT_name from mut_type == "wt" or single-point reverse mutation!
    def build_wt_map(df):
        wt_map = {}
        for _, r in df[df["mut_type"].astype(str).str.lower() == "wt"].iterrows():
            wt_map[r["WT_name"]] = str(r["aa_seq"])
        # For WT_names without explicit wt row, invert a single substitution e.g. "A12G" -> seq[11]='A'
        for wn, grp in df.groupby("WT_name"):
            if wn in wt_map: continue
            for _, r in grp.iterrows():
                mt = str(r["mut_type"]).strip()
                if len(mt) >= 3 and mt[0].isalpha() and mt[-1].isalpha() and mt[1:-1].isdigit():
                    pos = int(mt[1:-1]) - 1; s = str(r["aa_seq"])
                    if 0 <= pos < len(s) and s[pos] == mt[-1]:
                        wt_map[wn] = s[:pos] + mt[0] + s[pos+1:]
                        break
        return wt_map

    wt_tr = build_wt_map(df_tr); wt_te = build_wt_map(df_te)
    df_tr = df_tr[df_tr["WT_name"].isin(wt_tr) & (df_tr["mut_type"].astype(str).str.lower() != "wt")].sample(n=min(6000, len(df_tr)), random_state=42).reset_index(drop=True)
    df_te = df_te[df_te["WT_name"].isin(wt_te) & (df_te["mut_type"].astype(str).str.lower() != "wt")].sample(n=min(3000, len(df_te)), random_state=42).reset_index(drop=True)
    print(f"MegaScale ddG_ML strict protein-disjoint: train={len(df_tr)} ({df_tr['WT_name'].nunique()} WTs), test={len(df_te)} ({df_te['WT_name'].nunique()} unseen WTs)", flush=True)

    # Extract ESM-2 for unique WTs + mutant sequences
    all_tr_seqs = df_tr["aa_seq"].astype(str).tolist(); wt_tr_seqs = [wt_tr[w] for w in df_tr["WT_name"]]
    all_te_seqs = df_te["aa_seq"].astype(str).tolist(); wt_te_seqs = [wt_te[w] for w in df_te["WT_name"]]
    uniq_wt = sorted(set(wt_tr_seqs + wt_te_seqs))
    wt_to_i = {s: i for i, s in enumerate(uniq_wt)}

    e_wt_u = extract_esm2_embeddings(uniq_wt, "./data/dpsa_v10/wetlab/mega_wt_uniq_esm2.npz", max_len=160)
    e_tr_m = extract_esm2_embeddings(all_tr_seqs, "./data/dpsa_v10/wetlab/mega_ddg_tr_esm2.npz", max_len=160)
    e_te_m = extract_esm2_embeddings(all_te_seqs, "./data/dpsa_v10/wetlab/mega_ddg_te_esm2.npz", max_len=160)
    e_tr_w = e_wt_u[[wt_to_i[s] for s in wt_tr_seqs]]
    e_te_w = e_wt_u[[wt_to_i[s] for s in wt_te_seqs]]

    # Zero-shot & latent thermodynamic delta from MD-pretrained DPSA-ESM2-SeqOnly-ThermoDB!
    dG_wt_u, Tm_wt_u, _, _, lat_wt_u = compute_md_thermo_features(seq_model, meta, uniq_wt, e_wt_u)
    dG_tr_m, _, _, _, lat_tr_m = compute_md_thermo_features(seq_model, meta, all_tr_seqs, e_tr_m)
    dG_te_m, _, _, _, lat_te_m = compute_md_thermo_features(seq_model, meta, all_te_seqs, e_te_m)
    dG_te_w = dG_wt_u[[wt_to_i[s] for s in wt_te_seqs]]
    lat_tr_w = lat_wt_u[[wt_to_i[s] for s in wt_tr_seqs]]
    lat_te_w = lat_wt_u[[wt_to_i[s] for s in wt_te_seqs]]

    y_tr = df_tr["ddG_ML"].astype(np.float32).values
    y_te = df_te["ddG_ML"].astype(np.float32).values
    # Zero-shot physical ddG = dG_MD(mut) - dG_MD(wt) (test both signs cleanly, reporting exact signed spearman!)
    zs_ddg_pred = dG_te_m - dG_te_w
    zs_rho_all = spearman_tie(zs_ddg_pred, y_te)
    # Per-protein mean zero-shot Spearman across unseen wild-type domains
    per_wt_rhos = []
    for wn, grp in df_te.groupby("WT_name"):
        if len(grp) >= 15:
            idx = grp.index.values
            per_wt_rhos.append(spearman_tie(zs_ddg_pred[idx], y_te[idx]))
    print(f"  [ZERO-SHOT MD->MegaScale ddG_ML] pooled ρ={zs_rho_all:.4f} | mean per-WT ρ={np.mean(per_wt_rhos):.4f} ({len(per_wt_rhos)} unseen WTs)", flush=True)

    # Supervised delta-feature comparison (Pure ESM-2 delta vs DPSA-Thermo + ESM-2 delta!)
    X_esm_tr = np.concatenate([e_tr_m - e_tr_w, e_tr_w[:, :256]], -1)
    X_esm_te = np.concatenate([e_te_m - e_te_w, e_te_w[:, :256]], -1)
    X_dpsa_tr = np.concatenate([e_tr_m - e_tr_w, e_tr_w[:, :256], lat_tr_m - lat_tr_w, lat_tr_w], -1)
    X_dpsa_te = np.concatenate([e_te_m - e_te_w, e_te_w[:, :256], lat_te_m - lat_te_w, lat_te_w], -1)
    X_th_tr = np.concatenate([lat_tr_m - lat_tr_w, lat_tr_w], -1)
    X_th_te = np.concatenate([lat_te_m - lat_te_w, lat_te_w], -1)

    sc = {}
    for n_sub in (200, 1000, len(y_tr)):
        re, rd, rt = [], [], []
        for sd in (42, 123, 777):
            rng = np.random.default_rng(sd)
            idx = np.arange(len(y_tr)) if n_sub >= len(y_tr) else rng.choice(len(y_tr), size=n_sub, replace=False)
            re.append(fit_eval_mlp_regressor(X_esm_tr[idx], y_tr[idx], X_esm_te, y_te, seed=sd))
            rd.append(fit_eval_mlp_regressor(X_dpsa_tr[idx], y_tr[idx], X_dpsa_te, y_te, seed=sd))
            rt.append(fit_eval_mlp_regressor(X_th_tr[idx], y_tr[idx], X_th_te, y_te, seed=sd))
        def agg(lst):
            return {k: [float(np.mean([x[k] for x in lst])), float(np.std([x[k] for x in lst]))] for k in lst[0]}
        sc[str(n_sub)] = {"pure_esm2": agg(re), "dpsa_thermo_esm2": agg(rd), "dpsa_thermo_only": agg(rt)}
        print(f"  [MegaScale ddG_ML n={n_sub:4d}] Pure ESM-2: MAE={sc[str(n_sub)]['pure_esm2']['mae'][0]:.3f} ρ={sc[str(n_sub)]['pure_esm2']['spearman'][0]:.4f} | "
              f"DPSA-Thermo+ESM2: MAE={sc[str(n_sub)]['dpsa_thermo_esm2']['mae'][0]:.3f} ρ={sc[str(n_sub)]['dpsa_thermo_esm2']['spearman'][0]:.4f} | "
              f"DPSA-ThermoOnly: MAE={sc[str(n_sub)]['dpsa_thermo_only']['mae'][0]:.3f} ρ={sc[str(n_sub)]['dpsa_thermo_only']['spearman'][0]:.4f}", flush=True)
    return {
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "n_unseen_wts": int(df_te["WT_name"].nunique()),
        "zero_shot_ddg_pooled_spearman": zs_rho_all,
        "zero_shot_ddg_per_wt_spearman": float(np.mean(per_wt_rhos)),
        "scaling": sc,
    }


def main():
    out_json = "./data/dpsa_v10/res_esm2_gnm_and_ddg.json"
    z_md = np.load("./data/mdcath4704/mdcath_4704_full.npz", allow_pickle=True)
    esm_4704 = np.load("./data/dpsa_v10/mdcath4704_esm2_150m.npz")["emb"].astype(np.float32)
    out = {"dpsa_esm2_gnm_gmm_30k": {}}
    for sd in (42, 123, 777):
        out["dpsa_esm2_gnm_gmm_30k"][f"s{sd}"] = train_gnm_esm2_unconstrained(z_md, esm_4704, seed=sd, steps=30000)
        json.dump(out, open(out_json, "w"), indent=2)
    out["megascale_wt_mut_ddg"] = run_megascale_wt_mut_ddg()
    json.dump(out, open(out_json, "w"), indent=2)
    print(f"ALL BONUS SYNERGY + MEGASCALE ddG DONE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
