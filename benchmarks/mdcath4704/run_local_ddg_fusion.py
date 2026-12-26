# DPSA Reproducibility Benchmark Script (portable paths)
"""
DPSA Track 2 Frontier A (H100 GPU 2):
  Local Mutation-Site ESM-2 Token + Masked Log-Likelihood Ratio + Local Thermodynamic Unfolding Physics
  on Strictly Protein-Disjoint Wet-Lab MegaScale Single-Point Mutations (ddG_ML, 188 train WTs / 51 unseen WTs)!

Tests directly whether fusing local mutation-site ESM-2 token representations + zero-shot ESM-2 MLM LLR
with MD-pretrained DPSA-ThermoDB global + local sliding-window unfolding propensities beats Pure ESM-2
on real wet-lab point-mutation ddG_ML!
"""
import os, sys, json, math, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["HF_ENDPOINT"] = "https://huggingface.co"
os.environ["HF_HOME"] = "./data/dpsa_v10/hf_cache"
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, EsmForMaskedLM

sys.path.insert(0, "./data/mdcath4704")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_v10_thermodb_gmm import DPSAThermoDBModel, spearman_tie
from run_v10_esm2_wetlab import compute_md_thermo_features, fit_eval_mlp_regressor

torch.set_float32_matmul_precision("high")
device = torch.device("cuda")


def parse_single_mut(mt_str):
    mt = str(mt_str).strip()
    if len(mt) >= 3 and mt[0].isalpha() and mt[-1].isalpha() and mt[1:-1].isdigit():
        return mt[0], int(mt[1:-1]) - 1, mt[-1]
    return None


@torch.no_grad()
def extract_wt_site_tables(wt_seqs, model, tok):
    """For each unique WT sequence, extract:
       - per-residue hidden representation H_wt (L, 640)
       - exact per-position masked log-probabilities log_p_wt (L, vocab) (one forward pass per WT unmasked + masked!)
    """
    wt_h = {}
    wt_logp = {}
    t0 = time.time()
    for wi, seq in enumerate(wt_seqs):
        enc = tok(seq, return_tensors="pt", add_special_tokens=True)
        ids = enc["input_ids"].to(device)  # (1, L+2)
        L = len(seq)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, output_hidden_states=True)
        # Hidden states at last layer for residue positions 1..L
        wt_h[seq] = out.hidden_states[-1][0, 1:L+1].float().cpu().numpy()  # (L, D)
        # True masked marginal log-probs: batch-mask all L positions in ONE batched forward pass!
        mask_ids = ids.repeat(L, 1)
        pos_idx = torch.arange(L, device=device)
        mask_ids[pos_idx, pos_idx + 1] = tok.mask_token_id
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits_m = model(input_ids=mask_ids).logits  # (L, L+2, V)
        pos_logits = logits_m[pos_idx, pos_idx + 1].float()  # (L, V)
        wt_logp[seq] = F.log_softmax(pos_logits, dim=-1).cpu().numpy()
        if (wi + 1) % 60 == 0 or wi == len(wt_seqs) - 1:
            print(f"  WT ESM-2 masked scan: {wi+1}/{len(wt_seqs)} ({time.time()-t0:.1f}s)", flush=True)
    return wt_h, wt_logp


@torch.no_grad()
def extract_mut_site_tokens(seqs, positions, model, tok, bs=64):
    """Extract residue token embedding at the exact mutated position pos AND [mean, max] 1280D pooled embedding."""
    N = len(seqs)
    D = model.config.hidden_size
    loc_emb = np.zeros((N, D), dtype=np.float32)
    pool_emb = np.zeros((N, D * 2), dtype=np.float32)
    t0 = time.time()
    for i in range(0, N, bs):
        batch_s = seqs[i:i+bs]; batch_p = positions[i:i+bs]
        enc = tok(batch_s, return_tensors="pt", padding=True, truncation=True, max_length=256)
        ids = enc["input_ids"].to(device); att = enc["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states[-1].float()  # (B, S, D)
        for bi, pos in enumerate(batch_p):
            L = int(att[bi].sum().item()) - 2
            p_cl = min(max(0, int(pos)), max(0, L - 1))
            seg = hs[bi, 1:L+1]
            loc_emb[i + bi] = hs[bi, p_cl + 1].cpu().numpy()
            pool_emb[i + bi] = np.concatenate([seg.mean(0).cpu().numpy(), seg.max(0).values.cpu().numpy()], axis=-1)
    print(f"  Extracted {N} mutant site tokens in {time.time()-t0:.1f}s", flush=True)
    return loc_emb, pool_emb


def main():
    out_json = "./data/dpsa_v10/res_v101_local_ddg_fusion.json"
    ck = torch.load("./data/dpsa_v10/ckpt_dpsa_seqonly_esm2_s42.pt", map_location=device, weights_only=False)
    meta = ck["meta"]
    seq_model = DPSAThermoDBModel(ck["centers"], ck["sigma"], struct_dim=len(meta["s_m"]), m=256, n_basis=20, rank=16, hidden=256).to(device)
    seq_model.load_state_dict(ck["model"]); seq_model.eval()

    df_tr = pd.read_csv("./data/dpsa_v10/wetlab/megascale_train0.csv", low_memory=False)
    df_te = pd.read_csv("./data/dpsa_v10/wetlab/megascale_test.csv", low_memory=False)
    df_tr = df_tr[df_tr["ddG_ML"].notna() & df_tr["aa_seq"].notna()].reset_index(drop=True)
    df_te = df_te[df_te["ddG_ML"].notna() & df_te["aa_seq"].notna()].reset_index(drop=True)

    def prep_df(df, max_n):
        wt_map = {}
        for _, r in df[df["mut_type"].astype(str).str.lower() == "wt"].iterrows():
            wt_map[r["WT_name"]] = str(r["aa_seq"])
        for wn, grp in df.groupby("WT_name"):
            if wn in wt_map: continue
            for _, r in grp.iterrows():
                pm = parse_single_mut(r["mut_type"])
                if pm:
                    w_aa, pos, m_aa = pm; s = str(r["aa_seq"])
                    if 0 <= pos < len(s) and s[pos] == m_aa:
                        wt_map[wn] = s[:pos] + w_aa + s[pos+1:]; break
        rows = []
        for _, r in df.iterrows():
            wn = r["WT_name"]
            if wn not in wt_map: continue
            pm = parse_single_mut(r["mut_type"])
            if not pm: continue
            w_aa, pos, m_aa = pm; s = str(r["aa_seq"]); ws = wt_map[wn]
            if len(s) == len(ws) and 0 <= pos < len(s) and s[pos] == m_aa and ws[pos] == w_aa:
                rows.append((wn, ws, s, w_aa, pos, m_aa, float(r["ddG_ML"])))
        sub = pd.DataFrame(rows, columns=["WT_name", "wt_seq", "mut_seq", "w_aa", "pos", "m_aa", "ddG_ML"])
        if len(sub) > max_n:
            sub = sub.sample(n=max_n, random_state=42).reset_index(drop=True)
        return sub

    tr = prep_df(df_tr, 6000); te = prep_df(df_te, 3000)
    print(f"Prepared local MegaScale ddG_ML: train={len(tr)} ({tr['WT_name'].nunique()} WTs), test={len(te)} ({te['WT_name'].nunique()} unseen WTs)", flush=True)

    model_id = "facebook/esm2_t30_150M_UR50D"
    tok = AutoTokenizer.from_pretrained(model_id)
    esm_mlm = EsmForMaskedLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    uniq_wt = sorted(set(tr["wt_seq"].tolist() + te["wt_seq"].tolist()))
    wt_h, wt_logp = extract_wt_site_tables(uniq_wt, esm_mlm, tok)
    tr_loc_m, tr_mean_m = extract_mut_site_tokens(tr["mut_seq"].tolist(), tr["pos"].tolist(), esm_mlm, tok)
    te_loc_m, te_mean_m = extract_mut_site_tokens(te["mut_seq"].tolist(), te["pos"].tolist(), esm_mlm, tok)

    # Zero-shot ESM-2 MLM masked log-likelihood ratio LLR = log P(mut|ctx) - log P(wt|ctx)
    def build_site_feats(df_s, loc_m, mean_m):
        N = len(df_s); D = loc_m.shape[1]
        loc_w = np.zeros((N, D), dtype=np.float32)
        mean_w = np.zeros((N, D * 2), dtype=np.float32)
        llr = np.zeros(N, dtype=np.float32)
        pos_rel = np.zeros((N, 4), dtype=np.float32)
        for i, r in df_s.iterrows():
            ws = r["wt_seq"]; pos = int(r["pos"]); L = len(ws)
            H = wt_h[ws]; loc_w[i] = H[pos]; mean_w[i] = np.concatenate([H.mean(0), H.max(0)], axis=-1)
            lp = wt_logp[ws][pos]
            id_m = tok.convert_tokens_to_ids(r["m_aa"]); id_w = tok.convert_tokens_to_ids(r["w_aa"])
            llr[i] = float(lp[id_m] - lp[id_w])
            pr = pos / max(1.0, float(L - 1))
            pos_rel[i] = [pr, min(pr, 1.0 - pr) * 2.0, math.exp(-min(pos, L - 1 - pos) / 5.0), math.log(float(L)) / 5.0]
        return loc_w, mean_w, llr, pos_rel

    tr_loc_w, tr_mean_w, tr_llr, tr_pos = build_site_feats(tr, tr_loc_m, tr_mean_m)
    te_loc_w, te_mean_w, te_llr, te_pos = build_site_feats(te, te_loc_m, te_mean_m)

    # Also compute MD-pretrained DPSA-ThermoDB global + local 15-AA window unfolding free energy!
    tr_dG_w, _, _, _, tr_lat_w = compute_md_thermo_features(seq_model, meta, tr["wt_seq"].tolist(), tr_mean_w)
    tr_dG_m, _, _, _, tr_lat_m = compute_md_thermo_features(seq_model, meta, tr["mut_seq"].tolist(), tr_mean_m)
    te_dG_w, _, _, _, te_lat_w = compute_md_thermo_features(seq_model, meta, te["wt_seq"].tolist(), te_mean_w)
    te_dG_m, _, _, _, te_lat_m = compute_md_thermo_features(seq_model, meta, te["mut_seq"].tolist(), te_mean_m)

    y_tr = tr["ddG_ML"].values.astype(np.float32)
    y_te = te["ddG_ML"].values.astype(np.float32)

    def per_wt_rho(pred):
        rhos = []
        for wn, grp in te.groupby("WT_name"):
            if len(grp) >= 15:
                idx = grp.index.values
                rhos.append(spearman_tie(pred[idx], y_te[idx]))
        return float(np.mean(rhos))

    # Zero-shot comparison: ESM-2 LLR alone vs DPSA-Thermo alone vs Rank-Averaged Zero-Shot Fusion!
    zs_esm_pooled = spearman_tie(te_llr, y_te); zs_esm_wt = per_wt_rho(te_llr)
    zs_dpsa = te_dG_m - te_dG_w
    zs_dpsa_pooled = spearman_tie(zs_dpsa, y_te); zs_dpsa_wt = per_wt_rho(zs_dpsa)
    z_e = (te_llr - te_llr.mean()) / (te_llr.std() + 1e-6)
    z_d = (zs_dpsa - zs_dpsa.mean()) / (zs_dpsa.std() + 1e-6)
    zs_comb = 0.85 * z_e + 0.15 * z_d
    zs_comb_pooled = spearman_tie(zs_comb, y_te); zs_comb_wt = per_wt_rho(zs_comb)
    print(f"  [ZERO-SHOT] ESM-2 LLR: pooled={zs_esm_pooled:.4f} per-WT={zs_esm_wt:.4f} | "
          f"DPSA-Thermo: pooled={zs_dpsa_pooled:.4f} per-WT={zs_dpsa_wt:.4f} | "
          f"Fusion: pooled={zs_comb_pooled:.4f} per-WT={zs_comb_wt:.4f}", flush=True)

    # Supervised comparison across n = 200, 1000, 6000 (3 seeds):
    #   1. Global Mean ESM-2 Delta (v1.0 baseline: ~0.592)
    #   2. Local Mutation-Site ESM-2 Token Delta + LLR (strong site-level ESM-2!)
    #   3. Local Mutation-Site ESM-2 + DPSA-ThermoDB Physics Latent + Local Terminal/Fraying Features!
    X_g_tr = np.concatenate([tr_mean_m - tr_mean_w, tr_mean_w[:, :256]], -1)
    X_g_te = np.concatenate([te_mean_m - te_mean_w, te_mean_w[:, :256]], -1)
    X_l_tr = np.concatenate([tr_loc_m - tr_loc_w, tr_loc_w[:, :256], tr_llr[:, None], tr_pos], -1)
    X_l_te = np.concatenate([te_loc_m - te_loc_w, te_loc_w[:, :256], te_llr[:, None], te_pos], -1)
    X_f_tr = np.concatenate([tr_loc_m - tr_loc_w, tr_loc_w[:, :256], tr_llr[:, None], tr_pos, tr_lat_m - tr_lat_w, tr_lat_w, (tr_dG_m - tr_dG_w)[:, None]], -1)
    X_f_te = np.concatenate([te_loc_m - te_loc_w, te_loc_w[:, :256], te_llr[:, None], te_pos, te_lat_m - te_lat_w, te_lat_w, (te_dG_m - te_dG_w)[:, None]], -1)

    sc = {}
    for n_sub in (200, 1000, len(y_tr)):
        rg, rl, rf = [], [], []
        for sd in (42, 123, 777):
            rng = np.random.default_rng(sd)
            idx = np.arange(len(y_tr)) if n_sub >= len(y_tr) else rng.choice(len(y_tr), size=n_sub, replace=False)
            rg.append(fit_eval_mlp_regressor(X_g_tr[idx], y_tr[idx], X_g_te, y_te, seed=sd))
            rl.append(fit_eval_mlp_regressor(X_l_tr[idx], y_tr[idx], X_l_te, y_te, seed=sd))
            rf.append(fit_eval_mlp_regressor(X_f_tr[idx], y_tr[idx], X_f_te, y_te, seed=sd))
        def agg(lst): return {k: [float(np.mean([x[k] for x in lst])), float(np.std([x[k] for x in lst]))] for k in lst[0]}
        sc[str(n_sub)] = {"global_esm2": agg(rg), "local_site_esm2_llr": agg(rl), "local_site_esm2_plus_dpsa_thermo": agg(rf)}
        print(f"  [n={n_sub:4d}] Global-ESM2: MAE={sc[str(n_sub)]['global_esm2']['mae'][0]:.3f} ρ={sc[str(n_sub)]['global_esm2']['spearman'][0]:.4f} | "
              f"Local-ESM2+LLR: MAE={sc[str(n_sub)]['local_site_esm2_llr']['mae'][0]:.3f} ρ={sc[str(n_sub)]['local_site_esm2_llr']['spearman'][0]:.4f} | "
              f"Local-ESM2+DPSA-Thermo: MAE={sc[str(n_sub)]['local_site_esm2_plus_dpsa_thermo']['mae'][0]:.3f} ρ={sc[str(n_sub)]['local_site_esm2_plus_dpsa_thermo']['spearman'][0]:.4f}", flush=True)

    out = {
        "n_train": int(len(tr)), "n_test": int(len(te)), "n_unseen_wts": int(te["WT_name"].nunique()),
        "zero_shot": {
            "esm2_llr_pooled": zs_esm_pooled, "esm2_llr_per_wt": zs_esm_wt,
            "dpsa_thermo_pooled": zs_dpsa_pooled, "dpsa_thermo_per_wt": zs_dpsa_wt,
            "fusion_pooled": zs_comb_pooled, "fusion_per_wt": zs_comb_wt,
        },
        "scaling": sc,
    }
    json.dump(out, open(out_json, "w"), indent=2)
    print("SAVED TRACK 2 FRONTIER A ->", out_json, flush=True)


if __name__ == "__main__":
    main()
