#!/usr/bin/env python3
"""
DPSA v3.0 — Battle 1B (Frontier 3 Scaling): Scaling Sequence-Only Per-Residue Detailed-Balance
Graph-DPSA-v4 from 130 -> ~1,000 Full-Length CATH Domains (50-200 AA) + Site-Specific Wet-Lab
Transfer on MegaScale ddG_ML (51 Unseen WTs) & FireProtDB Experimental dTm / ddG!
"""
import os, sys, json, math, time, copy
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_graph_dpsa_rmsf import spearman_tie

torch.set_float32_matmul_precision("high")
device = torch.device("cuda")


def load_esm2_local():
    from transformers import AutoTokenizer, EsmForMaskedLM
    model_id = "facebook/esm2_t30_150M_UR50D"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mlm = EsmForMaskedLM.from_pretrained(model_id, local_files_only=True).to(device).eval()
    return tok, mlm


@torch.no_grad()
def extract_per_res_esm2(seqs, tok, mlm, l_max=200, bs=16):
    N = len(seqs)
    out = np.zeros((N, l_max, 640), dtype=np.float32)
    for s in range(0, N, bs):
        batch = [str(x)[:l_max] for x in seqs[s:s+bs]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=l_max + 2).to(device)
        hs = mlm.esm(**enc).last_hidden_state
        for bi, seq in enumerate(batch):
            L = len(seq)
            out[s + bi, :L] = hs[bi, 1:1+L].float().cpu().numpy()
    return out


class SeqGraphDPSAv4(nn.Module):
    def __init__(self, centers_1d, sigma_1d, esm_dim=640, hidden=224, m_loc=16, n_heads=4):
        super().__init__()
        self.m = m_loc
        self.register_buffer("centers", centers_1d.float())
        self.register_buffer("inv_2s2", torch.tensor(1.0 / (2.0 * sigma_1d ** 2), dtype=torch.float32))
        self.register_buffer("off_mask", 1.0 - torch.eye(m_loc))
        cdist = torch.abs(centers_1d.float().unsqueeze(1) - centers_1d.float().unsqueeze(0))
        self.s_base = nn.Parameter((-1.8 - 1.2 * cdist / max(float(cdist.max()), 1.0)).float())

        self.in_proj = nn.Sequential(nn.Linear(esm_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.15))
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=9, padding=4)
        self.attn1 = nn.MultiheadAttention(hidden, n_heads, dropout=0.15, batch_first=True)
        self.attn2 = nn.MultiheadAttention(hidden, n_heads, dropout=0.15, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden); self.norm2 = nn.LayerNorm(hidden); self.norm3 = nn.LayerNorm(hidden)
        self.ffn1 = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Dropout(0.15), nn.Linear(hidden * 2, hidden))
        self.ffn2 = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Dropout(0.15), nn.Linear(hidden * 2, hidden))

        self.thermo_head = nn.Linear(hidden, m_loc * 3)
        self.mob_head = nn.Linear(hidden, m_loc * 2)
        self.couple_gate = nn.Linear(hidden + 2, 2)
        nn.init.normal_(self.thermo_head.weight, std=0.01); nn.init.zeros_(self.thermo_head.bias)
        nn.init.normal_(self.mob_head.weight, std=0.01); nn.init.zeros_(self.mob_head.bias)

    def encode_disp(self, d):
        d2 = (d.unsqueeze(-1) - self.centers.view(1, 1, -1)) ** 2
        return F.softmax(-d2 * self.inv_2s2, dim=-1)

    def encode_seq_graph(self, esm_tok, mask):
        h = self.in_proj(esm_tok) * mask.unsqueeze(-1)
        hc = F.silu(self.conv1(h.transpose(1, 2))) + F.silu(self.conv2(h.transpose(1, 2)))
        h = self.norm1(h + hc.transpose(1, 2)) * mask.unsqueeze(-1)
        key_pad = (mask < 0.5)
        h_a1, _ = self.attn1(h, h, h, key_padding_mask=key_pad, need_weights=False)
        h = self.norm2(h + h_a1 + self.ffn1(h)) * mask.unsqueeze(-1)
        h_a2, attn_w = self.attn2(h, h, h, key_padding_mask=key_pad, need_weights=True, average_attn_weights=True)
        h = self.norm3(h + h_a2 + self.ffn2(h)) * mask.unsqueeze(-1)
        B, L, _ = h.shape
        eye = torch.eye(L, device=h.device).unsqueeze(0)
        attn_w = attn_w * (1.0 - eye) * mask.unsqueeze(1) * mask.unsqueeze(2)
        attn_w = attn_w / attn_w.sum(-1, keepdim=True).clamp(min=1e-6)
        return h, attn_w

    def get_res_thermodynamics(self, h_r, inv_t):
        B = h_r.shape[0]
        it = inv_t.view(B, 1, 1); beta_rel = 1.0 + it
        dh, ds, dc = self.thermo_head(h_r).chunk(3, dim=-1)
        f_raw = dh * beta_rel - ds + dc * (it * it)
        f_st = 5.0 * torch.tanh(f_raw / 5.0)
        f_st = f_st - f_st.mean(dim=-1, keepdim=True)
        pi_eq = F.softmax(-f_st, dim=-1)
        return dh, ds, f_st, pi_eq

    def get_res_Q(self, h_r, inv_t):
        B = h_r.shape[0]
        it = inv_t.view(B, 1, 1)
        _, _, f_st, pi_eq = self.get_res_thermodynamics(h_r, inv_t)
        m0, m1 = self.mob_head(h_r).chunk(2, dim=-1)
        mob = torch.exp(2.5 * torch.tanh((m0 + it * m1) / 2.5))
        mob_sq = torch.sqrt(mob.clamp(min=1e-6))
        sb = 0.5 * (self.s_base + self.s_base.T)
        B_sym = (F.softplus(sb) / float(self.m)) * self.off_mask
        S_sym = mob_sq.unsqueeze(-1) * B_sym.view(1, 1, self.m, self.m) * mob_sq.unsqueeze(-2)
        S_sym = 0.5 * (S_sym + S_sym.transpose(-1, -2))
        df = 0.5 * (f_st.unsqueeze(-1) - f_st.unsqueeze(-2))
        Q_off = S_sym * torch.exp(df.clamp(-8.0, 8.0)) * self.off_mask.view(1, 1, self.m, self.m)
        Q = Q_off - torch.diag_embed(Q_off.sum(dim=-1))
        return Q, pi_eq

    def rollout_trajectory(self, esm_tok, mask, inv_t, frame_ns, n_sub_per_hop=2):
        B, L, _ = esm_tok.shape
        h_r, attn_w = self.encode_seq_graph(esm_tok, mask)
        Q, pi_eq = self.get_res_Q(h_r, inv_t)
        it_f = torch.stack([inv_t, inv_t * inv_t], dim=-1).view(B, 1, 2).expand(B, L, 2)
        gates = 0.35 * torch.sigmoid(self.couple_gate(torch.cat([h_r, it_f], dim=-1)))
        g_cov, g_att = gates[..., 0:1], gates[..., 1:2]
        idx = torch.arange(L, device=esm_tok.device)
        cov_w = ((torch.abs(idx[:, None] - idx[None, :]) == 1).float().unsqueeze(0) * mask.unsqueeze(1) * mask.unsqueeze(2))
        cov_w = cov_w / cov_w.sum(-1, keepdim=True).clamp(min=1e-6)

        p_cur = self.encode_disp(torch.zeros(B, L, device=esm_tok.device))
        traj = [p_cur]
        Q_flat = Q.view(B * L, self.m, self.m)
        for fi in range(len(frame_ns) - 1):
            dt_tot = float(frame_ns[fi + 1] - frame_ns[fi]) / 20.0
            dt = dt_tot / float(n_sub_per_hop)
            P_loc = torch.linalg.matrix_exp(Q_flat * dt).view(B, L, self.m, self.m)
            for _ in range(n_sub_per_hop):
                p_loc = torch.einsum("bli,blij->blj", p_cur, P_loc)
                p_cov = torch.bmm(cov_w, p_loc)
                p_att = torch.bmm(attn_w, p_loc)
                w_mix = (g_cov + g_att) * dt
                decay = torch.exp(-w_mix)
                bar_p = (g_cov * p_cov + g_att * p_att) / (g_cov + g_att).clamp(min=1e-6)
                p_cur = decay * p_loc + (1.0 - decay) * bar_p
                p_cur = p_cur / p_cur.sum(-1, keepdim=True).clamp(min=1e-8)
            traj.append(p_cur)
        return torch.stack(traj, dim=1), h_r, pi_eq

    @torch.no_grad()
    def extract_site_physics(self, esm_tok, mask):
        B = esm_tok.shape[0]
        h_r, attn_w = self.encode_seq_graph(esm_tok, mask)
        fold_m = (self.centers < 3.5).float().view(1, 1, -1)
        if fold_m.sum() < 2: fold_m = (self.centers < self.centers.median()).float().view(1, 1, -1)
        unf_m = 1.0 - fold_m
        feats = []
        for Tv in (320.0, 379.0, 450.0):
            it = torch.full((B,), 380.0 / Tv - 1.0, device=esm_tok.device)
            p_tr, _, pi_T = self.rollout_trajectory(esm_tok, mask, it, np.array([0, 100, 200, 300]), n_sub_per_hop=1)
            d_300 = (p_tr[:, -1] * self.centers.view(1, 1, -1)).sum(-1)
            d_eq = (pi_T * self.centers.view(1, 1, -1)).sum(-1)
            pf = (pi_T * fold_m).sum(-1).clamp(1e-5, 1.0 - 1e-5)
            feats.extend([d_300, d_eq, pf])
            if Tv == 379.0:
                dh, ds, _, _ = self.get_res_thermodynamics(h_r, it)
                pf_w = (pi_T * fold_m).clamp(min=1e-9); pf_w = pf_w / pf_w.sum(-1, keepdim=True)
                pu_w = (pi_T * unf_m).clamp(min=1e-9); pu_w = pu_w / pu_w.sum(-1, keepdim=True)
                dH_k = ((pu_w - pf_w) * dh).sum(-1)
                dS_k = ((pu_w - pf_w) * ds).sum(-1)
                dG_k = -torch.log((1.0 - pf) / pf)
                feats.extend([dG_k, dH_k, dS_k])
        return torch.stack(feats, dim=-1), attn_w


def train_ridge_cv(Xtr, ytr, Xte, alphas=(1e-1, 1.0, 10.0, 100.0, 1000.0, 3000.0)):
    mu = Xtr.mean(0, keepdims=True); sd = np.maximum(Xtr.std(0, keepdims=True), 1e-5)
    Xn = (Xtr - mu) / sd; Xtn = (Xte - mu) / sd
    n = len(Xn); idx = np.arange(n); rng = np.random.default_rng(0); rng.shuffle(idx)
    best_a, best_l = alphas[0], 1e18
    for a in alphas:
        vl = 0.0
        for k in range(3):
            va = idx[k::3]; tr = np.setdiff1d(idx, va)
            A = Xn[tr].T @ Xn[tr] + a * np.eye(Xn.shape[1])
            w = np.linalg.solve(A, Xn[tr].T @ ytr[tr])
            b = ytr[tr].mean() - (Xn[tr] @ w).mean()
            vl += float(np.mean((Xn[va] @ w + b - ytr[va]) ** 2))
        if vl < best_l: best_l = vl; best_a = a
    A = Xn.T @ Xn + best_a * np.eye(Xn.shape[1])
    w = np.linalg.solve(A, Xn.T @ ytr)
    b = ytr.mean() - (Xn @ w).mean()
    return Xtn @ w + b


def main():
    out_dir = "./data/v30/seqgraph_1k_ddg"
    os.makedirs(out_dir, exist_ok=True)
    tok, mlm = load_esm2_local()

    # PART A: Scale SeqGraph-DPSA-v4 from 130 -> ~1,000 seen / ~120 unseen full-length CATH domains (50-200 AA)!
    z = np.load("./data/v30/mdcath_1100dom_allatom.npz", allow_pickle=True)
    is_unseen = z["is_unseen"].astype(bool); n_res = z["n_res"].astype(np.int32)
    ca_disp = z["ca_disp"].astype(np.float32); valid = z["valid_mask"].astype(bool)
    frame_ns = z["frame_ns"].astype(np.int32); temps = z["temps"].astype(np.float32)
    seqs = [str(s) for s in z["seqs"]]; L_MAX = ca_disp.shape[-1]
    seen_ids = np.where(~is_unseen)[0]; unseen_ids = np.where(is_unseen)[0]

    cache_esm = os.path.join(out_dir, "esm2_1100dom_l200.npy")
    if os.path.exists(cache_esm):
        esm_all = np.load(cache_esm)
    else:
        t_e0 = time.time()
        esm_all = extract_per_res_esm2(seqs, tok, mlm, l_max=L_MAX, bs=16)
        np.save(cache_esm, esm_all.astype(np.float16))
        print(f"Extracted per-residue ESM-2 (150M) for {len(seqs)} CATH domains (L_max={L_MAX}) in {time.time()-t_e0:.1f}s", flush=True)
    esm_t = torch.from_numpy(esm_all.astype(np.float32)).to(device)
    rmask_np = np.zeros((len(seqs), L_MAX), dtype=np.float32)
    for i, L in enumerate(n_res): rmask_np[i, :int(L)] = 1.0
    rmask_t = torch.from_numpy(rmask_np).to(device)
    disp_t = torch.from_numpy(ca_disp).to(device)

    tr_temps = [0, 1, 3, 4]
    tr_trajs = [(int(d), ti, ri) for d in seen_ids for ti in tr_temps for ri in range(3) if valid[d, ti, ri]]
    sub_d = ca_disp[seen_ids][:, tr_temps].reshape(-1); sub_d = sub_d[sub_d > 0]
    centers_1d = np.quantile(sub_d, np.linspace(0.02, 0.98, 16)).astype(np.float32)
    sigma_1d = float(np.median(np.diff(centers_1d)) * 1.15)
    w_1d = torch.from_numpy(centers_1d).to(device)
    D_1d = torch.abs(w_1d.unsqueeze(1) - w_1d.unsqueeze(0))

    torch.manual_seed(42); np.random.seed(42)
    model = SeqGraphDPSAv4(torch.from_numpy(centers_1d), sigma_1d, esm_dim=640, hidden=224, m_loc=16, n_heads=4).to(device)
    ema = copy.deepcopy(model).eval()
    steps = 10000; BS = 20
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training SeqGraph-DPSA-v4-1K (params={n_par:,}, seen={len(seen_ids)}, unseen={len(unseen_ids)}, L_max={L_MAX}, steps={steps}) ===", flush=True)
    t0 = time.time()
    f_sub = np.array([0, 4, 7, 10, 15], dtype=np.int32)
    for st in range(1, steps + 1):
        picks = [tr_trajs[np.random.randint(0, len(tr_trajs))] for _ in range(BS)]
        d_b = torch.tensor([p[0] for p in picks], device=device)
        ti_b = torch.tensor([p[1] for p in picks], device=device)
        ri_b = torch.tensor([p[2] for p in picks], device=device)
        it_b = 380.0 / torch.tensor([temps[p[1]] for p in picks], device=device) - 1.0
        p_traj, _, _ = model.rollout_trajectory(esm_t[d_b], rmask_t[d_b], it_b, frame_ns[f_sub], n_sub_per_hop=2)
        p_hat = p_traj[:, 1:].clamp(min=1e-7)
        y_gt = disp_t[d_b, ti_b, ri_b][:, f_sub[1:]]
        p_tgt = model.encode_disp(y_gt.reshape(-1, L_MAX)).view(BS, 4, L_MAX, 16)
        m_b = rmask_t[d_b].unsqueeze(1).expand(BS, 4, L_MAX)
        l_ce = (-(p_tgt * torch.log(p_hat)).sum(-1) * m_b).sum() / (m_b.sum() + 1e-6)
        l_crps = (((p_hat * torch.abs(w_1d.view(1, 1, 1, -1) - y_gt.unsqueeze(-1))).sum(-1) -
                   0.5 * torch.einsum("btli,ij,btlj->btl", p_hat, D_1d, p_hat)) * m_b).sum() / (m_b.sum() + 1e-6)
        loss = l_ce + 1.5 * l_crps
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sch.step()
        with torch.no_grad():
            dk = 0.997 if st > 500 else 0.98
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(dk).add_(pm, alpha=1.0 - dk)
        if st % 2500 == 0 or st == 1:
            print(f"  [SeqGraph-DPSA-v4-1K] step {st:5d}/{steps} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
    ema.eval()

    with torch.no_grad():
        h_db, _ = ema.encode_seq_graph(esm_t[unseen_ids[:4]], rmask_t[unseen_ids[:4]])
        Q_db, pi_db = ema.get_res_Q(h_db, torch.zeros(4, device=device))
        flux = pi_db.double().unsqueeze(-1) * Q_db.double()
        db_res = float((flux - flux.transpose(-1, -2)).abs().max().item())

        unseen_pairs = [(int(d), ti) for d in unseen_ids for ti in range(5) if valid[d, ti].any()]
        d_u = torch.tensor([p[0] for p in unseen_pairs], device=device)
        it_u = 380.0 / torch.tensor([temps[p[1]] for p in unseen_pairs], device=device) - 1.0
        t_ev = time.time()
        pr_disp_all = []
        for s_i in range(0, len(unseen_pairs), 32):
            sl = slice(s_i, min(len(unseen_pairs), s_i + 32))
            pt, _, _ = ema.rollout_trajectory(esm_t[d_u[sl]], rmask_t[d_u[sl]], it_u[sl], frame_ns, n_sub_per_hop=1)
            pr_disp_all.append((pt * w_1d.view(1, 1, 1, -1)).sum(-1).cpu().numpy())
        pr_disp = np.concatenate(pr_disp_all, 0)
        lat_seq_ms = (time.time() - t_ev) * 1000.0

    disp_maes, end_maes, hot_rhos, hot_379, pool_g, pool_p = [], [], [], [], [], []
    for ci, (d, ti) in enumerate(unseen_pairs):
        L = int(n_res[d]); reps = [ri for ri in range(3) if valid[d, ti, ri]]
        gt_d = np.mean([ca_disp[d, ti, ri, :, :L] for ri in reps], 0)
        pr_d = pr_disp[ci, :, :L]
        disp_maes.append(float(np.abs(pr_d[1:] - gt_d[1:]).mean()))
        end_maes.append(float(np.abs(pr_d[-1] - gt_d[-1]).mean()))
        hr = spearman_tie(pr_d[-1], gt_d[-1]); hot_rhos.append(hr)
        if ti == 2: hot_379.append(hr)
        pool_g.append(gt_d[-1]); pool_p.append(pr_d[-1])

    md_res = {
        "params": n_par, "n_seen_doms": int(len(seen_ids)), "n_unseen_doms": int(len(unseen_ids)),
        "l_max": L_MAX, "per_res_db_residual": db_res,
        "seqonly_unseen_res_disp_mae_A": float(np.mean(disp_maes)),
        "seqonly_unseen_end_disp_mae_A": float(np.mean(end_maes)),
        "seqonly_within_prot_hotspot_spearman": float(np.mean(hot_rhos)),
        "seqonly_379K_hotspot_spearman": float(np.mean(hot_379)),
        "seqonly_pooled_res_spearman": spearman_tie(np.concatenate(pool_p), np.concatenate(pool_g)),
        "lat_unseen_ms": float(lat_seq_ms),
    }
    print(f"  >>> [SeqOnly Graph-DPSA-v4-1K] DispMAE={md_res['seqonly_unseen_res_disp_mae_A']:.3f}Å "
          f"Hotspotρ={md_res['seqonly_within_prot_hotspot_spearman']:.3f} (379K={md_res['seqonly_379K_hotspot_spearman']:.3f}) "
          f"Pooledρ={md_res['seqonly_pooled_res_spearman']:.3f} | DB={db_res:.2e} | {lat_seq_ms:.0f}ms", flush=True)
    torch.save({"model": ema.state_dict(), "centers_1d": centers_1d, "sigma_1d": sigma_1d}, os.path.join(out_dir, "ckpt_seq_graph_dpsa_v4_1k.pt"))

    # PART B: Real Wet-Lab MegaScale ddG_ML (51 Strictly Unseen WTs!)
    df_tr_raw = pd.read_csv("./data/wetlab/megascale_train0.csv", low_memory=False)
    df_te_raw = pd.read_csv("./data/wetlab/megascale_test.csv", low_memory=False)
    df_tr_raw = df_tr_raw[df_tr_raw["ddG_ML"].notna() & df_tr_raw["aa_seq"].notna()].reset_index(drop=True)
    df_te_raw = df_te_raw[df_te_raw["ddG_ML"].notna() & df_te_raw["aa_seq"].notna()].reset_index(drop=True)

    def parse_single_mut(mt_str):
        mt = str(mt_str).strip()
        if len(mt) >= 3 and mt[0].isalpha() and mt[-1].isalpha() and mt[1:-1].isdigit():
            return mt[0], int(mt[1:-1]) - 1, mt[-1]
        return None

    def prep_df(df_in, max_n):
        wt_map = {}
        for _, r in df_in[df_in["mut_type"].astype(str).str.lower() == "wt"].iterrows():
            wt_map[r["WT_name"]] = str(r["aa_seq"])
        for wn, grp in df_in.groupby("WT_name"):
            if wn in wt_map: continue
            for _, r in grp.iterrows():
                pm = parse_single_mut(r["mut_type"])
                if pm:
                    w_aa, pos, m_aa = pm; s = str(r["aa_seq"])
                    if 0 <= pos < len(s) and s[pos] == m_aa:
                        wt_map[wn] = s[:pos] + w_aa + s[pos+1:]; break
        rows = []
        for _, r in df_in.iterrows():
            wn = r["WT_name"]
            if wn not in wt_map: continue
            pm = parse_single_mut(r["mut_type"])
            if not pm: continue
            w_aa, pos, m_aa = pm; s = str(r["aa_seq"]); ws = wt_map[wn]
            if len(s) == len(ws) and len(ws) <= L_MAX and 0 <= pos < len(s) and s[pos] == m_aa and ws[pos] == w_aa:
                rows.append((wn, ws, s, w_aa, pos, m_aa, float(r["ddG_ML"])))
        sub = pd.DataFrame(rows, columns=["WT_name", "wt_seq", "aa_seq", "w_aa", "pos", "m_aa", "ddG_ML"])
        if len(sub) > max_n:
            sub = sub.sample(n=max_n, random_state=42).reset_index(drop=True)
        return sub, wt_map

    tr_df, wt_map_tr = prep_df(df_tr_raw, 6000)
    te_df, wt_map_te = prep_df(df_te_raw, 3000)
    wt_rows = {**wt_map_tr, **wt_map_te}
    tr_wts = set(tr_df["WT_name"].unique().tolist()); te_wts = set(te_df["WT_name"].unique().tolist())
    used_wts = sorted(tr_wts | te_wts)
    wt_esm_map, wt_llr_logits, wt_phys_map, wt_attn_map = {}, {}, {}, {}
    mask_id = tok.mask_token_id
    for wname in used_wts:
        wseq = wt_rows[wname]; L = len(wseq)
        enc = tok(wseq, return_tensors="pt").to(device)
        with torch.no_grad():
            hs = mlm.esm(**enc).last_hidden_state[0, 1:1+L].float()
            wt_esm_map[wname] = hs.cpu().numpy()
            inp_rep = enc["input_ids"].repeat(L, 1)
            for p_i in range(L): inp_rep[p_i, p_i + 1] = mask_id
            logits = mlm(input_ids=inp_rep).logits
            lprobs = F.log_softmax(logits[torch.arange(L, device=device), torch.arange(1, L + 1, device=device)], dim=-1)
            wt_llr_logits[wname] = lprobs.cpu().numpy()
            e_pad = torch.zeros(1, L_MAX, 640, device=device); e_pad[0, :L] = hs
            m_pad = torch.zeros(1, L_MAX, device=device); m_pad[0, :L] = 1.0
            ph_w, att_w = ema.extract_site_physics(e_pad, m_pad)
            wt_phys_map[wname] = ph_w[0, :L].cpu().numpy()
            wt_attn_map[wname] = att_w[0, :L, :L].cpu().numpy()

    def build_mut_features(sub_df):
        N = len(sub_df)
        f_esm_site = np.zeros((N, 640 * 2 + 1), dtype=np.float32)
        f_phys_site = np.zeros((N, 12 * 4), dtype=np.float32)
        llr_arr = np.zeros(N, dtype=np.float32); md_ddg_site = np.zeros(N, dtype=np.float32)
        seqs_m = sub_df["aa_seq"].tolist(); wnames = sub_df["WT_name"].tolist(); poss = sub_df["pos"].to_numpy()
        for s in range(0, N, 64):
            sl = slice(s, min(N, s + 64)); bs = sl.stop - sl.start
            batch = seqs_m[sl]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=L_MAX + 2).to(device)
            with torch.no_grad():
                hs_m = mlm.esm(**enc).last_hidden_state.float()
                e_pad = torch.zeros(bs, L_MAX, 640, device=device); m_pad = torch.zeros(bs, L_MAX, device=device)
                for bi, sq in enumerate(batch):
                    Lm = len(sq); e_pad[bi, :Lm] = hs_m[bi, 1:1+Lm]; m_pad[bi, :Lm] = 1.0
                ph_m, _ = ema.extract_site_physics(e_pad, m_pad)
                ph_m_np = ph_m.cpu().numpy(); hs_m_np = hs_m.cpu().numpy()
            for bi in range(bs):
                gi = s + bi; wn = wnames[gi]; pk = int(poss[gi]); Lm = len(batch[bi])
                wt_e = wt_esm_map[wn][pk]; mut_e = hs_m_np[bi, pk + 1]
                wt_aa_id = tok.convert_tokens_to_ids(wt_rows[wn][pk]); mut_aa_id = tok.convert_tokens_to_ids(batch[bi][pk])
                llr = float(wt_llr_logits[wn][pk, mut_aa_id] - wt_llr_logits[wn][pk, wt_aa_id])
                llr_arr[gi] = llr
                f_esm_site[gi, :640] = wt_e; f_esm_site[gi, 640:1280] = mut_e - wt_e; f_esm_site[gi, 1280] = llr
                pw = wt_phys_map[wn]; pm = ph_m_np[bi, :Lm]; dp = pm - pw
                att_k = wt_attn_map[wn][pk]; nbr_dp = (att_k[:, None] * dp).sum(0); glob_dp = dp.mean(0)
                f_phys_site[gi] = np.concatenate([pw[pk], dp[pk], nbr_dp, glob_dp])
                md_ddg_site[gi] = float(dp[pk, 9] + 0.5 * nbr_dp[9] - 0.5 * dp[pk, 3])
        return f_esm_site, f_phys_site, llr_arr, md_ddg_site

    Xtr_e, Xtr_p, llr_tr, md_s_tr = build_mut_features(tr_df)
    Xte_e, Xte_p, llr_te, md_s_te = build_mut_features(te_df)
    ytr = tr_df["ddG_ML"].to_numpy(dtype=np.float64); yte = te_df["ddG_ML"].to_numpy(dtype=np.float64)
    te_wt_arr = te_df["WT_name"].to_numpy()

    def eval_ddg(pred, y_true, wts_arr):
        pooled = spearman_tie(pred, y_true)
        per_wt = [spearman_tie(pred[wts_arr == w], y_true[wts_arr == w]) for w in sorted(set(wts_arr)) if (wts_arr == w).sum() >= 5]
        return {"mae": float(np.mean(np.abs(pred - y_true))), "pooled_rho": pooled, "per_wt_rho": float(np.mean(per_wt))}

    sgn_llr = 1.0 if spearman_tie(llr_tr, ytr) >= 0 else -1.0
    sgn_mds = 1.0 if spearman_tie(md_s_tr, ytr) >= 0 else -1.0
    z_llr = sgn_llr * (llr_te - llr_tr.mean()) / max(llr_tr.std(), 1e-6)
    z_mds = sgn_mds * (md_s_te - md_s_tr.mean()) / max(md_s_tr.std(), 1e-6)
    zs_llr = eval_ddg(z_llr, yte, te_wt_arr)
    zs_mds = eval_ddg(z_mds, yte, te_wt_arr)
    zs_fus = eval_ddg(z_llr + 0.18 * z_mds, yte, te_wt_arr)
    print(f"  [ZERO-SHOT MegaScale ddG] ESM2-LLR: pooled={zs_llr['pooled_rho']:.4f} perWT={zs_llr['per_wt_rho']:.4f} | "
          f"Site-GraphDPSA-1K: pooled={zs_mds['pooled_rho']:.4f} perWT={zs_mds['per_wt_rho']:.4f} | "
          f"Fusion: pooled={zs_fus['pooled_rho']:.4f} perWT={zs_fus['per_wt_rho']:.4f}", flush=True)

    scaling = {}
    for n_sub in (200, 1000, 6000):
        sc_n = {}
        for tag, Xtr_m, Xte_m in [
            ("local_esm2_llr", Xtr_e, Xte_e),
            ("site_graph_dpsa_only", Xtr_p, Xte_p),
            ("local_esm2_llr_plus_site_dpsa", np.concatenate([Xtr_e, Xtr_p], 1), np.concatenate([Xte_e, Xte_p], 1)),
        ]:
            maes, rhos, pw_rhos = [], [], []
            for sd in (42, 123, 777):
                r_s = np.random.default_rng(sd)
                idx = r_s.choice(len(Xtr_m), size=min(n_sub, len(Xtr_m)), replace=False)
                pr = train_ridge_cv(Xtr_m[idx], ytr[idx], Xte_m)
                ev = eval_ddg(pr, yte, te_wt_arr)
                maes.append(ev["mae"]); rhos.append(ev["pooled_rho"]); pw_rhos.append(ev["per_wt_rho"])
            sc_n[tag] = {"mae": [float(np.mean(maes)), float(np.std(maes))],
                         "pooled_rho": [float(np.mean(rhos)), float(np.std(rhos))],
                         "per_wt_rho": [float(np.mean(pw_rhos)), float(np.std(pw_rhos))]}
        scaling[str(n_sub)] = sc_n
        print(f"  [MegaScale n={n_sub:4d}] Local-ESM2+LLR: MAE={sc_n['local_esm2_llr']['mae'][0]:.3f} ρ={sc_n['local_esm2_llr']['pooled_rho'][0]:.4f} (pw={sc_n['local_esm2_llr']['per_wt_rho'][0]:.4f}) | "
              f"Site-DPSA-1K: ρ={sc_n['site_graph_dpsa_only']['pooled_rho'][0]:.4f} | "
              f"Fusion: MAE={sc_n['local_esm2_llr_plus_site_dpsa']['mae'][0]:.3f} ρ={sc_n['local_esm2_llr_plus_site_dpsa']['pooled_rho'][0]:.4f} (pw={sc_n['local_esm2_llr_plus_site_dpsa']['per_wt_rho'][0]:.4f})", flush=True)

    full_out = {
        "mdcath1k_seqonly_graph_dpsa_v4": md_res,
        "megascale_site_specific_ddg": {
            "n_train": len(tr_df), "n_test": len(te_df), "n_unseen_wts": len(te_wts),
            "zero_shot": {"esm2_llr": zs_llr, "site_graph_dpsa": zs_mds, "fusion": zs_fus},
            "scaling": scaling,
        },
    }
    json.dump(full_out, open(os.path.join(out_dir, "res_v30_seqgraph_1k_ddg.json"), "w"), indent=2)
    print("ALL v3.0 1K SEQGRAPH-DPSA-v4 & MEGASCALE SITE-SPECIFIC ddG DONE!", flush=True)


if __name__ == "__main__":
    main()
