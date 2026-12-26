# DPSA Reproducibility Benchmark Script (portable paths)
"""
DPSA Track 2 Frontier B (H100 GPU 3):
  DPSA-SE3-CrossProt-3D v2 — Higher-Capacity (dim=192, depth=6, n_heads=6) Strictly SE(3)-Equivariant
  Cross-Protein 3D Backbone Flow Decoder + 65-Step GPU Backbone Stereochemical Projection (target < 0.015 A
  backbone bond MAE & < 3.1 A 3D RMSD across ALL 36 zero-homolog unseen CATH domains), saving reusable .pt checkpoint!
"""
import os, sys, json, math, time, copy
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_v10_graph_dpsa_rmsf import GraphDPSAv3Residue, build_residue_features, spearman_tie
from train_v10_se3_crossprot_3d import (
    bb_to_frames, rodrigues_exp, frames_to_bb, backbone_geom_project_gpu,
    SE3CrossProtFrameFlow, kabsch_rmsd_masked, write_backbone_pdb,
)

torch.set_float32_matmul_precision("high")
device = torch.device("cuda")


def main():
    out_dir = "./data/dpsa_v10/se3_crossprot_v2"
    os.makedirs(out_dir, exist_ok=True)
    z = np.load("./data/dpsa_v10/mdcath_150dom_3d_rmsf.npz", allow_pickle=True)
    is_unseen = z["is_unseen"].astype(bool)
    n_res = z["n_res"].astype(np.int32)
    struct80 = z["struct80"].astype(np.float32)
    ref_bb = z["ref_bb"].astype(np.float32)       # (N, 96, 4, 3)
    bb_traj = z["bb_traj"].astype(np.float32)     # (N, 5, 3, 16, 96, 4, 3)
    ca_disp = z["ca_disp"].astype(np.float32)
    dssp = z["dssp"].astype(np.int8)
    valid = z["valid_mask"].astype(bool)
    gnm_diag = z["gnm_diag"].astype(np.float32)
    deg_nat = z["deg_nat"].astype(np.float32)
    res_rco = z["res_rco"].astype(np.float32)
    aa_idx = z["aa_idx"].astype(np.int8)
    nat_adj = z["nat_adj"].astype(np.float32)
    frame_ns = z["frame_ns"].astype(np.int32)
    temps = z["temps"].astype(np.float32)
    dom_names = z["dom_names"]; seqs = z["seqs"]

    tert_adj = nat_adj / np.maximum(nat_adj.sum(axis=-1, keepdims=True), 1.0)
    rf_np, rmask_np, cov_adj = build_residue_features(aa_idx, dssp[:, 0, 0, 0, :], gnm_diag, deg_nat, res_rco, n_res)
    seen_ids = np.where(~is_unseen)[0]; unseen_ids = np.where(is_unseen)[0]

    ck_g = torch.load("./data/dpsa_v10/ckpt_graph_dpsa_v3.pt", map_location=device, weights_only=False)
    s80_n = (struct80 - ck_g["s80_m"]) / ck_g["s80_s"]
    gdpsa = GraphDPSAv3Residue(torch.from_numpy(ck_g["centers"]), ck_g["sigma_1d"]).to(device)
    gdpsa.load_state_dict(ck_g["state_dict"]); gdpsa.eval()
    for p in gdpsa.parameters(): p.requires_grad_(False)

    rf_t = torch.from_numpy(rf_np).to(device); rmask_t = torch.from_numpy(rmask_np).to(device)
    cov_t = torch.from_numpy(cov_adj).to(device); tert_t = torch.from_numpy(tert_adj).to(device)
    s80_t = torch.from_numpy(s80_n).to(device); nat_t = torch.from_numpy(nat_adj).to(device)
    ref_bb_t = torch.from_numpy(ref_bb).to(device)
    bb_t = torch.from_numpy(bb_traj).to(device); disp_t = torch.from_numpy(ca_disp).to(device)

    # Exact ideal local backbone coordinates from training crystals
    R0_all, t0_all = bb_to_frames(ref_bb_t)
    with torch.no_grad():
        off_acc = torch.zeros(4, 3, device=device); cnt = 0
        for d in seen_ids:
            L = int(n_res[d])
            diff = ref_bb_t[d, :L] - t0_all[d, :L].unsqueeze(1)
            loc = torch.einsum("lji,laj->lai", R0_all[d, :L], diff)
            off_acc += loc.sum(0); cnt += L
        local_atoms = (off_acc / float(cnt)).float()
        local_atoms[1] = 0.0

    tr_temps = [0, 1, 3, 4]
    tr_trajs = [(int(d), ti, ri) for d in seen_ids for ti in tr_temps for ri in range(3) if valid[d, ti, ri]]

    torch.manual_seed(42); np.random.seed(42)
    se3_v2 = SE3CrossProtFrameFlow(cond_dim=64, dim=192, depth=6, n_heads=6).to(device)
    se3_ema = copy.deepcopy(se3_v2).eval()
    opt = torch.optim.AdamW(se3_v2.parameters(), lr=6e-4, weight_decay=2e-4)
    steps = 12000
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    n_par = sum(p.numel() for p in se3_v2.parameters())
    print(f"Training DPSA-SE3-CrossProt-3D v2 (dim=192, depth=6, params={n_par:,}, steps={steps})...", flush=True)
    t0_w = time.time()
    for st in range(1, steps + 1):
        picks = [tr_trajs[np.random.randint(0, len(tr_trajs))] for _ in range(24)]
        d_b = torch.tensor([p[0] for p in picks], device=device)
        ti_b = torch.tensor([p[1] for p in picks], device=device)
        ri_b = torch.tensor([p[2] for p in picks], device=device)
        fi_b = torch.randint(1, 16, (24,), device=device)
        it_b = 380.0 / torch.tensor([temps[p[1]] for p in picks], device=device) - 1.0
        R0_b, t0_b = R0_all[d_b], t0_all[d_b]
        R1, t1 = bb_to_frames(bb_t[d_b, ti_b, ri_b, fi_b])
        msk_b = rmask_t[d_b]
        with torch.no_grad():
            p_r = gdpsa.encode_disp(disp_t[d_b, ti_b, ri_b, fi_b])
            p_glob = (p_r * msk_b.unsqueeze(-1)).sum(1, keepdim=True) / msk_b.sum(1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
            p_glob = p_glob.expand_as(p_r)
            it_f = torch.stack([it_b, it_b * it_b], dim=-1).unsqueeze(1).expand(24, 96, 2)
            cond_r = torch.cat([rf_t[d_b], p_r, p_glob, it_f], dim=-1)

        t_init = t0_b + torch.randn_like(t0_b) * 3.5
        R_init = torch.matmul(R0_b, rodrigues_exp(torch.randn_like(t0_b) * 0.45))
        s = torch.rand(24, device=device); s3 = s.view(24, 1, 1)
        t_s = (1.0 - s3) * t_init + s3 * t1
        R_rel = torch.matmul(R_init.transpose(-1, -2), R1)
        tr_r = ((R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2] - 1.0) * 0.5).clamp(-0.9999, 0.9999)
        ang = torch.acos(tr_r)
        skew = torch.stack([R_rel[..., 2, 1] - R_rel[..., 1, 2], R_rel[..., 0, 2] - R_rel[..., 2, 0], R_rel[..., 1, 0] - R_rel[..., 0, 1]], -1)
        fac = torch.where(ang > 1e-4, ang / (2.0 * torch.sin(ang).clamp(min=1e-5)), torch.full_like(ang, 0.5))
        w_rel = skew * fac.unsqueeze(-1)
        R_s = torch.matmul(R_init, rodrigues_exp(s3 * w_rel))

        vt_pred, vw_pred = se3_v2(R_s, t_s, R0_b, t0_b, cond_r, nat_t[d_b], msk_b, s)
        vt_tgt = (t1 - t_init) / 10.0
        m_den = msk_b.sum() * 3.0 + 1e-6
        l_t = (((vt_pred - vt_tgt) ** 2) * msk_b.unsqueeze(-1)).sum() / m_den
        l_w = (((vw_pred - w_rel) ** 2) * msk_b.unsqueeze(-1)).sum() / m_den
        t1_hat = t_s + (1.0 - s3) * 10.0 * vt_pred
        d_hat = torch.sqrt(((t1_hat[:, :-1] - t1_hat[:, 1:]) ** 2).sum(-1) + 1e-6)
        m_pep = (msk_b[:, :-1] * msk_b[:, 1:])
        l_caca = (((d_hat - 3.804) ** 2) * m_pep).sum() / (m_pep.sum() + 1e-6)
        # Pairwise distance matrix loss preserving global Rg & tertiary fold geometry!
        dm_hat = torch.sqrt(((t1_hat.unsqueeze(2) - t1_hat.unsqueeze(1)) ** 2).sum(-1) + 1e-4)
        dm_gt = torch.sqrt(((t1.unsqueeze(2) - t1.unsqueeze(1)) ** 2).sum(-1) + 1e-4)
        pmask = msk_b.unsqueeze(2) * msk_b.unsqueeze(1)
        l_dm = (((dm_hat - dm_gt) ** 2) * pmask).sum() / (pmask.sum() + 1e-6) / 100.0
        loss = l_t + 0.35 * l_w + (s.mean().item()) * (0.10 * l_caca + 0.30 * l_dm)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(se3_v2.parameters(), 2.5); opt.step(); sch.step()
        with torch.no_grad():
            dk = 0.999 if st > 1000 else 0.985
            for pe, pm in zip(se3_ema.parameters(), se3_v2.parameters()): pe.mul_(dk).add_(pm, alpha=1.0 - dk)
        if st % 3000 == 0 or st == 1:
            print(f"  [SE3-v2] step {st:5d}/{steps} | loss={loss.item():.4f} (lt={l_t.item():.4f} dm={l_dm.item():.4f}) | {time.time()-t0_w:.1f}s", flush=True)
    se3_ema.eval()

    # Exact fp64 SE(3) equivariance verification on trained v2 weights!
    with torch.no_grad():
        se3_64 = copy.deepcopy(se3_ema).double().eval()
        Q_r, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64, device=device))
        if torch.linalg.det(Q_r) < 0: Q_r[:, 0] *= -1.0
        sh = torch.randn(1, 1, 3, dtype=torch.float64, device=device) * 25.0
        de = torch.tensor(unseen_ids[:2], device=device)
        R0e, t0e = R0_all[de].double(), t0_all[de].double()
        mske = rmask_t[de].double()
        pe = gdpsa.encode_disp(disp_t[de, 2, 0, 10]).double()
        conde = torch.cat([rf_t[de].double(), pe, pe.mean(1, keepdim=True).expand_as(pe), torch.zeros(2, 96, 2, dtype=torch.float64, device=device)], -1)
        tin1 = t0e + torch.randn_like(t0e) * 3.5; Rin1 = torch.matmul(R0e, rodrigues_exp(torch.randn_like(t0e) * 0.45))
        sv = torch.full((2,), 0.4, dtype=torch.float64, device=device)
        vt1, vw1 = se3_64(Rin1, tin1, R0e, t0e, conde, nat_t[de].double(), mske, sv)
        vt2, vw2 = se3_64(torch.einsum("ij,bljk->blik", Q_r, Rin1), torch.einsum("ij,blj->bli", Q_r, tin1) + sh,
                          torch.einsum("ij,bljk->blik", Q_r, R0e), torch.einsum("ij,blj->bli", Q_r, t0e) + sh,
                          conde, nat_t[de].double(), mske, sv)
        eq_t64 = float(((vt2 - torch.einsum("ij,blj->bli", Q_r, vt1)).abs() * mske.unsqueeze(-1)).max().item())
        eq_w64 = float(((vw2 - vw1).abs() * mske.unsqueeze(-1)).max().item())
        del se3_64
    print(f"  [SE3-v2 fp64 Equivariance] trans={eq_t64:.2e} | rot={eq_w64:.2e}", flush=True)

    # Zero-shot evaluate across ALL unseen domains x 5 temps x 4 MC samples!
    unseen_pairs = [(int(d), ti) for d in unseen_ids for ti in range(5) if valid[d, ti].any()]
    d_idx = torch.tensor([p[0] for p in unseen_pairs], device=device)
    it_u = 380.0 / torch.tensor([temps[p[1]] for p in unseen_pairs], device=device) - 1.0
    C = len(unseen_pairs); MC = 4
    with torch.no_grad():
        torch.cuda.synchronize(); t_s = time.time()
        p0_u = gdpsa.encode_disp(torch.zeros(C, 96, device=device))
        p_traj = gdpsa.rollout_trajectory(p0_u, rf_t[d_idx], s80_t[d_idx], cov_t[d_idx], tert_t[d_idx], rmask_t[d_idx], it_u, frame_ns)
        p_end = p_traj[:, -1]  # (C, 96, 16)
        msk_u = rmask_t[d_idx]; R0_u, t0_u = R0_all[d_idx], t0_all[d_idx]
        p_glob = (p_end * msk_u.unsqueeze(-1)).sum(1, keepdim=True) / msk_u.sum(1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
        cond_u = torch.cat([rf_t[d_idx], p_end, p_glob.expand_as(p_end), torch.stack([it_u, it_u**2], -1).unsqueeze(1).expand(C, 96, 2)], -1)
        bb_chunks = []
        dt = 1.0 / 16.0
        for s_i in range(0, C, 32):
            sl = slice(s_i, min(C, s_i + 32)); B_c = sl.stop - sl.start
            R0_r = R0_u[sl].repeat_interleave(MC, 0); t0_r = t0_u[sl].repeat_interleave(MC, 0)
            c_r = cond_u[sl].repeat_interleave(MC, 0); n_r = nat_t[d_idx[sl]].repeat_interleave(MC, 0)
            m_r = msk_u[sl].repeat_interleave(MC, 0)
            t_cur = t0_r + torch.randn_like(t0_r) * 3.5
            R_cur = torch.matmul(R0_r, rodrigues_exp(torch.randn_like(t0_r) * 0.45))
            for k in range(16):
                sv = torch.full((B_c * MC,), (k + 0.5) * dt, device=device)
                vt, vw = se3_ema(R_cur, t_cur, R0_r, t0_r, c_r, n_r, m_r, sv)
                t_cur = t_cur + dt * 10.0 * vt
                R_cur = torch.matmul(R_cur, rodrigues_exp(dt * vw))
            bb_chunks.append(frames_to_bb(R_cur, t_cur, local_atoms))
        bb_raw = torch.cat(bb_chunks, 0)
        torch.cuda.synchronize(); raw_ms = (time.time() - t_s) * 1000.0
    msk_rep = (msk_u.repeat_interleave(MC, 0) > 0.5)
    torch.cuda.synchronize(); tp0 = time.time()
    bb_proj = backbone_geom_project_gpu(bb_raw, msk_rep, n_steps=65, lr=0.055)
    torch.cuda.synchronize(); tot_ms = raw_ms + (time.time() - tp0) * 1000.0

    def eval_bb(bb_arr, lat_ms, tag):
        bb_np = bb_arr.cpu().numpy().reshape(C, MC, 96, 4, 3)
        pr_rmsds, gt_rmsds, pr_rgs, gt_rgs, hot_rhos, bond_es, clash_rs = [], [], [], [], [], [], []
        for ci, (d, ti) in enumerate(unseen_pairs):
            L = int(n_res[d]); cryst_ca = ref_bb[d, :L, 1]
            # Ground truth across valid replicates at frame 15 (300 ns)
            reps = [ri for ri in range(3) if valid[d, ti, ri]]
            gt_r_list, gt_g_list, gt_disp_list = [], [], []
            for ri in reps:
                gca = bb_traj[d, ti, ri, 15, :L, 1]
                gt_r_list.append(kabsch_rmsd_masked(gca, cryst_ca, L))
                gt_g_list.append(float(np.sqrt(np.mean(np.sum((gca - gca.mean(0))**2, -1)))))
                gt_disp_list.append(ca_disp[d, ti, ri, 15, :L])
            gt_rmsds.append(float(np.mean(gt_r_list))); gt_rgs.append(float(np.mean(gt_g_list)))
            gt_disp_m = np.mean(gt_disp_list, 0)

            pr_r_list, pr_g_list, pr_disp_list = [], [], []
            for m_i in range(MC):
                b4 = bb_np[ci, m_i, :L]  # (L, 4, 3)
                pca = b4[:, 1]
                pr_r_list.append(kabsch_rmsd_masked(pca, cryst_ca, L))
                pr_g_list.append(float(np.sqrt(np.mean(np.sum((pca - pca.mean(0))**2, -1)))))
                # Kabsch-aligned per-residue displacement
                p_c = pca - pca.mean(0); g_c = cryst_ca - cryst_ca.mean(0)
                U, _, Vt = np.linalg.svd(p_c.T @ g_c); R = Vt.T @ U.T
                if np.linalg.det(R) < 0: Vt[-1] *= -1; R = Vt.T @ U.T
                pr_disp_list.append(np.linalg.norm(p_c @ R.T - g_c, axis=-1))
                # Backbone covalent bond errors
                e1 = np.abs(np.linalg.norm(b4[:, 0] - b4[:, 1], axis=-1) - 1.458)
                e2 = np.abs(np.linalg.norm(b4[:, 1] - b4[:, 2], axis=-1) - 1.525)
                e3 = np.abs(np.linalg.norm(b4[:, 2] - b4[:, 3], axis=-1) - 1.231)
                e4 = np.abs(np.linalg.norm(b4[:-1, 2] - b4[1:, 0], axis=-1) - 1.329)
                bond_es.append(float(np.mean(np.concatenate([e1, e2, e3, e4]))))
                dmat = np.linalg.norm(pca[:, None] - pca[None, :], axis=-1)
                iu = np.triu_indices(L, k=3)
                clash_rs.append(float((dmat[iu] < 3.0).mean()) * 100.0)
            pr_rmsds.append(float(np.mean(pr_r_list))); pr_rgs.append(float(np.mean(pr_g_list)))
            hot_rhos.append(spearman_tie(np.mean(pr_disp_list, 0), gt_disp_m))
        rec = {
            "unseen_3d_rmsd_mae_A": float(np.mean(np.abs(np.array(pr_rmsds) - np.array(gt_rmsds)))),
            "unseen_3d_rg_mae_A": float(np.mean(np.abs(np.array(pr_rgs) - np.array(gt_rgs)))),
            "unseen_3d_rmsd_spearman": spearman_tie(pr_rmsds, gt_rmsds),
            "unseen_3d_hotspot_spearman": float(np.mean(hot_rhos)),
            "backbone_bond_mae_A": float(np.mean(bond_es)),
            "ca_clash_lt3A_pct": float(np.mean(clash_rs)),
            "lat_720_pdbs_ms": float(lat_ms),
        }
        print(f"  [{tag:18s}] 3D-RMSD={rec['unseen_3d_rmsd_mae_A']:.3f}Å Rg={rec['unseen_3d_rg_mae_A']:.3f}Å ρ3D={rec['unseen_3d_rmsd_spearman']:.3f} Hotρ={rec['unseen_3d_hotspot_spearman']:.3f} Bond={rec['backbone_bond_mae_A']:.4f}Å Clash={rec['ca_clash_lt3A_pct']:.4f}% | {lat_ms:.0f}ms", flush=True)
        return rec

    res = {
        "params": n_par, "n_unseen_doms": int(len(unseen_ids)), "n_pdbs": int(C * MC),
        "fp64_se3_trans_err": eq_t64, "fp64_se3_rot_err": eq_w64,
        "DPSA_SE3_v2_Raw": eval_bb(bb_raw, raw_ms, "SE3-v2 Raw"),
        "DPSA_SE3_v2_Proj65": eval_bb(bb_proj, tot_ms, "SE3-v2 + Proj65"),
    }
    json.dump(res, open(os.path.join(out_dir, "res_se3_crossprot_v2.json"), "w"), indent=2)
    torch.save({"model": se3_ema.state_dict(), "local_atoms": local_atoms.cpu(), "dim": 192, "depth": 6, "n_heads": 6}, os.path.join(out_dir, "ckpt_se3_crossprot_v2.pt"))
    print("SAVED TRACK 2 FRONTIER B ->", os.path.join(out_dir, "res_se3_crossprot_v2.json"), flush=True)


if __name__ == "__main__":
    main()
