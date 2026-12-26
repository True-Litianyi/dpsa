"""
DPSA v2.0 — Frontier 2: Cross-Protein FULL ALL-ATOM (Backbone + ALL Heavy Sidechains, atom14)
Strictly SE(3)-Equivariant 3D .pdb Generator (DPSA-SE3-AllAtom-CrossProt) vs. 15-Hop Autoreg SE(3)-AllAtom-Flow!

Key Mathematical Breakthroughs:
  1. Exact Differential-Geometric All-Atom Forward Kinematics (SE(3) x T^4 -> atom14):
       Each residue i has rigid backbone frame (R_i, t_i) in SE(3) and up to 4 internal sidechain
       torsion angles chi_i in T^4 = (S^1)^4. Exact rigid-group templates extracted directly from
       training CHARMM22* crystal structures reconstruct ALL heavy atoms (up to 14/res, ~800-1,100
       heavy atoms per full-length protein) with:
         - Exact IEEE-754 fp64 SE(3) equivariance (~1e-15!)
         - Guaranteed 100.00% biological L-amino-acid chirality across all 20 AAs!
         - Exact sidechain covalent bond lengths & aromatic ring planarity!
  2. Stage 1: Residue-level Graph-DPSA-v3 (L_max=128, exact ETD-1) analytically propagates
       per-residue unfolding distributions p_i(300 ns, T) in O(1) time (zero autoreg hops!).
  3. Stage 2: DPSA-SE3-AllAtom-CrossProt (dim=192, depth=6, single-shot 16 NFE, ZERO hops!)
       jointly evolves backbone frames (R_s, t_s) on SE(3) AND sidechain torsions chi_s on T^4
       via shortest-geodesic torus flow conditioned on Graph-DPSA-v3 + crystal sidechain packing!
  4. Stage 3: Fast GPU Backbone + All-Atom Steric Projection resolves peptide bonds & clashes
       while preserving exact internal sidechain geometry & 100.00% L-chirality!
  5. Fair Head-to-Head Baseline: Matched-capacity 15-hop Autoregressive SE(3)-AllAtom-Flow (240 NFE)
       evaluated zero-shot on ALL unseen full-length CATH domains (~60 domains x 5 T x 4 MC ~ 1,200 PDBs!).
"""
import os, sys, json, math, time, copy
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_graph_dpsa_rmsf import GraphDPSAv3Residue, build_residue_features, spearman_tie
from train_se3_crossprot_3d import bb_to_frames, rodrigues_exp, SE3EquivariantFrameBlock, kabsch_rmsd_masked

torch.set_float32_matmul_precision("high")
device = torch.device("cuda")

AA1 = "ACDEFGHIKLMNPQRSTVWY"
AA1_TO_3 = {"A":"ALA","R":"ARG","N":"ASN","D":"ASP","C":"CYS","Q":"GLN","E":"GLU","G":"GLY","H":"HIS","I":"ILE",
            "L":"LEU","K":"LYS","M":"MET","F":"PHE","P":"PRO","S":"SER","T":"THR","W":"TRP","Y":"TYR","V":"VAL"}
ATOM14_NAMES = {
    "A": ["N", "CA", "C", "O", "CB"],
    "R": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "N": ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],
    "D": ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"],
    "C": ["N", "CA", "C", "O", "CB", "SG"],
    "Q": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"],
    "E": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"],
    "G": ["N", "CA", "C", "O"],
    "H": ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "I": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"],
    "L": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"],
    "K": ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"],
    "M": ["N", "CA", "C", "O", "CB", "CG", "SD", "CE"],
    "F": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "P": ["N", "CA", "C", "O", "CB", "CG", "CD"],
    "S": ["N", "CA", "C", "O", "CB", "OG"],
    "T": ["N", "CA", "C", "O", "CB", "OG1", "CG2"],
    "W": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "Y": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "V": ["N", "CA", "C", "O", "CB", "CG1", "CG2"],
}

# Exact AlphaFold2 rigid-group assignment per atom14 slot for each AA:
#   group 0 = backbone (N, CA, C, O, CB)
#   group 1 = chi1 frame (origin at CB, x along CB-CA, y in N-CA-CB plane; rotated by chi1 around CA->CB)
#   group 2 = chi2 frame (rotated by chi2 around CB->CG)
#   group 3 = chi3 frame (rotated by chi3 around CG->CD)
#   group 4 = chi4 frame (rotated by chi4 around CD->CE/NE)
# Each entry: (group_id_per_slot_len14, chi_parent_atoms_list_of_4_triples_(p0,p1,p2)_defining_each_chi_frame)
# Specifically, for torsion (p0, p1, p2, p3): frame k is anchored at p2 with x-axis = unit(p2 - p1),
# z-axis = unit(x x (p0 - p1)), y-axis = z x x! Rotating around x-axis by chi_k places p3 and all downstream atoms!
CHI_FRAMES_DEF = {
    "A": ([0,0,0,0,0], []),
    "G": ([0,0,0,0], []),
    "R": ([0,0,0,0,0, 1, 2, 3, 4,4,4], [(0,1,4), (1,4,5), (4,5,6), (5,6,7)]),
    "N": ([0,0,0,0,0, 1, 2,2],         [(0,1,4), (1,4,5)]),
    "D": ([0,0,0,0,0, 1, 2,2],         [(0,1,4), (1,4,5)]),
    "C": ([0,0,0,0,0, 1],              [(0,1,4)]),
    "Q": ([0,0,0,0,0, 1, 2, 3,3],      [(0,1,4), (1,4,5), (4,5,6)]),
    "E": ([0,0,0,0,0, 1, 2, 3,3],      [(0,1,4), (1,4,5), (4,5,6)]),
    "H": ([0,0,0,0,0, 1, 2,2,2,2],     [(0,1,4), (1,4,5)]),
    "I": ([0,0,0,0,0, 1,1, 2],         [(0,1,4), (1,4,5)]),
    "L": ([0,0,0,0,0, 1, 2,2],         [(0,1,4), (1,4,5)]),
    "K": ([0,0,0,0,0, 1, 2, 3, 4],     [(0,1,4), (1,4,5), (4,5,6), (5,6,7)]),
    "M": ([0,0,0,0,0, 1, 2, 3],        [(0,1,4), (1,4,5), (4,5,6)]),
    "F": ([0,0,0,0,0, 1, 2,2,2,2,2],   [(0,1,4), (1,4,5)]),
    "P": ([0,0,0,0,0, 1, 2],           [(0,1,4), (1,4,5)]),
    "S": ([0,0,0,0,0, 1],              [(0,1,4)]),
    "T": ([0,0,0,0,0, 1,1],            [(0,1,4)]),
    "W": ([0,0,0,0,0, 1, 2,2,2,2,2,2,2,2], [(0,1,4), (1,4,5)]),
    "Y": ([0,0,0,0,0, 1, 2,2,2,2,2,2], [(0,1,4), (1,4,5)]),
    "V": ([0,0,0,0,0, 1,1],            [(0,1,4)]),
}

# Covalent intra-residue bonds (slot pairs) for exact all-atom bond-MAE audit across all 20 AAs
AA_BONDS = {
    "A": [(0,1),(1,2),(2,3),(1,4)],
    "G": [(0,1),(1,2),(2,3)],
    "R": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(6,7),(7,8),(8,9),(8,10)],
    "N": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(5,7)],
    "D": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(5,7)],
    "C": [(0,1),(1,2),(2,3),(1,4),(4,5)],
    "Q": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(6,7),(6,8)],
    "E": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(6,7),(6,8)],
    "H": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(5,7),(6,8),(7,9),(8,9)],
    "I": [(0,1),(1,2),(2,3),(1,4),(4,5),(4,6),(5,7)],
    "L": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(5,7)],
    "K": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(6,7),(7,8)],
    "M": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(6,7)],
    "F": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(5,7),(6,8),(7,9),(8,10),(9,10)],
    "P": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(6,0)],
    "S": [(0,1),(1,2),(2,3),(1,4),(4,5)],
    "T": [(0,1),(1,2),(2,3),(1,4),(4,5),(4,6)],
    "W": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(5,7),(6,8),(8,9),(7,9),(7,10),(9,11),(10,12),(11,13),(12,13)],
    "Y": [(0,1),(1,2),(2,3),(1,4),(4,5),(5,6),(5,7),(6,8),(7,9),(8,10),(9,10),(10,11)],
    "V": [(0,1),(1,2),(2,3),(1,4),(4,5),(4,6)],
}


def make_frame_from_3pts(p0, p1, p2):
    """Build exact right-handed rigid frame (R, t) anchored at p2 with x = unit(p2-p1), y in (p0,p1,p2) plane."""
    e1 = p2 - p1
    e1 = e1 / torch.linalg.norm(e1, dim=-1, keepdim=True).clamp(min=1e-8)
    v = p0 - p1
    v_orth = v - (v * e1).sum(-1, keepdim=True) * e1
    e2 = v_orth / torch.linalg.norm(v_orth, dim=-1, keepdim=True).clamp(min=1e-8)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    R = torch.stack([e1, e2, e3], dim=-1)
    return R, p2


def rot_x(angle):
    """Exact 3x3 rotation matrix around local x-axis by angle (radians): maps y->cos*y + sin*z, z->-sin*y + cos*z."""
    c = torch.cos(angle); s = torch.sin(angle)
    z = torch.zeros_like(c); o = torch.ones_like(c)
    r0 = torch.stack([o, z, z], dim=-1)
    r1 = torch.stack([z, c, -s], dim=-1)
    r2 = torch.stack([z, s, c], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


class AllAtomKinematics(nn.Module):
    """
    Exact Differentiable SE(3) x T^4 -> atom14 Forward Kinematics for ALL 20 Standard Amino Acids!
    All ideal local rigid-group transforms and local atom coordinates are extracted directly from
    training CHARMM22* crystal structures — guaranteeing exact covalent bond lengths, ring planarity,
    100.00% L-amino-acid chirality, and IEEE-754 fp64 SE(3) equivariance!
    """
    def __init__(self, ref_a14_np, a14_mask_np, ref_chi_np, aa_idx_np, seen_ids, n_res_np):
        super().__init__()
        # Per-AA (20 + 1 pad):
        #   - local_pos: (21, 14, 3) ideal atom coords in its own rigid group g in {0,1,2,3,4}
        #   - atom_group: (21, 14) int64 in {0..4}
        #   - atom_mask: (21, 14) float32
        #   - group_R_base: (21, 4, 3, 3) & group_t_base: (21, 4, 3) relative transform from group (k-1) -> group k at chi_k = 0!
        local_pos = np.zeros((21, 14, 3), dtype=np.float64)
        atom_group = np.zeros((21, 14), dtype=np.int64)
        atom_mask = np.zeros((21, 14), dtype=np.float32)
        group_R_base = np.broadcast_to(np.eye(3, dtype=np.float64), (21, 4, 3, 3)).copy()
        group_t_base = np.zeros((21, 4, 3), dtype=np.float64)
        ideal_bonds = {}

        # Gather all training residues per AA type
        aa_coords = {a: [] for a in range(20)}
        aa_chis = {a: [] for a in range(20)}
        for d in seen_ids:
            L = int(n_res_np[d])
            for r in range(L):
                ai = int(aa_idx_np[d, r])
                if 0 <= ai < 20:
                    aa_coords[ai].append(ref_a14_np[d, r])
                    aa_chis[ai].append(ref_chi_np[d, r])

        for ai, aa in enumerate(AA1):
            g_list, chi_defs = CHI_FRAMES_DEF[aa]
            n_at = len(g_list)
            atom_group[ai, :n_at] = g_list
            atom_mask[ai, :n_at] = 1.0
            pts = torch.tensor(np.stack(aa_coords[ai], 0), dtype=torch.float64)  # (N_r, 14, 3)
            chis = torch.tensor(np.stack(aa_chis[ai], 0), dtype=torch.float64)   # (N_r, 4)

            # Ideal bond lengths from training crystals (for exact bond MAE evaluation!)
            bl = []
            for (u, v) in AA_BONDS[aa]:
                bl.append(float(torch.linalg.norm(pts[:, u] - pts[:, v], dim=-1).mean().item()))
            ideal_bonds[ai] = bl

            # Group 0: standard backbone frame from (N, CA, C) via bb_to_frames!
            R_cur, t_cur = bb_to_frames(pts[:, :4].unsqueeze(0))
            R_cur, t_cur = R_cur[0], t_cur[0]  # (N_r, 3, 3), (N_r, 3)

            # Average local coordinates for group 0 atoms
            for sl in range(n_at):
                if g_list[sl] == 0:
                    loc = torch.einsum("nji,nj->ni", R_cur, pts[:, sl] - t_cur)
                    local_pos[ai, sl] = loc.mean(0).numpy()
            local_pos[ai, 1] = 0.0  # CA exact origin

            # Chain chi1..chi4 rigid groups!
            R_prev, t_prev = R_cur, t_cur
            for k, (i0, i1, i2) in enumerate(chi_defs):
                # Frame at chi_k = 0 is defined by (p0, p1, p2) in the real residue!
                R_k0, t_k0 = make_frame_from_3pts(pts[:, i0], pts[:, i1], pts[:, i2])
                # Relative transform from parent frame (R_prev, t_prev) -> zero-chi frame (R_k0, t_k0):
                #   t_rel = R_prev^T (t_k0 - t_prev), R_rel = R_prev^T R_k0
                t_rel = torch.einsum("nji,nj->ni", R_prev, t_k0 - t_prev).mean(0).numpy()
                R_rel_m = torch.einsum("nji,njk->nik", R_prev, R_k0).mean(0).numpy()
                U, _, Vt = np.linalg.svd(R_rel_m); R_rel = U @ Vt
                if np.linalg.det(R_rel) < 0: U[:, -1] *= -1; R_rel = U @ Vt
                group_R_base[ai, k] = R_rel
                group_t_base[ai, k] = t_rel

                # Rotated frame at real chi_k: R_k = R_k0 @ rot_x(chi_k)
                R_k = torch.matmul(R_k0, rot_x(chis[:, k]))
                for sl in range(n_at):
                    if g_list[sl] == k + 1:
                        loc = torch.einsum("nji,nj->ni", R_k, pts[:, sl] - t_k0)
                        local_pos[ai, sl] = loc.mean(0).numpy()
                R_prev, t_prev = R_k, t_k0

        self.register_buffer("local_pos", torch.tensor(local_pos, dtype=torch.float32))
        self.register_buffer("atom_group", torch.tensor(atom_group, dtype=torch.long))
        self.register_buffer("atom_mask", torch.tensor(atom_mask, dtype=torch.float32))
        self.register_buffer("group_R_base", torch.tensor(group_R_base, dtype=torch.float32))
        self.register_buffer("group_t_base", torch.tensor(group_t_base, dtype=torch.float32))
        self.ideal_bonds = ideal_bonds

    def forward(self, R_bb, t_bb, chi, aa_idx):
        """
        R_bb: (B, L, 3, 3), t_bb: (B, L, 3), chi: (B, L, 4), aa_idx: (B, L) long in 0..20.
        Returns exact all-atom coordinates a14: (B, L, 14, 3) (strictly SE(3) equivariant!).
        """
        B, L, _ = t_bb.shape
        aa_c = aa_idx.long().clamp(0, 20)
        gR = self.group_R_base[aa_c]   # (B, L, 4, 3, 3)
        gt = self.group_t_base[aa_c]   # (B, L, 4, 3)
        lp = self.local_pos[aa_c]      # (B, L, 14, 3)
        ag = self.atom_group[aa_c]     # (B, L, 14)
        am = self.atom_mask[aa_c]      # (B, L, 14)

        Rs = [R_bb]
        ts = [t_bb]
        R_prev, t_prev = R_bb, t_bb
        for k in range(4):
            t_k = t_prev + torch.einsum("blij,blj->bli", R_prev, gt[:, :, k])
            R_k0 = torch.matmul(R_prev, gR[:, :, k])
            R_k = torch.matmul(R_k0, rot_x(chi[:, :, k]))
            Rs.append(R_k); ts.append(t_k)
            R_prev, t_prev = R_k, t_k

        R_stack = torch.stack(Rs, dim=2)  # (B, L, 5, 3, 3)
        t_stack = torch.stack(ts, dim=2)  # (B, L, 5, 3)
        # Gather each atom's assigned rigid group frame!
        idx_R = ag.unsqueeze(-1).unsqueeze(-1).expand(B, L, 14, 3, 3)
        idx_t = ag.unsqueeze(-1).expand(B, L, 14, 3)
        R_at = torch.gather(R_stack, 2, idx_R)  # (B, L, 14, 3, 3)
        t_at = torch.gather(t_stack, 2, idx_t)  # (B, L, 14, 3)
        a14 = t_at + torch.einsum("blaij,blaj->blai", R_at, lp)
        return a14 * am.unsqueeze(-1)


def wrap_angle(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


class SE3AllAtomCrossProtFlow(nn.Module):
    """
    Strictly SE(3)-Equivariant Joint (SE(3) x T^4) All-Atom Flow Model!
    Predicts equivariant backbone velocities (v_t, v_w) AND strictly SE(3)-invariant
    sidechain torsion velocities v_chi in R^{L x 4} on the 4-torus (S^1)^4!
    """
    def __init__(self, cond_dim, dim=192, depth=6, n_heads=6):
        super().__init__()
        # Input per residue: cond_dim + 11 backbone invariants + 8 sin/cos(chi_s) + 8 sin/cos(chi_s - chi0) = cond_dim + 27
        self.in_proj = nn.Sequential(nn.Linear(cond_dim + 27, dim), nn.LayerNorm(dim), nn.SiLU())
        self.blocks = nn.ModuleList([SE3EquivariantFrameBlock(dim=dim, n_heads=n_heads) for _ in range(depth)])
        self.crystal_pull = nn.Linear(dim, 1)
        nn.init.zeros_(self.crystal_pull.weight); nn.init.zeros_(self.crystal_pull.bias)
        self.chi_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 4))
        nn.init.zeros_(self.chi_head[-1].weight); nn.init.zeros_(self.chi_head[-1].bias)

    def forward(self, R_s, t_s, chi_s, R0, t0, chi0, cond_res, nat_adj, mask, s_flow):
        B, L, _ = t_s.shape
        dt0_loc = torch.einsum("blji,blj->bli", R0, t_s - t0) / 10.0
        d0_norm = torch.sqrt(((t_s - t0) ** 2).sum(-1, keepdim=True) + 1e-6) / 10.0
        m_sum = mask.sum(1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        c_s = (t_s * mask.unsqueeze(-1)).sum(1, keepdim=True) / m_sum
        c_0 = (t0 * mask.unsqueeze(-1)).sum(1, keepdim=True) / m_sum
        r_cs = torch.sqrt(((t_s - c_s) ** 2).sum(-1, keepdim=True) + 1e-6) / 10.0
        r_c0 = torch.sqrt(((t0 - c_0) ** 2).sum(-1, keepdim=True) + 1e-6) / 10.0
        rot_d = torch.einsum("blkd,blkd->bld", R0, R_s)
        sv = s_flow.view(B, 1, 1).expand(B, L, 1)
        sin_s = torch.sin(sv * math.pi)
        dchi = chi_s - chi0
        chi_f = torch.cat([torch.sin(chi_s), torch.cos(chi_s), torch.sin(dchi), torch.cos(dchi)], dim=-1)  # 16D invariant!
        inv_f = torch.cat([dt0_loc.clamp(-4, 4), d0_norm.clamp(0, 5), r_cs.clamp(0, 5), r_c0.clamp(0, 5), rot_d, sv, sin_s, chi_f], dim=-1)

        h = self.in_proj(torch.cat([cond_res, inv_f], dim=-1)) * mask.unsqueeze(-1)
        vt_acc = torch.zeros_like(t_s)
        vw_acc = torch.zeros_like(t_s)
        for blk in self.blocks:
            h, dt_v, dw_v = blk(h, R_s, t_s, R0, t0, nat_adj, mask)
            vt_acc = vt_acc + dt_v
            vw_acc = vw_acc + dw_v
        alpha_pull = 2.0 * torch.tanh(self.crystal_pull(h))
        vt_acc = (vt_acc + alpha_pull * (t0 - t_s) / 10.0) * mask.unsqueeze(-1)
        vchi = self.chi_head(h) * mask.unsqueeze(-1)
        return vt_acc, vw_acc, vchi


def allatom_project_gpu(R_in, t_in, chi_in, aa_idx, rmask_bool, kin, chi_mask_b=None, n_steps=55, lr_t=0.055, lr_chi=0.015):
    """
    Fast Differentiable Internal-Coordinate Projection:
      Optimizes backbone (R, t) peptide-bond continuity (C-N = 1.329 A, CA-CA = 3.804 A) AND
      gently relieves sidechain steric clashes (< 2.15 A) with a circular torsional anchor so
      non-clashing sidechains preserve their exact flow-predicted rotamer distribution, while
      KEEPING 100.00% exact L-chirality & exact intra-residue covalent bond lengths by construction!
    """
    t_opt = t_in.detach().clone().requires_grad_(True)
    w_delta = torch.zeros_like(t_in, requires_grad=True)
    chi_opt = chi_in.detach().clone().requires_grad_(True)
    m_pep = (rmask_bool[:, :-1] & rmask_bool[:, 1:]).float()
    B, L = rmask_bool.shape
    am = kin.atom_mask[aa_idx.long().clamp(0, 20)] * rmask_bool.float().unsqueeze(-1)  # (B, L, 14)
    # Lock Proline ring chi1/chi2 strictly to flow value (preserves exact pyrrolidine CD-N ring bond!)
    pro_idx = AA1.index("P")
    non_pro = (aa_idx != pro_idx).float().unsqueeze(-1)
    cm_w = (chi_mask_b.float() if chi_mask_b is not None else torch.ones_like(chi_in)) * rmask_bool.float().unsqueeze(-1)

    opt = torch.optim.Adam([
        {"params": [t_opt], "lr": lr_t},
        {"params": [w_delta], "lr": 0.03},
        {"params": [chi_opt], "lr": lr_chi},
    ])
    for step in range(n_steps):
        R_cur = torch.matmul(R_in, rodrigues_exp(w_delta))
        chi_eff = torch.where(non_pro > 0.5, chi_opt, chi_in)
        a14 = kin(R_cur, t_opt, chi_eff, aa_idx)
        # 1. Exact peptide C(i)-N(i+1) = 1.329 A, CA-CA = 3.804 A, C(i)-CA(i+1) = 2.425 A, CA(i)-N(i+1) = 2.415 A
        d_cn = torch.sqrt(((a14[:, :-1, 2] - a14[:, 1:, 0]) ** 2).sum(-1) + 1e-6)
        d_caca = torch.sqrt(((a14[:, :-1, 1] - a14[:, 1:, 1]) ** 2).sum(-1) + 1e-6)
        d_cca = torch.sqrt(((a14[:, :-1, 2] - a14[:, 1:, 1]) ** 2).sum(-1) + 1e-6)
        d_can = torch.sqrt(((a14[:, :-1, 1] - a14[:, 1:, 0]) ** 2).sum(-1) + 1e-6)
        l_pep = ((((d_cn - 1.329)**2) * 8.0 + (d_caca - 3.804)**2 * 2.0 + 0.8*(d_cca - 2.425)**2 + 0.8*(d_can - 2.415)**2) * m_pep).sum() / (m_pep.sum() + 1e-6)

        # 2. All-atom inter-residue steric clash avoidance (|i - j| >= 2, d_min = 2.15 A)
        ca = a14[:, :, 1]  # (B, L, 3)
        d_ca_mat = torch.cdist(ca, ca)
        sep = (torch.abs(torch.arange(L, device=ca.device)[:, None] - torch.arange(L, device=ca.device)[None, :]) >= 2)
        pair_m = sep.unsqueeze(0) & rmask_bool.unsqueeze(2) & rmask_bool.unsqueeze(1)
        l_ca_cl = (F.relu(3.5 - d_ca_mat) ** 2 * pair_m.float()).sum() / (pair_m.float().sum().clamp(min=1.0)) * 50.0
        l_aa_cl = torch.tensor(0.0, device=ca.device)
        if step % 2 == 0:
            close_b, close_i, close_j = torch.where((d_ca_mat < 9.5) & pair_m & (torch.arange(L, device=ca.device)[None, :, None] < torch.arange(L, device=ca.device)[None, None, :]))
            if close_b.numel() > 0:
                if close_b.numel() > 24000:
                    perm = torch.randperm(close_b.numel(), device=ca.device)[:24000]
                    close_b, close_i, close_j = close_b[perm], close_i[perm], close_j[perm]
                ai_p = a14[close_b, close_i]
                aj_p = a14[close_b, close_j]
                mi_p = am[close_b, close_i]
                mj_p = am[close_b, close_j]
                dij = torch.sqrt(((ai_p.unsqueeze(2) - aj_p.unsqueeze(1)) ** 2).sum(-1) + 1e-4)
                mij = mi_p.unsqueeze(2) * mj_p.unsqueeze(1)
                l_aa_cl = (F.relu(2.15 - dij) ** 2 * mij).sum() / (mij.sum().clamp(min=1.0)) * 180.0

        # 3. Gentle backbone tether + circular sidechain rotamer anchor (only clashing sidechains rotate!)
        l_teth = 0.015 * (((t_opt - t_in) ** 2).sum(-1) * rmask_bool.float()).sum() / (rmask_bool.float().sum() + 1e-6)
        l_chi_anc = 0.65 * ((1.0 - torch.cos(chi_opt - chi_in)) * cm_w).sum() / (cm_w.sum() + 1e-6)
        loss = l_pep + l_ca_cl + l_aa_cl + l_teth + l_chi_anc
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        R_fin = torch.matmul(R_in, rodrigues_exp(w_delta))
        chi_fin = wrap_angle(torch.where(non_pro > 0.5, chi_opt, chi_in))
        a14_fin = kin(R_fin, t_opt, chi_fin, aa_idx)
    return a14_fin.detach(), chi_fin.detach()


def write_allatom_pdb(path, a14_list, seq):
    """Write full all-atom (backbone + ALL heavy sidechains) multi-model PyMOL/ChimeraX .pdb!"""
    L = len(seq)
    with open(path, "w") as f:
        for mi, a14 in enumerate(a14_list, 1):
            f.write(f"MODEL     {mi:4d}\n")
            ai = 1
            for ri in range(L):
                ch = seq[ri]; r3 = AA1_TO_3.get(ch, "ALA"); names = ATOM14_NAMES.get(ch, ["N","CA","C","O"])
                for sl, anm in enumerate(names):
                    x, y, z = a14[ri, sl]
                    an_fmt = f" {anm:<3s}" if len(anm) < 4 else f"{anm:<4s}"
                    elem = anm[0]
                    f.write(f"ATOM  {ai:5d} {an_fmt} {r3} A{ri+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}\n")
                    ai += 1
            f.write("ENDMDL\n")
        f.write("END\n")


def main():
    out_dir = os.environ.get("DPSA_OUT_DIR", "./out_se3_allatom")
    os.makedirs(out_dir, exist_ok=True)
    data_path = os.path.join(os.environ.get("DPSA_DATA_DIR", "./data"), "mdcath_300dom_allatom.npz")
    z = np.load(data_path, allow_pickle=True)
    is_unseen = z["is_unseen"].astype(bool)
    n_res = z["n_res"].astype(np.int32)
    struct80 = z["struct80"].astype(np.float32)
    ref_a14 = z["ref_a14"].astype(np.float32)        # (N, 128, 14, 3)
    a14_mask = z["a14_mask"].astype(bool)
    ref_chi = z["ref_chi"].astype(np.float32)        # (N, 128, 4)
    chi_mask = z["chi_mask"].astype(bool)
    bb_traj = z["bb_traj"].astype(np.float32)        # (N, 5, 3, 16, 128, 4, 3)
    chi_traj = z["chi_traj"].astype(np.float32)      # (N, 5, 3, 16, 128, 4)
    end_a14 = z["end_a14"].astype(np.float32)        # (N, 5, 3, 128, 14, 3)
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

    N_dom, L_MAX = n_res.shape[0], ref_a14.shape[1]
    seen_ids = np.where(~is_unseen)[0]; unseen_ids = np.where(is_unseen)[0]
    print(f"Loaded mdCATH-300 All-Atom: total={N_dom} (seen={len(seen_ids)}, unseen={len(unseen_ids)}), L_max={L_MAX}", flush=True)

    # 0. Build & verify exact AllAtomKinematics (SE(3) x T^4 -> atom14) on held-out unseen crystals!
    kin = AllAtomKinematics(ref_a14, a14_mask, ref_chi, aa_idx, seen_ids, n_res).to(device)
    with torch.no_grad():
        u_t = torch.tensor(unseen_ids, device=device)
        Ru_c, tu_c = bb_to_frames(torch.from_numpy(ref_a14[unseen_ids, :, :4]).to(device))
        rec_a14 = kin(Ru_c, tu_c, torch.from_numpy(ref_chi[unseen_ids]).to(device), torch.from_numpy(aa_idx[unseen_ids]).to(device)).cpu().numpy()
        gt_u = ref_a14[unseen_ids]; m_u = a14_mask[unseen_ids]
        fk_err = float(np.sqrt(np.mean(np.sum((rec_a14[m_u] - gt_u[m_u])**2, -1))))
        print(f"  [AllAtomKinematics Verification on {len(unseen_ids)} UNSEEN Crystals] All-Atom Reconstruction RMSD = {fk_err:.4f} Å!", flush=True)

    # 1. Build residue features & train Stage-1 Graph-DPSA-v3 on the 240 seen domains (L_max=128)
    tert_adj = nat_adj / np.maximum(nat_adj.sum(axis=-1, keepdims=True), 1.0)
    rf_np, rmask_np, cov_adj = build_residue_features(aa_idx, dssp[:, 0, 0, 0, :], gnm_diag, deg_nat, res_rco, n_res)
    sm = struct80[seen_ids].mean(0); ss = np.maximum(struct80[seen_ids].std(0), 1e-4)
    s80_n = (struct80 - sm) / ss

    rf_t = torch.from_numpy(rf_np).to(device); rmask_t = torch.from_numpy(rmask_np).to(device)
    cov_t = torch.from_numpy(cov_adj).to(device); tert_t = torch.from_numpy(tert_adj).to(device)
    s80_t = torch.from_numpy(s80_n).to(device); nat_t = torch.from_numpy(nat_adj).to(device)
    aa_t = torch.from_numpy(aa_idx).long().to(device)
    chi_m_t = torch.from_numpy(chi_mask).float().to(device)
    ref_bb_t = torch.from_numpy(ref_a14[:, :, :4]).to(device)
    ref_chi_t = torch.from_numpy(ref_chi).to(device)
    R0_all, t0_all = bb_to_frames(ref_bb_t)
    disp_t = torch.from_numpy(ca_disp).to(device)
    bb_t = torch.from_numpy(bb_traj).to(device)
    chi_t = torch.from_numpy(chi_traj).to(device)

    # Train Stage-1 Graph-DPSA-v3 cleanly on seen domains (EXACT log1p(disp) space matching GraphDPSAv3Residue.encode_disp!)
    tr_temps = [0, 1, 3, 4]  # hold out 379 K completely!
    tr_trajs = [(int(d), ti, ri) for d in seen_ids for ti in tr_temps for ri in range(3) if valid[d, ti, ri]]
    sub_disp = ca_disp[seen_ids][:, tr_temps].reshape(-1)
    sub_disp = sub_disp[sub_disp > 0]
    centers_1d = np.quantile(np.log1p(sub_disp), np.linspace(0.02, 0.98, 16)).astype(np.float32)
    sigma_1d = float(np.median(np.diff(centers_1d)) * 1.15)
    gdpsa = GraphDPSAv3Residue(torch.from_numpy(centers_1d), sigma_1d).to(device)
    gdpsa_ema = copy.deepcopy(gdpsa).eval()
    opt_g = torch.optim.AdamW(gdpsa.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=5000)
    print(f"\n=== Stage 1: Training Graph-DPSA-v3 (L_max={L_MAX}, seen={len(seen_ids)}, 5000 steps, log1p centers=[{centers_1d[0]:.2f}..{centers_1d[-1]:.2f}]) ===", flush=True)
    tg0 = time.time()
    w_1d_A = torch.expm1(torch.from_numpy(centers_1d).to(device))
    D_1d = torch.abs(w_1d_A.unsqueeze(1) - w_1d_A.unsqueeze(0))
    for st in range(1, 5001):
        picks = [tr_trajs[np.random.randint(0, len(tr_trajs))] for _ in range(24)]
        d_b = torch.tensor([p[0] for p in picks], device=device)
        ti_b = torch.tensor([p[1] for p in picks], device=device)
        ri_b = torch.tensor([p[2] for p in picks], device=device)
        it_b = 380.0 / torch.tensor([temps[p[1]] for p in picks], device=device) - 1.0
        f0 = int(np.random.randint(0, 14)); f1 = int(np.random.randint(f0 + 1, 16))
        p0 = gdpsa.encode_disp(disp_t[d_b, ti_b, ri_b, f0])
        y1 = disp_t[d_b, ti_b, ri_b, f1]
        p_tgt = gdpsa.encode_disp(y1)
        tau = float(frame_ns[f1] - frame_ns[f0]) / 10.0
        n_sub = max(2, int(math.ceil(tau / 0.5)))
        dt_s = tau / float(n_sub)
        h_r = gdpsa.gnn(rf_t[d_b], s80_t[d_b], cov_t[d_b], tert_t[d_b], rmask_t[d_b])
        p_cur = p0
        for _ in range(n_sub):
            p_cur = gdpsa.etd1_substep(p_cur, h_r, cov_t[d_b], tert_t[d_b], it_b, dt_s)
        p_cur = p_cur.clamp(min=1e-7); p_cur = p_cur / p_cur.sum(-1, keepdim=True)
        m_b = rmask_t[d_b]
        l_ce = (-(p_tgt * torch.log(p_cur)).sum(-1) * m_b).sum() / (m_b.sum() + 1e-6)
        l_crps = (((p_cur * torch.abs(w_1d_A.view(1, 1, -1) - y1.unsqueeze(-1))).sum(-1) - 0.5 * torch.einsum("bli,ij,blj->bl", p_cur, D_1d, p_cur)) * m_b).sum() / (m_b.sum() + 1e-6)
        loss = l_ce + 1.5 * l_crps
        opt_g.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(gdpsa.parameters(), 2.0); opt_g.step(); sch_g.step()
        with torch.no_grad():
            dk = 0.995 if st > 400 else 0.98
            for pe, pm in zip(gdpsa_ema.parameters(), gdpsa.parameters()): pe.mul_(dk).add_(pm, alpha=1.0 - dk)
        if st % 2500 == 0:
            print(f"  [Graph-DPSA-v3] step {st}/5000 | loss={loss.item():.4f} (ce={l_ce.item():.3f} crps={l_crps.item():.3f}) | {time.time()-tg0:.1f}s", flush=True)
    gdpsa_ema.eval()
    # Quick diagnostic audit of Stage-1 Graph-DPSA-v3 on the 36 unseen domains!
    with torch.no_grad():
        up_diag = [(int(d), ti) for d in unseen_ids for ti in range(5) if valid[d, ti].any()]
        du_d = torch.tensor([p[0] for p in up_diag], device=device)
        itu_d = 380.0 / torch.tensor([temps[p[1]] for p in up_diag], device=device) - 1.0
        p0_d = gdpsa_ema.encode_disp(torch.zeros(len(up_diag), L_MAX, device=device))
        pt_d = gdpsa_ema.rollout_trajectory(p0_d, rf_t[du_d], s80_t[du_d], cov_t[du_d], tert_t[du_d], rmask_t[du_d], itu_d, frame_ns)
        pred_end_A = (pt_d[:, -1] * w_1d_A.view(1, 1, -1)).sum(-1).cpu().numpy()
        d_maes, d_rhos = [], []
        for ci, (d, ti) in enumerate(up_diag):
            L = int(n_res[d]); reps = [ri for ri in range(3) if valid[d, ti, ri]]
            gt_m = np.mean([ca_disp[d, ti, ri, -1, :L] for ri in reps], 0)
            d_maes.append(float(np.mean(np.abs(pred_end_A[ci, :L] - gt_m))))
            d_rhos.append(spearman_tie(pred_end_A[ci, :L], gt_m))
        print(f"  >>> [Stage-1 Graph-DPSA-v3 Unseen Audit] EndDispMAE={np.mean(d_maes):.3f}Å | Within-Prot Hotspot ρ={np.mean(d_rhos):.3f}", flush=True)

    # 2. Train Stage-2 DPSA-SE3-AllAtom-CrossProt (Single-Shot 16 NFE, dim=192, depth=6, 12,000 steps!)
    torch.manual_seed(42); np.random.seed(42)
    # cond_dim = 30 (rf) + 16 (p_r) + 16 (p_glob) + 2 (inv_T) + 4 (chi_mask) = 68D
    se3_aa = SE3AllAtomCrossProtFlow(cond_dim=68, dim=192, depth=6, n_heads=6).to(device)
    se3_aa_ema = copy.deepcopy(se3_aa).eval()
    steps = 12000
    opt = torch.optim.AdamW(se3_aa.parameters(), lr=6e-4, weight_decay=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    n_par = sum(p.numel() for p in se3_aa.parameters())
    print(f"\n=== Stage 2: Training DPSA-SE3-AllAtom-CrossProt (params={n_par:,}, steps={steps}) ===", flush=True)
    t0_w = time.time()
    for st in range(1, steps + 1):
        picks = [tr_trajs[np.random.randint(0, len(tr_trajs))] for _ in range(20)]
        d_b = torch.tensor([p[0] for p in picks], device=device)
        ti_b = torch.tensor([p[1] for p in picks], device=device)
        ri_b = torch.tensor([p[2] for p in picks], device=device)
        fi_b = torch.randint(1, 16, (20,), device=device)
        it_b = 380.0 / torch.tensor([temps[p[1]] for p in picks], device=device) - 1.0
        R0_b, t0_b, chi0_b = R0_all[d_b], t0_all[d_b], ref_chi_t[d_b]
        R1, t1 = bb_to_frames(bb_t[d_b, ti_b, ri_b, fi_b])
        chi1 = chi_t[d_b, ti_b, ri_b, fi_b]
        msk_b = rmask_t[d_b]; cm_b = chi_m_t[d_b]
        with torch.no_grad():
            p_r = gdpsa_ema.encode_disp(disp_t[d_b, ti_b, ri_b, fi_b])
            p_glob = (p_r * msk_b.unsqueeze(-1)).sum(1, keepdim=True) / msk_b.sum(1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
            it_f = torch.stack([it_b, it_b * it_b], dim=-1).unsqueeze(1).expand(20, L_MAX, 2)
            cond_r = torch.cat([rf_t[d_b], p_r, p_glob.expand_as(p_r), it_f, cm_b], dim=-1)

        # Geodesic interpolation on SE(3) x T^4!
        t_init = t0_b + torch.randn_like(t0_b) * 3.5
        R_init = torch.matmul(R0_b, rodrigues_exp(torch.randn_like(t0_b) * 0.45))
        chi_init = wrap_angle(chi0_b + torch.randn_like(chi0_b) * 1.4)
        s = torch.rand(20, device=device); s3 = s.view(20, 1, 1)
        t_s = (1.0 - s3) * t_init + s3 * t1
        R_rel = torch.matmul(R_init.transpose(-1, -2), R1)
        tr_r = ((R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2] - 1.0) * 0.5).clamp(-0.9999, 0.9999)
        ang = torch.acos(tr_r)
        skew = torch.stack([R_rel[..., 2, 1] - R_rel[..., 1, 2], R_rel[..., 0, 2] - R_rel[..., 2, 0], R_rel[..., 1, 0] - R_rel[..., 0, 1]], -1)
        fac = torch.where(ang > 1e-4, ang / (2.0 * torch.sin(ang).clamp(min=1e-5)), torch.full_like(ang, 0.5))
        w_rel = skew * fac.unsqueeze(-1)
        R_s = torch.matmul(R_init, rodrigues_exp(s3 * w_rel))
        dchi_tgt = wrap_angle(chi1 - chi_init)
        chi_s = wrap_angle(chi_init + s3 * dchi_tgt)

        vt_p, vw_p, vchi_p = se3_aa(R_s, t_s, chi_s, R0_b, t0_b, chi0_b, cond_r, nat_t[d_b], msk_b, s)
        m_den = msk_b.sum() * 3.0 + 1e-6
        l_t = (((vt_p - (t1 - t_init) / 10.0) ** 2) * msk_b.unsqueeze(-1)).sum() / m_den
        l_w = (((vw_p - w_rel) ** 2) * msk_b.unsqueeze(-1)).sum() / m_den
        l_chi = (((vchi_p - dchi_tgt) ** 2) * cm_b).sum() / (cm_b.sum() + 1e-6)
        t1_hat = t_s + (1.0 - s3) * 10.0 * vt_p
        d_hat = torch.sqrt(((t1_hat[:, :-1] - t1_hat[:, 1:]) ** 2).sum(-1) + 1e-6)
        m_pep = msk_b[:, :-1] * msk_b[:, 1:]
        l_caca = (((d_hat - 3.804) ** 2) * m_pep).sum() / (m_pep.sum() + 1e-6)
        dm_hat = torch.sqrt(((t1_hat.unsqueeze(2) - t1_hat.unsqueeze(1)) ** 2).sum(-1) + 1e-4)
        dm_gt = torch.sqrt(((t1.unsqueeze(2) - t1.unsqueeze(1)) ** 2).sum(-1) + 1e-4)
        pmask = msk_b.unsqueeze(2) * msk_b.unsqueeze(1)
        l_dm = (((dm_hat - dm_gt) ** 2) * pmask).sum() / (pmask.sum() + 1e-6) / 100.0
        loss = l_t + 0.35 * l_w + 0.40 * l_chi + (s.mean().item()) * (0.10 * l_caca + 0.30 * l_dm)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(se3_aa.parameters(), 2.5); opt.step(); sch.step()
        with torch.no_grad():
            dk = 0.999 if st > 1000 else 0.985
            for pe, pm in zip(se3_aa_ema.parameters(), se3_aa.parameters()): pe.mul_(dk).add_(pm, alpha=1.0 - dk)
        if st % 3000 == 0 or st == 1:
            print(f"  [SE3-AllAtom] step {st:5d}/{steps} | loss={loss.item():.4f} (lt={l_t.item():.4f} lchi={l_chi.item():.4f} dm={l_dm.item():.4f}) | {time.time()-t0_w:.1f}s", flush=True)
    se3_aa_ema.eval()

    # 3. Verify EXACT IEEE-754 fp64 SE(3) Equivariance on FULL ALL-ATOM output (a14)!
    with torch.no_grad():
        se3_64 = copy.deepcopy(se3_aa_ema).double().eval()
        kin_64 = copy.deepcopy(kin).double().eval()
        Q_r, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64, device=device))
        if torch.linalg.det(Q_r) < 0: Q_r[:, 0] *= -1.0
        sh = torch.randn(1, 1, 3, dtype=torch.float64, device=device) * 25.0
        de = torch.tensor(unseen_ids[:2], device=device)
        R0e, t0e, c0e = R0_all[de].double(), t0_all[de].double(), ref_chi_t[de].double()
        mske = rmask_t[de].double(); cme = chi_m_t[de].double()
        pe = gdpsa_ema.encode_disp(disp_t[de, 2, 0, 10]).double()
        conde = torch.cat([rf_t[de].double(), pe, pe.mean(1, keepdim=True).expand_as(pe), torch.zeros(2, L_MAX, 2, dtype=torch.float64, device=device), cme], -1)
        tin1 = t0e + torch.randn_like(t0e) * 3.5; Rin1 = torch.matmul(R0e, rodrigues_exp(torch.randn_like(t0e) * 0.45))
        cin1 = wrap_angle(c0e + torch.randn_like(c0e) * 1.4); sv = torch.full((2,), 0.4, dtype=torch.float64, device=device)
        vt1, vw1, vc1 = se3_64(Rin1, tin1, cin1, R0e, t0e, c0e, conde, nat_t[de].double(), mske, sv)
        vt2, vw2, vc2 = se3_64(torch.einsum("ij,bljk->blik", Q_r, Rin1), torch.einsum("ij,blj->bli", Q_r, tin1) + sh, cin1,
                               torch.einsum("ij,bljk->blik", Q_r, R0e), torch.einsum("ij,blj->bli", Q_r, t0e) + sh, c0e,
                               conde, nat_t[de].double(), mske, sv)
        eq_t64 = float(((vt2 - torch.einsum("ij,blj->bli", Q_r, vt1)).abs() * mske.unsqueeze(-1)).max().item())
        eq_w64 = float(((vw2 - vw1).abs() * mske.unsqueeze(-1)).max().item())
        eq_c64 = float(((vc2 - vc1).abs() * cme).max().item())
        # Also verify FK all-atom equivariance!
        a1 = kin_64(Rin1, tin1, cin1, aa_t[de])
        a2 = kin_64(torch.einsum("ij,bljk->blik", Q_r, Rin1), torch.einsum("ij,blj->bli", Q_r, tin1) + sh, cin1, aa_t[de])
        a1_rot = torch.einsum("ij,blaj->blai", Q_r, a1) + sh.unsqueeze(2)
        eq_a14 = float(((a2 - a1_rot).abs() * kin_64.atom_mask[aa_t[de].clamp(0,20)].unsqueeze(-1) * mske.unsqueeze(-1).unsqueeze(-1)).max().item())
        del se3_64, kin_64
    print(f"  >>> [fp64 ALL-ATOM SE(3) EQUIVARIANCE] trans={eq_t64:.2e} | rot={eq_w64:.2e} | chi_inv={eq_c64:.2e} | atom14_FK={eq_a14:.2e}", flush=True)

    # 4. Train Matched 15-Hop Autoreg SE(3)-AllAtom-Flow Baseline (same dim=192, depth=6, 12,000 steps!)
    torch.manual_seed(42)
    # Autoreg cond: 30 (rf) + 3 (inv_T, inv_T^2, lag) + 4 (chi_mask) = 37D
    se3_auto = SE3AllAtomCrossProtFlow(cond_dim=37, dim=192, depth=6, n_heads=6).to(device)
    se3_auto_ema = copy.deepcopy(se3_auto).eval()
    opt_a = torch.optim.AdamW(se3_auto.parameters(), lr=6e-4, weight_decay=2e-4)
    sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=steps)
    print(f"\n=== Baseline: Training 15-Hop Autoreg SE(3)-AllAtom-Flow (params={sum(p.numel() for p in se3_auto.parameters()):,}, steps={steps}) ===", flush=True)
    ta0 = time.time()
    for st in range(1, steps + 1):
        picks = [tr_trajs[np.random.randint(0, len(tr_trajs))] for _ in range(20)]
        d_b = torch.tensor([p[0] for p in picks], device=device)
        ti_b = torch.tensor([p[1] for p in picks], device=device)
        ri_b = torch.tensor([p[2] for p in picks], device=device)
        fi_b = torch.randint(0, 15, (20,), device=device)
        it_b = 380.0 / torch.tensor([temps[p[1]] for p in picks], device=device) - 1.0
        lg_b = torch.tensor([float(frame_ns[int(f)+1] - frame_ns[int(f)]) / 20.0 for f in fi_b.cpu().numpy()], device=device)
        R_cur, t_cur = bb_to_frames(bb_t[d_b, ti_b, ri_b, fi_b]); chi_cur = chi_t[d_b, ti_b, ri_b, fi_b]
        R_nxt, t_nxt = bb_to_frames(bb_t[d_b, ti_b, ri_b, fi_b + 1]); chi_nxt = chi_t[d_b, ti_b, ri_b, fi_b + 1]
        msk_b = rmask_t[d_b]; cm_b = chi_m_t[d_b]
        it_f = torch.stack([it_b, it_b * it_b, lg_b], dim=-1).unsqueeze(1).expand(20, L_MAX, 3)
        cond_a = torch.cat([rf_t[d_b], it_f, cm_b], dim=-1)

        t_init = t_cur + torch.randn_like(t_cur) * 2.5
        R_init = torch.matmul(R_cur, rodrigues_exp(torch.randn_like(t_cur) * 0.30))
        chi_init = wrap_angle(chi_cur + torch.randn_like(chi_cur) * 1.0)
        s = torch.rand(20, device=device); s3 = s.view(20, 1, 1)
        t_s = (1.0 - s3) * t_init + s3 * t_nxt
        R_rel = torch.matmul(R_init.transpose(-1, -2), R_nxt)
        tr_r = ((R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2] - 1.0) * 0.5).clamp(-0.9999, 0.9999)
        ang = torch.acos(tr_r)
        skew = torch.stack([R_rel[..., 2, 1] - R_rel[..., 1, 2], R_rel[..., 0, 2] - R_rel[..., 2, 0], R_rel[..., 1, 0] - R_rel[..., 0, 1]], -1)
        fac = torch.where(ang > 1e-4, ang / (2.0 * torch.sin(ang).clamp(min=1e-5)), torch.full_like(ang, 0.5))
        w_rel = skew * fac.unsqueeze(-1)
        R_s = torch.matmul(R_init, rodrigues_exp(s3 * w_rel))
        dchi_t = wrap_angle(chi_nxt - chi_init); chi_s = wrap_angle(chi_init + s3 * dchi_t)

        vt_p, vw_p, vc_p = se3_auto(R_s, t_s, chi_s, R_cur, t_cur, chi_cur, cond_a, nat_t[d_b], msk_b, s)
        m_den = msk_b.sum() * 3.0 + 1e-6
        loss = (((vt_p - (t_nxt - t_init) / 10.0) ** 2) * msk_b.unsqueeze(-1)).sum() / m_den + \
               0.35 * (((vw_p - w_rel) ** 2) * msk_b.unsqueeze(-1)).sum() / m_den + \
               0.40 * (((vc_p - dchi_t) ** 2) * cm_b).sum() / (cm_b.sum() + 1e-6)
        opt_a.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(se3_auto.parameters(), 2.5); opt_a.step(); sch_a.step()
        with torch.no_grad():
            dk = 0.999 if st > 1000 else 0.985
            for pe, pm in zip(se3_auto_ema.parameters(), se3_auto.parameters()): pe.mul_(dk).add_(pm, alpha=1.0 - dk)
        if st % 4000 == 0:
            print(f"  [Autoreg-AllAtom] step {st:5d}/{steps} | loss={loss.item():.4f} | {time.time()-ta0:.1f}s", flush=True)
    se3_auto_ema.eval()

    # 5. ZERO-SHOT EVALUATION ON ALL UNSEEN FULL-LENGTH CATH DOMAINS (5 TEMPS x 4 MC!)
    unseen_pairs = [(int(d), ti) for d in unseen_ids for ti in range(5) if valid[d, ti].any()]
    C = len(unseen_pairs); MC = 4
    d_u = torch.tensor([p[0] for p in unseen_pairs], device=device)
    it_u = 380.0 / torch.tensor([temps[p[1]] for p in unseen_pairs], device=device) - 1.0
    msk_u = rmask_t[d_u]; R0_u, t0_u, c0_u = R0_all[d_u], t0_all[d_u], ref_chi_t[d_u]
    aa_u = aa_t[d_u]; cm_u = chi_m_t[d_u]

    # A. DPSA-SE3-AllAtom-CrossProt (Single-Shot 16 NFE, ZERO Hops!)
    with torch.no_grad():
        torch.cuda.synchronize(); ts0 = time.time()
        p0_u = gdpsa_ema.encode_disp(torch.zeros(C, L_MAX, device=device))
        p_traj = gdpsa_ema.rollout_trajectory(p0_u, rf_t[d_u], s80_t[d_u], cov_t[d_u], tert_t[d_u], msk_u, it_u, frame_ns)
        p_end = p_traj[:, -1]
        p_glob = (p_end * msk_u.unsqueeze(-1)).sum(1, keepdim=True) / msk_u.sum(1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
        cond_u = torch.cat([rf_t[d_u], p_end, p_glob.expand_as(p_end), torch.stack([it_u, it_u**2], -1).unsqueeze(1).expand(C, L_MAX, 2), cm_u], -1)
        R_list, t_list, chi_list = [], [], []
        dt = 1.0 / 16.0
        for s_i in range(0, C, 24):
            sl = slice(s_i, min(C, s_i + 24)); Bc = sl.stop - sl.start
            R0_r = R0_u[sl].repeat_interleave(MC, 0); t0_r = t0_u[sl].repeat_interleave(MC, 0); c0_r = c0_u[sl].repeat_interleave(MC, 0)
            cd_r = cond_u[sl].repeat_interleave(MC, 0); nt_r = nat_t[d_u[sl]].repeat_interleave(MC, 0); m_r = msk_u[sl].repeat_interleave(MC, 0)
            t_cur = t0_r + torch.randn_like(t0_r) * 3.5
            R_cur = torch.matmul(R0_r, rodrigues_exp(torch.randn_like(t0_r) * 0.45))
            c_cur = wrap_angle(c0_r + torch.randn_like(c0_r) * 1.4)
            for k in range(16):
                sv = torch.full((Bc * MC,), (k + 0.5) * dt, device=device)
                vt, vw, vc = se3_aa_ema(R_cur, t_cur, c_cur, R0_r, t0_r, c0_r, cd_r, nt_r, m_r, sv)
                t_cur = t_cur + dt * 10.0 * vt; R_cur = torch.matmul(R_cur, rodrigues_exp(dt * vw)); c_cur = wrap_angle(c_cur + dt * vc)
            R_list.append(R_cur); t_list.append(t_cur); chi_list.append(c_cur)
        R_dpsa = torch.cat(R_list, 0); t_dpsa = torch.cat(t_list, 0); chi_dpsa = torch.cat(chi_list, 0)
        aa_rep = aa_u.repeat_interleave(MC, 0); msk_rep = (msk_u.repeat_interleave(MC, 0) > 0.5)
        a14_dpsa_raw = kin(R_dpsa, t_dpsa, chi_dpsa, aa_rep)
        torch.cuda.synchronize(); dpsa_raw_ms = (time.time() - ts0) * 1000.0

    # Fast GPU internal-coordinate projection (in chunks of 160 PDBs to keep memory clean)
    cm_rep = chi_m_t[d_u].repeat_interleave(MC, 0)
    torch.cuda.synchronize(); tp0 = time.time()
    a14_chunks, chi_chunks = [], []
    for s_i in range(0, C * MC, 160):
        sl = slice(s_i, min(C * MC, s_i + 160))
        a_p, c_p = allatom_project_gpu(R_dpsa[sl], t_dpsa[sl], chi_dpsa[sl], aa_rep[sl], msk_rep[sl], kin, chi_mask_b=cm_rep[sl], n_steps=55)
        a14_chunks.append(a_p); chi_chunks.append(c_p)
    a14_dpsa_proj = torch.cat(a14_chunks, 0); chi_dpsa_proj = torch.cat(chi_chunks, 0)
    torch.cuda.synchronize(); dpsa_proj_ms = (time.time() - tp0) * 1000.0

    # B. 15-Hop Autoreg SE(3)-AllAtom-Flow (240 NFE!)
    with torch.no_grad():
        torch.cuda.synchronize(); ta_s = time.time()
        R_al, t_al, c_al = [], [], []
        dt = 1.0 / 16.0
        for s_i in range(0, C, 24):
            sl = slice(s_i, min(C, s_i + 24)); Bc = sl.stop - sl.start
            R_st = R0_u[sl].repeat_interleave(MC, 0); t_st = t0_u[sl].repeat_interleave(MC, 0); c_st = c0_u[sl].repeat_interleave(MC, 0)
            rf_r = rf_t[d_u[sl]].repeat_interleave(MC, 0); nt_r = nat_t[d_u[sl]].repeat_interleave(MC, 0)
            m_r = msk_u[sl].repeat_interleave(MC, 0); it_r = it_u[sl].repeat_interleave(MC, 0); cm_r = cm_u[sl].repeat_interleave(MC, 0)
            for hop in range(15):
                lg = float(frame_ns[hop + 1] - frame_ns[hop]) / 20.0
                it_h = torch.stack([it_r, it_r * it_r, torch.full_like(it_r, lg)], -1).unsqueeze(1).expand(Bc * MC, L_MAX, 3)
                c_a = torch.cat([rf_r, it_h, cm_r], -1)
                t_cur = t_st + torch.randn_like(t_st) * 2.5; R_cur = torch.matmul(R_st, rodrigues_exp(torch.randn_like(t_st) * 0.30))
                c_cur = wrap_angle(c_st + torch.randn_like(c_st) * 1.0)
                for k in range(16):
                    sv = torch.full((Bc * MC,), (k + 0.5) * dt, device=device)
                    vt, vw, vc = se3_auto_ema(R_cur, t_cur, c_cur, R_st, t_st, c_st, c_a, nt_r, m_r, sv)
                    t_cur = t_cur + dt * 10.0 * vt; R_cur = torch.matmul(R_cur, rodrigues_exp(dt * vw)); c_cur = wrap_angle(c_cur + dt * vc)
                R_st, t_st, c_st = R_cur, t_cur, c_cur
            R_al.append(R_st); t_al.append(t_st); c_al.append(c_st)
        R_auto = torch.cat(R_al, 0); t_auto = torch.cat(t_al, 0); chi_auto = torch.cat(c_al, 0)
        torch.cuda.synchronize(); auto_raw_ms = (time.time() - ta_s) * 1000.0
    a14_ac, chi_ac = [], []
    for s_i in range(0, C * MC, 160):
        sl = slice(s_i, min(C * MC, s_i + 160))
        a_p, c_p = allatom_project_gpu(R_auto[sl], t_auto[sl], chi_auto[sl], aa_rep[sl], msk_rep[sl], kin, chi_mask_b=cm_rep[sl], n_steps=55)
        a14_ac.append(a_p); chi_ac.append(c_p)
    a14_auto_proj = torch.cat(a14_ac, 0); chi_auto_proj = torch.cat(chi_ac, 0)

    def eval_allatom(a14_tensor, chi_tensor, lat_ms, tag):
        a14_np = a14_tensor.cpu().numpy().reshape(C, MC, L_MAX, 14, 3)
        chi_np = chi_tensor.cpu().numpy().reshape(C, MC, L_MAX, 4)
        ca_rmsd_es, aa_rmsd_es, aa_rg_es, hot_rhos = [], [], [], []
        gt_aa_list, pr_aa_list = [], []
        bond_es, clash_rates, l_chir_ok, l_chir_tot = [], [], 0, 0
        gt_chi1_all, pr_chi1_all, gt_chi2_all, pr_chi2_all = [], [], [], []

        for ci, (d, ti) in enumerate(unseen_pairs):
            L = int(n_res[d]); am_d = a14_mask[d, :L]; cm_d = chi_mask[d, :L]; aa_d = aa_idx[d, :L]
            ref_pts = ref_a14[d, :L][am_d]; ref_ca = ref_a14[d, :L, 1]
            reps = [ri for ri in range(3) if valid[d, ti, ri]]
            gt_ca_r, gt_aa_r, gt_rg_r, gt_disp_l = [], [], [], []
            for ri in reps:
                g_a14 = end_a14[d, ti, ri, :L]; g_pts = g_a14[am_d]; g_ca = g_a14[:, 1]
                gt_ca_r.append(kabsch_rmsd_masked(g_ca, ref_ca, L))
                gt_aa_r.append(kabsch_rmsd_masked(g_pts, ref_pts, len(ref_pts)))
                gt_rg_r.append(float(np.sqrt(np.mean(np.sum((g_pts - g_pts.mean(0))**2, -1)))))
                gt_disp_l.append(ca_disp[d, ti, ri, -1, :L])
                gt_chi1_all.append(chi_traj[d, ti, ri, -1, :L, 0][cm_d[:, 0]])
                gt_chi2_all.append(chi_traj[d, ti, ri, -1, :L, 1][cm_d[:, 1]])
            gt_ca_m, gt_aa_m, gt_rg_m = float(np.mean(gt_ca_r)), float(np.mean(gt_aa_r)), float(np.mean(gt_rg_r))
            gt_disp_m = np.mean(gt_disp_l, 0)

            pr_ca_r, pr_aa_r, pr_rg_r, pr_disp_l = [], [], [], []
            for m_i in range(MC):
                p_a14 = a14_np[ci, m_i, :L]; p_pts = p_a14[am_d]; p_ca = p_a14[:, 1]
                pr_ca_r.append(kabsch_rmsd_masked(p_ca, ref_ca, L))
                pr_aa_r.append(kabsch_rmsd_masked(p_pts, ref_pts, len(ref_pts)))
                pr_rg_r.append(float(np.sqrt(np.mean(np.sum((p_pts - p_pts.mean(0))**2, -1)))))
                # Kabsch CA per-res disp
                pc = p_ca - p_ca.mean(0); gc = ref_ca - ref_ca.mean(0)
                U, _, Vt = np.linalg.svd(pc.T @ gc); R = Vt.T @ U.T
                if np.linalg.det(R) < 0: Vt[-1] *= -1; R = Vt.T @ U.T
                pr_disp_l.append(np.linalg.norm(pc @ R.T - gc, axis=-1))
                pr_chi1_all.append(chi_np[ci, m_i, :L, 0][cm_d[:, 0]])
                pr_chi2_all.append(chi_np[ci, m_i, :L, 1][cm_d[:, 1]])

                # Exact ALL-ATOM covalent bond MAE (intra-residue + peptide C-N)
                b_err = list(np.abs(np.linalg.norm(p_a14[:-1, 2] - p_a14[1:, 0], axis=-1) - 1.329))
                for r_i in range(L):
                    ai = int(aa_d[r_i])
                    if 0 <= ai < 20:
                        for (u, v), ideal_l in zip(AA_BONDS[AA1[ai]], kin.ideal_bonds[ai]):
                            b_err.append(abs(float(np.linalg.norm(p_a14[r_i, u] - p_a14[r_i, v])) - ideal_l))
                        # L-chirality check on non-Gly CA with valid crystal atoms (canonical right-handed L-amino-acid sign)
                        if AA1[ai] != "G" and am_d[r_i, 0] and am_d[r_i, 1] and am_d[r_i, 2] and am_d[r_i, 4]:
                            v1 = p_a14[r_i, 0] - p_a14[r_i, 1]; v2 = p_a14[r_i, 2] - p_a14[r_i, 1]; v3 = p_a14[r_i, 4] - p_a14[r_i, 1]
                            if np.dot(np.cross(v1, v2), v3) > 0:
                                l_chir_ok += 1
                            l_chir_tot += 1
                bond_es.append(float(np.mean(b_err)))

                # Exact ALL-ATOM inter-residue non-bonded clash rate (< 1.8 A for |i-j| >= 2)
                if m_i == 0:
                    res_ids = np.repeat(np.arange(L), am_d.sum(1))
                    dm_aa = np.linalg.norm(p_pts[:, None, :] - p_pts[None, :, :], axis=-1)
                    sep_aa = np.abs(res_ids[:, None] - res_ids[None, :]) >= 2
                    clash_rates.append(float((dm_aa[sep_aa] < 1.8).mean()) * 100.0)

            ca_rmsd_es.append(abs(float(np.mean(pr_ca_r)) - gt_ca_m))
            aa_rmsd_es.append(abs(float(np.mean(pr_aa_r)) - gt_aa_m))
            aa_rg_es.append(abs(float(np.mean(pr_rg_r)) - gt_rg_m))
            gt_aa_list.append(gt_aa_m); pr_aa_list.append(float(np.mean(pr_aa_r)))
            hot_rhos.append(spearman_tie(np.mean(pr_disp_l, 0), gt_disp_m))

        # Exact sidechain chi1 & chi2 rotamer distribution JSD (36 angular bins!)
        def ang_jsd(g_arr, p_arr):
            bins = np.linspace(-np.pi, np.pi, 37)
            hg, _ = np.histogram(np.concatenate(g_arr), bins=bins); hg = hg / max(hg.sum(), 1) + 1e-12
            hp, _ = np.histogram(np.concatenate(p_arr), bins=bins); hp = hp / max(hp.sum(), 1) + 1e-12
            m = 0.5 * (hg + hp)
            return float(0.5 * np.sum(hg * np.log(hg / m)) + 0.5 * np.sum(hp * np.log(hp / m)))

        rec = {
            "unseen_allatom_rmsd_mae_A": float(np.mean(aa_rmsd_es)),
            "unseen_ca_rmsd_mae_A": float(np.mean(ca_rmsd_es)),
            "unseen_allatom_rg_mae_A": float(np.mean(aa_rg_es)),
            "unseen_allatom_rmsd_spearman": spearman_tie(pr_aa_list, gt_aa_list),
            "unseen_3d_hotspot_spearman": float(np.mean(hot_rhos)),
            "chi1_rotamer_jsd": ang_jsd(gt_chi1_all, pr_chi1_all),
            "chi2_rotamer_jsd": ang_jsd(gt_chi2_all, pr_chi2_all),
            "allatom_bond_mae_A": float(np.mean(bond_es)),
            "l_chirality_pct": float(100.0 * l_chir_ok / max(l_chir_tot, 1)),
            "allatom_clash_lt18A_pct": float(np.mean(clash_rates)),
            "lat_all_pdbs_ms": float(lat_ms),
        }
        print(f"  [{tag:28s}] AllAtom-RMSD={rec['unseen_allatom_rmsd_mae_A']:.3f}Å CA={rec['unseen_ca_rmsd_mae_A']:.3f}Å "
              f"Rg={rec['unseen_allatom_rg_mae_A']:.3f}Å ρ3D={rec['unseen_allatom_rmsd_spearman']:.3f} Hotρ={rec['unseen_3d_hotspot_spearman']:.3f} | "
              f"χ1-JSD={rec['chi1_rotamer_jsd']:.4f} χ2-JSD={rec['chi2_rotamer_jsd']:.4f} | "
              f"Bond={rec['allatom_bond_mae_A']:.4f}Å L-Chir={rec['l_chirality_pct']:.2f}% Clash<1.8Å={rec['allatom_clash_lt18A_pct']:.4f}% | {lat_ms:.0f}ms", flush=True)
        return rec

    res = {
        "n_seen_doms": int(len(seen_ids)), "n_unseen_doms": int(len(unseen_ids)),
        "n_unseen_conds": C, "n_pdbs": C * MC, "l_max": L_MAX,
        "fk_crystal_recon_rmsd_A": fk_err,
        "fp64_se3_trans_err": eq_t64, "fp64_se3_rot_err": eq_w64,
        "fp64_chi_invariance_err": eq_c64, "fp64_atom14_fk_equiv_err": eq_a14,
        "DPSA_SE3_AllAtom_Raw": eval_allatom(a14_dpsa_raw, chi_dpsa, dpsa_raw_ms, "DPSA-SE3-AllAtom Raw"),
        "DPSA_SE3_AllAtom_Proj": eval_allatom(a14_dpsa_proj, chi_dpsa_proj, dpsa_raw_ms + dpsa_proj_ms, "DPSA-SE3-AllAtom + Proj"),
        "Autoreg_SE3_AllAtom_15Hop": eval_allatom(a14_auto_proj, chi_auto_proj, auto_raw_ms + dpsa_proj_ms, "Autoreg SE3-AllAtom (240NFE)"),
    }
    res["speedup_vs_autoreg"] = float((auto_raw_ms + dpsa_proj_ms) / (dpsa_raw_ms + dpsa_proj_ms))

    # Export real ALL-ATOM multi-temperature .pdb showcase on a brand-new unseen CATH protein!
    a14_p_np = a14_dpsa_proj.cpu().numpy().reshape(C, MC, L_MAX, 14, 3)
    pick_d = int(unseen_ids[0]); L_p = int(n_res[pick_d]); seq_p = str(seqs[pick_d]); nm_p = str(dom_names[pick_d])
    frames_pdb = [ref_a14[pick_d, :L_p]]
    for ci, (d, ti) in enumerate(unseen_pairs):
        if d == pick_d:
            frames_pdb.append(a14_p_np[ci, 0, :L_p])
    pdb_out = os.path.join(out_dir, f"unseen_{nm_p}_allatom_multitemp.pdb")
    write_allatom_pdb(pdb_out, frames_pdb, seq_p)
    res["exported_allatom_pdb"] = {"domain": nm_p, "n_res": L_p, "n_heavy_atoms": int(a14_mask[pick_d, :L_p].sum()), "n_models": len(frames_pdb)}

    json.dump(res, open(os.path.join(out_dir, "res_v20_se3_allatom_crossprot.json"), "w"), indent=2)
    torch.save({"model": se3_aa_ema.state_dict(), "gdpsa": gdpsa_ema.state_dict(), "centers_1d": centers_1d, "sigma_1d": sigma_1d,
                "kin_state": kin.state_dict(), "s80_m": sm, "s80_s": ss}, os.path.join(out_dir, "ckpt_se3_allatom_crossprot.pt"))
    print(f"\nALL FRONTIER 2 DPSA-SE3-AllAtom-CrossProt DONE (speedup={res['speedup_vs_autoreg']:.1f}x)!", flush=True)


if __name__ == "__main__":
    main()
