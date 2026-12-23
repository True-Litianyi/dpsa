"""
Stage 3 FULL ("DPSA-Polymer-v1") Multi-Topology, 3-Species 3D PYGAMD v1.5.1 Data Factory
Supports arbitrary molecular graphs over up to 3 bead species (A=0, B=1, C/Solvent=2):

Training Families (3,000 runs, L=16 ~12,288 beads, 20,000 DPD steps each):
  1. diblock_AB   (600): Linear A_nA B_nB, N in [8, 20], f_A in [0.15, 0.50]
  2. triblock_ABA (500): Linear A_a B_b A_c (symmetric & asymmetric bridge chains)
  3. triblock_ABC (600): 3-species A_a B_b C_c with independent (alpha_AB, alpha_BC, alpha_AC)
  4. star3        (500): 3-arm stars (AB2 stars + 3-species ABC miktoarm stars!)
  5. comb         (400): Comb / graft copolymers (A-backbone with grafted B side-chains)
  6. solution_ABS (400): AB diblock + free solvent C beads (micelles, vesicles, ordered phases)

Brutal Zero-Shot OOD Test Suite (NEVER seen during training!):
  - OOD_Star4_Cycle        : 4-arm star copolymer (never saw degree-4 branch nodes!)
  - OOD_CyclicRing_Cycle   : Closed cyclic ring diblock A6-B6 (never saw rings!)
  - OOD_Blend_AB_HomoB     : A5B5 + B5 homopolymer blend (only saw monomeric solvent!)
  - OOD_ABC_Unseen_3Stage  : Unseen A4B5C4 (N=13) 3-component multi-stage protocol
  - OOD_L24_ABC_41k        : Zero-shot L=24 (41,472 beads) 3-component ABC 3-stage cycle
  - OOD_L32_N12_98k        : Zero-shot L=32 (98,304 beads, 8x volume!) unseen A4B8 3-stage cycle
"""

import os
import sys
import time
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.expanduser("~/pygamd_v1_5_1"))
import cupy as cp
import cupyx
import pygamd

RHO = 3.0
DT = 0.04
SNAP_EVERY = 500
N_STEPS_TRAIN = 20000
TYPE_NAMES = ["A", "B", "C"]


# ==============================================================================
# 1. General Polymer Topology Graph Builders -> (node_types, edges)
# ==============================================================================
def make_diblock_graph(nA, nB):
    types = [0] * nA + [1] * nB
    edges = [(i, i + 1) for i in range(nA + nB - 1)]
    return types, edges


def make_triblock_aba_graph(nA1, nB, nA2):
    types = [0] * nA1 + [1] * nB + [0] * nA2
    N = len(types)
    edges = [(i, i + 1) for i in range(N - 1)]
    return types, edges


def make_triblock_abc_graph(nA, nB, nC):
    types = [0] * nA + [1] * nB + [2] * nC
    N = len(types)
    edges = [(i, i + 1) for i in range(N - 1)]
    return types, edges


def make_star_graph(arms):
    """
    arms: list of (species_id, arm_len), joined at a central hub bead of arms[0][0].
    Supports 3-arm AB2, 3-arm ABC miktoarm, AND OOD 4-arm stars!
    """
    types = [arms[0][0]]  # hub node 0
    edges = []
    for sp, alen in arms:
        prev = 0
        for _ in range(alen):
            idx = len(types)
            types.append(sp)
            edges.append((prev, idx))
            prev = idx
    return types, edges


def make_comb_graph(n_back, n_grafts, graft_len):
    """A-backbone of length n_back with n_grafts B side-chains of length graft_len evenly spaced."""
    types = [0] * n_back
    edges = [(i, i + 1) for i in range(n_back - 1)]
    attach_pts = np.linspace(1, n_back - 2, n_grafts).round().astype(int)
    for ap in attach_pts:
        prev = int(ap)
        for _ in range(graft_len):
            idx = len(types)
            types.append(1)
            edges.append((prev, idx))
            prev = idx
    return types, edges


def make_ring_diblock_graph(nA, nB):
    """Closed cyclic ring A_{nA}-B_{nB} (OOD topology with ring-closing bond!)."""
    types = [0] * nA + [1] * nB
    N = nA + nB
    edges = [(i, (i + 1) % N) for i in range(N)]
    return types, edges


def place_molecule_coords(n_mols, node_types, edges, L, rng):
    """
    BFS spanning-tree random-walk placement for ANY connected molecular graph (chains, stars, combs, rings!).
    Returns (n_mols * V, 3) float32 coordinates in [-L/2, L/2).
    """
    V = len(node_types)
    adj = [[] for _ in range(V)]
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)

    # BFS traversal order from node 0
    visited = [False] * V
    order = []
    parent = {}
    q = [0]
    visited[0] = True
    while q:
        u = q.pop(0)
        order.append(u)
        for nb in adj[u]:
            if not visited[nb]:
                visited[nb] = True
                parent[nb] = u
                q.append(nb)

    pos = np.zeros((n_mols, V, 3), dtype=np.float32)
    pos[:, 0, :] = rng.uniform(-L / 2.0, L / 2.0, size=(n_mols, 3)).astype(np.float32)
    for node in order[1:]:
        p = parent[node]
        step = rng.normal(size=(n_mols, 3)).astype(np.float32)
        step = step / (np.linalg.norm(step, axis=-1, keepdims=True) + 1e-8) * 0.72
        pos[:, node, :] = pos[:, p, :] + step
    pos = ((pos + L / 2.0) % L) - L / 2.0
    return pos.reshape(n_mols * V, 3)


def write_general_mst(path, L, poly_types, poly_edges, mol_frac=1.0, add_type=-1, add_len=1, seed=0):
    """
    Write arbitrary polymer + optional additive (solvent C bead or homopolymer chain) to .mst!
    Returns (all_bond_i_np, all_bond_j_np, f_species_3, n_beads).
    """
    rng = np.random.default_rng(seed)
    target_beads = int(round(RHO * (L ** 3)))
    V_p = len(poly_types)

    if mol_frac >= 0.999 or add_type < 0:
        n_poly = max(1, int(round(target_beads / float(V_p))))
        n_add = 0
    else:
        n_poly = max(1, int(round(target_beads * mol_frac / float(V_p))))
        rem = max(0, target_beads - n_poly * V_p)
        n_add = rem // max(1, add_len)

    pos_p = place_molecule_coords(n_poly, poly_types, poly_edges, L, rng)
    types_list = [poly_types[j] for _ in range(n_poly) for j in range(V_p)]
    bond_i, bond_j = [], []
    bond_lines = []

    for m in range(n_poly):
        base = m * V_p
        for u, v in poly_edges:
            bi, bj = base + u, base + v
            bond_i.append(bi); bond_j.append(bj)
            bond_lines.append(f"\tP-P\t{bi}\t{bj}\n")

    if n_add > 0:
        add_types = [add_type] * add_len
        add_edges = [(i, i + 1) for i in range(add_len - 1)]
        pos_a = place_molecule_coords(n_add, add_types, add_edges, L, rng)
        pos_all = np.concatenate([pos_p, pos_a], axis=0)
        base_add = n_poly * V_p
        types_list.extend([add_type] * (n_add * add_len))
        if add_len > 1:
            for m in range(n_add):
                b0 = base_add + m * add_len
                for u, v in add_edges:
                    bi, bj = b0 + u, b0 + v
                    bond_i.append(bi); bond_j.append(bj)
                    bond_lines.append(f"\tP-P\t{bi}\t{bj}\n")
    else:
        pos_all = pos_p

    n_beads = pos_all.shape[0]
    t_arr = np.array(types_list, dtype=np.int32)
    f_species = np.array([(t_arr == 0).mean(), (t_arr == 1).mean(), (t_arr == 2).mean()], dtype=np.float32)

    # Always map species 0->A, 1->B, 2->C consistently so PYGAMD type IDs match!
    # Note: PYGAMD assigns internal type_id 0, 1, 2 in order of FIRST APPEARANCE in .mst!
    # So we store exact type_order mapping to decode back to canonical (A=0, B=1, C=2)!
    seen = []
    for tid in types_list:
        if tid not in seen:
            seen.append(tid)
            if len(seen) == 3:
                break

    lines = [
        "mst_version 1.0 # general_polymer\n",
        f"num_particles\n\t{n_beads}\n",
        "timestep\n\t0\n",
        "dimension\n\t3\n",
        f"box\n\t{L:.6f}\t{L:.6f}\t{L:.6f}\n",
        "position\n",
    ]
    lines.extend(f"\t{p[0]:.6f}\t{p[1]:.6f}\t{p[2]:.6f}\n" for p in pos_all)
    lines.append("type\n")
    lines.extend(f"\t{TYPE_NAMES[tid]}\n" for tid in types_list)
    if bond_lines:
        lines.append("bond\n")
        lines.extend(bond_lines)
    lines.append("mst_end\n")
    with open(path, "w") as f:
        f.writelines(lines)

    return np.array(bond_i, dtype=np.int32), np.array(bond_j, dtype=np.int32), f_species, seen


# ==============================================================================
# 2. Fast GPU 3-Species Field + Bond Extractor
# ==============================================================================
def build_gaussian_kernel_3d(G, L, sigma=0.85):
    dx = L / G
    coords = cp.fft.fftfreq(G, d=1.0 / G) * dx
    X, Y, Z = cp.meshgrid(coords, coords, coords, indexing="ij")
    K = cp.exp(-0.5 * (X * X + Y * Y + Z * Z) / (sigma * sigma))
    return cp.fft.rfftn(K / K.sum())


def extract_3species_fields_gpu(mst, L, G_fine, G_coarse, K_fft, bond_i_cp, bond_j_cp, seen_order):
    """
    Extracts canonical 3-species volume fractions (phi_A, phi_B) on G_fine^3
    (phi_C = 1 - phi_A - phi_B exactly!) + true covalent s_bond & b_stretch on G_coarse^3.
    """
    d_pos = mst.cu.d_pos
    xyz = d_pos[:, :3]
    raw_tid = cp.rint(d_pos[:, 3]).astype(cp.int32)

    # Remap PYGAMD first-appearance type_id -> canonical species (A=0, B=1, C=2)!
    lut = cp.asarray(seen_order + [0] * (4 - len(seen_order)), dtype=cp.int32)
    types = lut[raw_tid]

    u = ((xyz + L * 0.5) % L) / (L / G_fine)
    i0 = cp.floor(u).astype(cp.int32) % G_fine
    f = u - cp.floor(u)

    rhoA = cp.zeros((G_fine, G_fine, G_fine), dtype=cp.float32)
    rhoB = cp.zeros((G_fine, G_fine, G_fine), dtype=cp.float32)
    rhoC = cp.zeros((G_fine, G_fine, G_fine), dtype=cp.float32)
    isA = (types == 0).astype(cp.float32)
    isB = (types == 1).astype(cp.float32)
    isC = (types == 2).astype(cp.float32)

    for dx_i in (0, 1):
        wx = (1.0 - f[:, 0]) if dx_i == 0 else f[:, 0]
        ix = (i0[:, 0] + dx_i) % G_fine
        for dy_i in (0, 1):
            wy = (1.0 - f[:, 1]) if dy_i == 0 else f[:, 1]
            iy = (i0[:, 1] + dy_i) % G_fine
            wxy = wx * wy
            for dz_i in (0, 1):
                wz = (1.0 - f[:, 2]) if dz_i == 0 else f[:, 2]
                iz = (i0[:, 2] + dz_i) % G_fine
                w = wxy * wz
                cupyx.scatter_add(rhoA, (ix, iy, iz), w * isA)
                cupyx.scatter_add(rhoB, (ix, iy, iz), w * isB)
                cupyx.scatter_add(rhoC, (ix, iy, iz), w * isC)

    rA = cp.fft.irfftn(cp.fft.rfftn(rhoA) * K_fft, s=(G_fine, G_fine, G_fine))
    rB = cp.fft.irfftn(cp.fft.rfftn(rhoB) * K_fft, s=(G_fine, G_fine, G_fine))
    rC = cp.fft.irfftn(cp.fft.rfftn(rhoC) * K_fft, s=(G_fine, G_fine, G_fine))
    tot = cp.maximum(rA + rB + rC, 1e-4)
    phi_AB = cp.stack([rA / tot, rB / tot], axis=-1)  # (G_fine, G_fine, G_fine, 2) in [0, 1]!

    rtag = mst.cu.d_rtag
    ri = xyz[rtag[bond_i_cp]]
    rj = xyz[rtag[bond_j_cp]]
    dr = rj - ri
    dr = dr - L * cp.rint(dr / L)
    r2 = cp.sum(dr * dr, axis=-1)
    bhat = dr / cp.sqrt(r2 + 1e-8)[:, None]

    mid = ri + 0.5 * dr
    mc = cp.floor(((mid + L * 0.5) % L) / (L / G_coarse)).astype(cp.int32) % G_coarse
    flat_c = mc[:, 0] * (G_coarse * G_coarse) + mc[:, 1] * G_coarse + mc[:, 2]
    n_cells = G_coarse ** 3

    cnt = cp.bincount(flat_c, minlength=n_cells).astype(cp.float32) + 1e-6
    qxx = cp.bincount(flat_c, weights=bhat[:, 0] * bhat[:, 0] - 1.0 / 3.0, minlength=n_cells) / cnt
    qyy = cp.bincount(flat_c, weights=bhat[:, 1] * bhat[:, 1] - 1.0 / 3.0, minlength=n_cells) / cnt
    qzz = cp.bincount(flat_c, weights=bhat[:, 2] * bhat[:, 2] - 1.0 / 3.0, minlength=n_cells) / cnt
    qxy = cp.bincount(flat_c, weights=bhat[:, 0] * bhat[:, 1], minlength=n_cells) / cnt
    qxz = cp.bincount(flat_c, weights=bhat[:, 0] * bhat[:, 2], minlength=n_cells) / cnt
    qyz = cp.bincount(flat_c, weights=bhat[:, 1] * bhat[:, 2], minlength=n_cells) / cnt
    tr_q2 = qxx * qxx + qyy * qyy + qzz * qzz + 2.0 * (qxy * qxy + qxz * qxz + qyz * qyz)
    s_bond = cp.sqrt(cp.maximum(1.5 * tr_q2, 0.0)).reshape(G_coarse, G_coarse, G_coarse)
    b_stretch = (cp.bincount(flat_c, weights=r2, minlength=n_cells) / cnt).reshape(G_coarse, G_coarse, G_coarse)

    return (
        cp.asnumpy(phi_AB).astype(np.float16),
        cp.asnumpy(s_bond).astype(np.float16),
        cp.asnumpy(b_stretch).astype(np.float16),
    )


def set_dpd_matrix(fn, present_species, alpha_3x3):
    for i_idx, sp_i in enumerate(present_species):
        for j_idx in range(i_idx, len(present_species)):
            sp_j = present_species[j_idx]
            fn.setParams(
                type_i=TYPE_NAMES[sp_i],
                type_j=TYPE_NAMES[sp_j],
                alpha=float(alpha_3x3[sp_i, sp_j]),
                sigma=3.0,
            )


def run_general_job(out_npz, spec, K_cache):
    L = spec["L"]
    tmp_mst = out_npz.replace(".npz", ".mst")
    bi_np, bj_np, f_sp, seen = write_general_mst(
        tmp_mst, L, spec["poly_types"], spec["poly_edges"],
        mol_frac=spec["mol_frac"], add_type=spec["add_type"],
        add_len=spec["add_len"], seed=spec["seed"]
    )
    G_fine, G_coarse = int(round(L)), int(round(L)) // 2
    if G_fine not in K_cache:
        K_cache[G_fine] = build_gaussian_kernel_3d(G_fine, float(L))
    K_fft = K_cache[G_fine]
    bi_cp, bj_cp = cp.asarray(bi_np, dtype=cp.int32), cp.asarray(bj_np, dtype=cp.int32)

    mst = pygamd.snapshot.read(tmp_mst)
    app = pygamd.application.dynamics(info=mst, dt=DT, sort=True)
    fn = pygamd.force.dpd(info=mst, rcut=1.0)
    first_a = np.array(spec["warmup"][0][0] if spec["warmup"] else spec["stages"][0][0], dtype=np.float32)
    set_dpd_matrix(fn, seen, first_a)
    app.add(fn)

    fb = pygamd.force.bond(info=mst, func="harmonic")
    fb.setParams(bond_type="P-P", param=[4.0, 0.0])
    app.add(fb)

    gw = pygamd.integration.gwvv(info=mst, group="all", dpd_force=fn)
    app.add(gw)

    for (a_mat, n_st) in spec["warmup"]:
        set_dpd_matrix(fn, seen, np.array(a_mat, dtype=np.float32))
        if n_st > 0:
            app.run(int(n_st))

    phis, sbs, bss = [], [], []
    p0, s0, b0 = extract_3species_fields_gpu(mst, float(L), G_fine, G_coarse, K_fft, bi_cp, bj_cp, seen)
    phis.append(p0); sbs.append(s0); bss.append(b0)

    for (a_mat, n_st) in spec["stages"]:
        set_dpd_matrix(fn, seen, np.array(a_mat, dtype=np.float32))
        for _ in range(int(n_st) // SNAP_EVERY):
            app.run(SNAP_EVERY)
            pf, sf, bf = extract_3species_fields_gpu(mst, float(L), G_fine, G_coarse, K_fft, bi_cp, bj_cp, seen)
            phis.append(pf); sbs.append(sf); bss.append(bf)

    # Save canonical graph + recipe metadata alongside fields!
    edges_arr = np.array(spec["poly_edges"], dtype=np.int32)
    stages_a = np.array([s[0] for s in spec["stages"]], dtype=np.float32)
    stages_t = np.array([s[1] for s in spec["stages"]], dtype=np.float32)
    np.savez_compressed(
        out_npz,
        phi_AB=np.stack(phis, 0),
        s_bond=np.stack(sbs, 0),
        b_stretch=np.stack(bss, 0),
        L=np.float32(L),
        poly_types=np.array(spec["poly_types"], dtype=np.int32),
        poly_edges=edges_arr,
        mol_frac=np.float32(spec["mol_frac"]),
        add_type=np.int32(spec["add_type"]),
        add_len=np.int32(spec["add_len"]),
        f_species=f_sp,
        stages_alpha=stages_a,
        stages_steps=stages_t,
        family=spec["family"],
        protocol=spec["protocol"],
    )
    if os.path.exists(tmp_mst):
        os.remove(tmp_mst)


def make_alpha(ab, bc=25.0, ac=25.0):
    return [[25.0, ab, ac], [ab, 25.0, bc], [ac, bc, 25.0]]


def smoke_test(out_dir):
    """Test ALL 9 topologies (6 train + 3 OOD) for 500 steps each (~15s total) on GPU!"""
    os.makedirs(out_dir, exist_ok=True)
    tests = [
        ("smoke_AB", *make_diblock_graph(5, 5), 1.0, -1, 1, make_alpha(50.0)),
        ("smoke_ABA", *make_triblock_aba_graph(3, 6, 3), 1.0, -1, 1, make_alpha(52.0)),
        ("smoke_ABC", *make_triblock_abc_graph(4, 4, 4), 1.0, -1, 1, make_alpha(55.0, 55.0, 65.0)),
        ("smoke_star3", *make_star_graph([(0, 4), (1, 4), (2, 4)]), 1.0, -1, 1, make_alpha(52.0, 52.0, 60.0)),
        ("smoke_comb", *make_comb_graph(8, 3, 2), 1.0, -1, 1, make_alpha(55.0)),
        ("smoke_solABS", *make_diblock_graph(5, 5), 0.60, 2, 1, make_alpha(50.0, 26.0, 62.0)),
        ("smoke_OOD_star4", *make_star_graph([(0, 4), (1, 4), (1, 4), (1, 4)]), 1.0, -1, 1, make_alpha(60.0)),
        ("smoke_OOD_ring", *make_ring_diblock_graph(6, 6), 1.0, -1, 1, make_alpha(55.0)),
        ("smoke_OOD_blend", *make_diblock_graph(5, 5), 0.70, 1, 5, make_alpha(52.0)),
    ]
    K_cache = {}
    t0 = time.time()
    for i, (name, pt, pe, mf, at, al, amat) in enumerate(tests):
        spec = {
            "L": 16, "poly_types": pt, "poly_edges": pe, "mol_frac": mf,
            "add_type": at, "add_len": al, "warmup": [], "stages": [(amat, 500)],
            "seed": 999 + i, "family": name, "protocol": name,
        }
        p = os.path.join(out_dir, f"{name}.npz")
        run_general_job(p, spec, K_cache)
        d = np.load(p)
        print(f"  PASS {name:<16} | phi_AB={d['phi_AB'].shape} | f_sp={np.round(d['f_species'],3)} | bs={d['b_stretch'].mean():.3f}")
        os.remove(p)
    print(f"ALL 9 TOPOLOGIES PASSED PYGAMD v1.5.1 SMOKE TEST in {time.time()-t0:.1f}s!")


def build_full_job_list():
    """
    Build deterministic 3,024-job Stage 3 FULL dataset:
      - 3,000 L=16 training trajectories across 6 distinct polymer/soft-matter topology families
      - 24 brutal Zero-Shot OOD test trajectories (4-arm Star, Cyclic Ring, Homopolymer Blend,
        unseen 3-component ABC, L=24 41.5k ABC, and L=32 98,304-bead 8x-volume box!)
    """
    rng = np.random.default_rng(202603)
    jobs = []
    jid = 0

    def add_train(fname, fam, pt, pe, mf, at, al, a_mat, pre_mat):
        nonlocal jid
        warmup = [(pre_mat, 6000)] if (jid % 3 == 0) else [(make_alpha(25.0, 25.0, 25.0), 500)]
        jobs.append((fname, {
            "L": 16, "poly_types": pt, "poly_edges": pe, "mol_frac": mf,
            "add_type": at, "add_len": al, "warmup": warmup,
            "stages": [(a_mat, N_STEPS_TRAIN)],
            "seed": 100000 + jid, "family": fam, "protocol": "const",
        }))
        jid += 1

    # 1. diblock_AB (600 runs): N in {8, 10, 14, 16, 20}, fA in [0.15, 0.50]
    ab_choices = [
        (2, 6), (3, 5), (4, 4),                   # N=8
        (2, 8), (3, 7), (4, 6), (5, 5),           # N=10
        (3, 11), (5, 9), (7, 7),                  # N=14
        (3, 13), (4, 12), (6, 10), (8, 8),        # N=16
        (4, 16), (6, 14), (8, 12), (10, 10),      # N=20
    ]
    for i in range(600):
        nA, nB = ab_choices[i % len(ab_choices)]
        fA = nA / float(nA + nB)
        ahi = 84.0 if fA < 0.25 else (74.0 if fA < 0.38 else 64.0)
        ab = float(rng.uniform(25.5, ahi))
        pt, pe = make_diblock_graph(nA, nB)
        add_train(f"train_AB_{i:04d}.npz", "diblock_AB", pt, pe, 1.0, -1, 1, make_alpha(ab), make_alpha(ahi - 4.0))

    # 2. triblock_ABA (500 runs): symmetric & asymmetric bridge chains
    aba_choices = [
        (2, 6, 2), (3, 4, 3), (2, 8, 2), (3, 6, 3), (4, 4, 4),
        (2, 10, 2), (3, 8, 3), (4, 8, 4), (5, 6, 5), (2, 8, 4), (3, 9, 6),
    ]
    for i in range(500):
        a1, b, a2 = aba_choices[i % len(aba_choices)]
        ab = float(rng.uniform(26.0, 76.0))
        pt, pe = make_triblock_aba_graph(a1, b, a2)
        add_train(f"train_ABA_{i:04d}.npz", "triblock_ABA", pt, pe, 1.0, -1, 1, make_alpha(ab), make_alpha(68.0))

    # 3. triblock_ABC (600 runs): true 3-species independent (alpha_AB, alpha_BC, alpha_AC)!
    abc_choices = [
        (3, 3, 3), (4, 4, 4), (5, 5, 5), (3, 6, 3), (4, 6, 4),
        (2, 6, 4), (3, 4, 5), (4, 3, 5), (5, 3, 4), (3, 5, 6),
    ]
    for i in range(600):
        nA, nB, nC = abc_choices[i % len(abc_choices)]
        ab = float(rng.uniform(26.0, 76.0))
        bc = float(rng.uniform(26.0, 76.0))
        ac = float(rng.uniform(26.0, 82.0))
        pt, pe = make_triblock_abc_graph(nA, nB, nC)
        add_train(f"train_ABC_{i:04d}.npz", "triblock_ABC", pt, pe, 1.0, -1, 1,
                  make_alpha(ab, bc, ac), make_alpha(64.0, 64.0, 72.0))

    # 4. star3 (500 runs): 3-arm AB2 stars & 3-species ABC miktoarm stars!
    star3_choices = [
        [(0, 3), (1, 3), (1, 3)], [(0, 4), (1, 4), (1, 4)], [(0, 5), (1, 5), (1, 5)],
        [(0, 3), (1, 5), (1, 5)], [(0, 5), (1, 3), (1, 3)],
        [(0, 3), (1, 3), (2, 3)], [(0, 4), (1, 4), (2, 4)], [(0, 5), (1, 4), (2, 3)],
        [(0, 4), (1, 5), (2, 5)], [(0, 3), (1, 4), (2, 5)],
    ]
    for i in range(500):
        arms = star3_choices[i % len(star3_choices)]
        has_c = any(sp == 2 for sp, _ in arms)
        ab = float(rng.uniform(26.0, 78.0))
        bc = float(rng.uniform(26.0, 78.0)) if has_c else 25.0
        ac = float(rng.uniform(26.0, 80.0)) if has_c else 25.0
        pt, pe = make_star_graph(arms)
        add_train(f"train_STAR3_{i:04d}.npz", "star3", pt, pe, 1.0, -1, 1,
                  make_alpha(ab, bc, ac), make_alpha(66.0, 66.0 if has_c else 25.0, 70.0 if has_c else 25.0))

    # 5. comb (400 runs): A-backbone with grafted B side-chains!
    comb_choices = [
        (6, 2, 2), (6, 2, 3), (8, 3, 2), (8, 3, 3), (8, 2, 4),
        (10, 3, 2), (10, 4, 2), (10, 3, 3), (6, 3, 2),
    ]
    for i in range(400):
        nb, ng, gl = comb_choices[i % len(comb_choices)]
        ab = float(rng.uniform(26.0, 80.0))
        pt, pe = make_comb_graph(nb, ng, gl)
        add_train(f"train_COMB_{i:04d}.npz", "comb", pt, pe, 1.0, -1, 1, make_alpha(ab), make_alpha(70.0))

    # 6. solution_ABS (400 runs): AB diblock + free solvent C beads (selective & non-selective!)
    sol_ab = [(3, 7), (4, 6), (5, 5), (6, 6), (4, 8), (6, 10)]
    for i in range(400):
        nA, nB = sol_ab[i % len(sol_ab)]
        mf = float(rng.uniform(0.35, 0.90))
        ab = float(rng.uniform(28.0, 75.0))
        # Selective solvent: B likes C (bc low 25..38), A dislikes C (ac high 30..75), or vice versa!
        if i % 2 == 0:
            bc = float(rng.uniform(25.0, 40.0)); ac = float(rng.uniform(28.0, 78.0))
        else:
            ac = float(rng.uniform(25.0, 40.0)); bc = float(rng.uniform(28.0, 78.0))
        pt, pe = make_diblock_graph(nA, nB)
        add_train(f"train_SOL_{i:04d}.npz", "solution_ABS", pt, pe, mf, 2, 1,
                  make_alpha(ab, bc, ac), make_alpha(62.0, 26.0, 68.0))

    # ==========================================================================
    # BRUTAL ZERO-SHOT OOD TEST SUITE (24 Runs — NEVER seen topologies & L=32 98k beads!)
    # ==========================================================================
    ood_specs = [
        # 1. UNSEEN 4-ARM STAR (degree-4 branch hub!) 3-stage thermal cycle
        ("OOD_L16_Star4_3Stage", 16, "star4", *make_star_graph([(0, 4), (1, 4), (1, 4), (1, 4)]), 1.0, -1, 1,
         [(make_alpha(70.0), 7000), (make_alpha(30.0), 5000), (make_alpha(60.0), 8000)], 4),
        # 2. UNSEEN CYCLIC RING DIBLOCK (closed ring topology!) 3-stage cycle
        ("OOD_L16_Ring_A6B6_3Stage", 16, "ring", *make_ring_diblock_graph(6, 6), 1.0, -1, 1,
         [(make_alpha(64.0), 7000), (make_alpha(30.0), 5000), (make_alpha(52.0), 8000)], 4),
        # 3. UNSEEN HOMOPOLYMER BLEND (A5B5 + B5 chains, only saw monomeric solvent!)
        ("OOD_L16_Blend_AB_HomoB", 16, "blend", *make_diblock_graph(5, 5), 0.70, 1, 5,
         [(make_alpha(38.0), 10000), (make_alpha(62.0), 10000)], 4),
        # 4. UNSEEN 3-COMPONENT ABC (A4B5C4, N=13!) independent multi-stage switching
        ("OOD_L16_ABC_N13_3Stage", 16, "triblock_ABC", *make_triblock_abc_graph(4, 5, 4), 1.0, -1, 1,
         [(make_alpha(62.0, 62.0, 74.0), 7000), (make_alpha(30.0, 62.0, 34.0), 5000), (make_alpha(56.0, 56.0, 68.0), 8000)], 4),
        # 5. ZERO-SHOT L=24 (41,472 beads) 3-COMPONENT ABC 3-stage cycle!
        ("OOD_L24_ABC_41k_3Stage", 24, "triblock_ABC", *make_triblock_abc_graph(4, 4, 4), 1.0, -1, 1,
         [(make_alpha(64.0, 64.0, 74.0), 7000), (make_alpha(30.0, 30.0, 32.0), 5000), (make_alpha(58.0, 58.0, 68.0), 8000)], 3),
        # 6. ZERO-SHOT L=24 (41,472 beads) 4-ARM STAR 3-stage cycle!
        ("OOD_L24_Star4_41k_3Stage", 24, "star4", *make_star_graph([(0, 4), (1, 4), (1, 4), (1, 4)]), 1.0, -1, 1,
         [(make_alpha(70.0), 7000), (make_alpha(30.0), 5000), (make_alpha(60.0), 8000)], 3),
        # 7. ZERO-SHOT L=32 (98,304 BEADS — 8x TRAINING VOLUME!!) unseen N=12 A4B8!
        ("OOD_L32_N12_98k_3Stage", 32, "diblock_AB", *make_diblock_graph(4, 8), 1.0, -1, 1,
         [(make_alpha(64.0), 7000), (make_alpha(30.0), 5000), (make_alpha(54.0), 8000)], 2),
    ]
    for pname, L, fam, pt, pe, mf, at, al, stages, n_seeds in ood_specs:
        for s in range(n_seeds):
            fname = f"test_{pname}_s{s}.npz"
            jobs.append((fname, {
                "L": L, "poly_types": pt, "poly_edges": pe, "mol_frac": mf,
                "add_type": at, "add_len": al,
                "warmup": [(make_alpha(25.0, 25.0, 25.0), 500)],
                "stages": stages, "seed": 500000 + jid, "family": fam, "protocol": pname,
            }))
            jid += 1

    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data_stage3_full")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=2)
    parser.add_argument("--min_idx", type=int, default=0)
    parser.add_argument("--max_idx", type=int, default=999999)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)

    if args.smoke_test:
        smoke_test(args.data_dir)
        return

    jobs = build_full_job_list()
    my_jobs = [j for idx, j in enumerate(jobs) if (args.min_idx <= idx < args.max_idx) and (idx % args.num_shards == args.shard)]
    if args.reverse:
        my_jobs = list(reversed(my_jobs))
    print(f"[Stage3-FULL Shard {args.shard}/{args.num_shards} range={args.min_idx}:{args.max_idx} rev={args.reverse}] My jobs={len(my_jobs)}")
    K_cache = {}
    t0 = time.time()
    done_cnt = 0
    for k, (fname, spec) in enumerate(my_jobs):
        out_path = os.path.join(args.data_dir, fname)
        if os.path.exists(out_path):
            done_cnt += 1
            continue
        run_general_job(out_path, spec, K_cache)
        done_cnt += 1
        if done_cnt % 25 == 0 or k + 1 == len(my_jobs) or k == 0:
            rate = (k + 1) / max(1e-3, time.time() - t0)
            eta_min = (len(my_jobs) - k - 1) / max(1e-5, rate) / 60.0
            print(f"  [Shard {args.shard}] {done_cnt}/{len(my_jobs)} done | last={fname} | elapsed={(time.time()-t0)/60:.1f}m | ETA={eta_min:.1f}m")


if __name__ == "__main__":
    main()
