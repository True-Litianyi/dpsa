"""
Clean, standalone 3D Diblock Copolymer (A5B5) DPD trajectory generator using PYGAMD v1.5.1 (CuPy).
Supports multi-GPU parallel workers (--worker / --num_workers) and saves compact 3D field +
true microscopic covalent bond orientation/stretch tensors (.npz).
"""

import os
import time
import argparse
import numpy as np
import cupy as cp
import cupyx
import pygamd


def write_a5b5_mst(path, L=16.0, rho=3.0, seed=0):
    rng = np.random.default_rng(seed)
    n_chains = int(round(rho * (L ** 3) / 10.0))
    n_beads = n_chains * 10
    pos = np.zeros((n_beads, 3), dtype=np.float32)
    pos[0::10] = rng.uniform(-L / 2.0, L / 2.0, size=(n_chains, 3))
    for j in range(1, 10):
        step = rng.normal(size=(n_chains, 3))
        step = step / (np.linalg.norm(step, axis=-1, keepdims=True) + 1e-8) * 0.75
        pos[j::10] = pos[(j - 1)::10] + step
    pos = ((pos + L / 2.0) % L) - L / 2.0

    lines = [
        "mst_version 1.0 # generated\n",
        f"num_particles\n\t{n_beads}\n",
        "timestep\n\t0\n",
        "dimension\n\t3\n",
        f"box\n\t{L:.6f}\t{L:.6f}\t{L:.6f}\n",
        "position\n",
    ]
    lines.extend(f"\t{p[0]:.6f}\t{p[1]:.6f}\t{p[2]:.6f}\n" for p in pos)
    lines.append("type\n")
    lines.append(("\tA\n" * 5 + "\tB\n" * 5) * n_chains)
    lines.append("bond\n")
    for c in range(n_chains):
        base = c * 10
        for j in range(9):
            bt = "A-A" if j < 4 else ("A-B" if j == 4 else "B-B")
            lines.append(f"\t{bt}\t{base + j}\t{base + j + 1}\n")
    lines.append("mst_end\n")
    with open(path, "w") as f:
        f.writelines(lines)
    return n_chains, n_beads


def build_gaussian_kernel_3d(G, L, sigma=0.85):
    dx = L / G
    coords = cp.fft.fftfreq(G, d=1.0 / G) * dx
    X, Y, Z = cp.meshgrid(coords, coords, coords, indexing="ij")
    K = cp.exp(-0.5 * (X * X + Y * Y + Z * Z) / (sigma * sigma))
    K = K / K.sum()
    return cp.fft.rfftn(K)


def extract_3d_fields_gpu(mst, L, G_fine, G_coarse, K_fft, bond_tag_i, bond_tag_j):
    d_pos = mst.cu.d_pos
    xyz = d_pos[:, :3]
    types = cp.rint(d_pos[:, 3]).astype(cp.int32)

    u = ((xyz + L * 0.5) % L) / (L / G_fine)
    i0 = cp.floor(u).astype(cp.int32) % G_fine
    f = u - cp.floor(u)

    rhoA = cp.zeros((G_fine, G_fine, G_fine), dtype=cp.float32)
    rhoB = cp.zeros((G_fine, G_fine, G_fine), dtype=cp.float32)
    isA, isB = (types == 0).astype(cp.float32), (types == 1).astype(cp.float32)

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

    rhoA_s = cp.fft.irfftn(cp.fft.rfftn(rhoA) * K_fft, s=(G_fine, G_fine, G_fine))
    rhoB_s = cp.fft.irfftn(cp.fft.rfftn(rhoB) * K_fft, s=(G_fine, G_fine, G_fine))
    phi_fine = (rhoA_s - rhoB_s) / (rhoA_s + rhoB_s + 1e-4)

    rtag = mst.cu.d_rtag
    ri, rj = xyz[rtag[bond_tag_i]], xyz[rtag[bond_tag_j]]
    dr = rj - ri
    dr = dr - L * cp.rint(dr / L)
    r2 = cp.sum(dr * dr, axis=-1)
    bhat = dr / cp.sqrt(r2 + 1e-8)[:, None]

    mid = ri + 0.5 * dr
    mc = cp.floor(((mid + L * 0.5) % L) / (L / G_coarse)).astype(cp.int32) % G_coarse
    flat_c = mc[:, 0] * (G_coarse * G_coarse) + mc[:, 1] * G_coarse + mc[:, 2]
    n_cells = G_coarse ** 3
    cnt = cp.bincount(flat_c, minlength=n_cells).astype(cp.float32) + 1e-6

    qxx = cp.bincount(flat_c, weights=bhat[:, 0] ** 2 - 1.0 / 3.0, minlength=n_cells) / cnt
    qyy = cp.bincount(flat_c, weights=bhat[:, 1] ** 2 - 1.0 / 3.0, minlength=n_cells) / cnt
    qzz = cp.bincount(flat_c, weights=bhat[:, 2] ** 2 - 1.0 / 3.0, minlength=n_cells) / cnt
    qxy = cp.bincount(flat_c, weights=bhat[:, 0] * bhat[:, 1], minlength=n_cells) / cnt
    qxz = cp.bincount(flat_c, weights=bhat[:, 0] * bhat[:, 2], minlength=n_cells) / cnt
    qyz = cp.bincount(flat_c, weights=bhat[:, 1] * bhat[:, 2], minlength=n_cells) / cnt
    tr_q2 = qxx ** 2 + qyy ** 2 + qzz ** 2 + 2.0 * (qxy ** 2 + qxz ** 2 + qyz ** 2)
    s_bond = cp.sqrt(cp.maximum(1.5 * tr_q2, 0.0)).reshape(G_coarse, G_coarse, G_coarse)
    b_stretch = (cp.bincount(flat_c, weights=r2, minlength=n_cells) / cnt).reshape(G_coarse, G_coarse, G_coarse)
    return (
        cp.asnumpy(phi_fine).astype(np.float16),
        cp.asnumpy(s_bond).astype(np.float16),
        cp.asnumpy(b_stretch).astype(np.float16),
    )


def run_trajectory(mst_path, n_chains, L, G_fine, G_coarse, K_fft, warmup_stages, record_stages, snap_every=500):
    ti = [c * 10 + j for c in range(n_chains) for j in range(9)]
    tj = [c * 10 + j + 1 for c in range(n_chains) for j in range(9)]
    bond_i, bond_j = cp.asarray(ti, dtype=cp.int32), cp.asarray(tj, dtype=cp.int32)

    mst = pygamd.snapshot.read(mst_path)
    app = pygamd.application.dynamics(info=mst, dt=0.04, sort=True)
    fn = pygamd.force.dpd(info=mst, rcut=1.0)
    first_a = warmup_stages[0][0] if warmup_stages else record_stages[0][0]
    fn.setParams(type_i="A", type_j="A", alpha=25.0, sigma=3.0)
    fn.setParams(type_i="B", type_j="B", alpha=25.0, sigma=3.0)
    fn.setParams(type_i="A", type_j="B", alpha=float(first_a), sigma=3.0)
    app.add(fn)
    fb = pygamd.force.bond(info=mst, func="harmonic")
    for bt in ("A-A", "A-B", "B-B"):
        fb.setParams(bond_type=bt, param=[4.0, 0.0])
    app.add(fb)
    app.add(pygamd.integration.gwvv(info=mst, group="all", dpd_force=fn))

    for aw, sw in warmup_stages:
        fn.setParams(type_i="A", type_j="B", alpha=float(aw), sigma=3.0)
        if sw > 0:
            app.run(sw)

    phis, sbs, bss = [], [], []
    p0, s0, b0 = extract_3d_fields_gpu(mst, L, G_fine, G_coarse, K_fft, bond_i, bond_j)
    phis.append(p0); sbs.append(s0); bss.append(b0)
    for ar, sr in record_stages:
        fn.setParams(type_i="A", type_j="B", alpha=float(ar), sigma=3.0)
        for _ in range(sr // snap_every):
            app.run(snap_every)
            pf, sf, bf = extract_3d_fields_gpu(mst, L, G_fine, G_coarse, K_fft, bond_i, bond_j)
            phis.append(pf); sbs.append(sf); bss.append(bf)
    return np.stack(phis, 0), np.stack(sbs, 0), np.stack(bss, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data_3d_dpd")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--n_train", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    tmp_dir = os.path.join(args.data_dir, f"_tmp_w{args.worker}")
    os.makedirs(tmp_dir, exist_ok=True)
    os.chdir(tmp_dir)

    K16 = build_gaussian_kernel_3d(16, 16.0, sigma=0.85)
    rng = np.random.default_rng(2026)
    alphas = rng.uniform(25.0, 60.0, size=args.n_train)
    modes = rng.integers(0, 2, size=args.n_train)
    init_a = rng.uniform(42.0, 60.0, size=args.n_train)

    for i in range(args.n_train):
        if i % args.num_workers != args.worker:
            continue
        out_p = os.path.join(args.data_dir, f"train_L16_{i:03d}.npz")
        if os.path.exists(out_p):
            continue
        mst_p = os.path.join(tmp_dir, f"tr_{i}.mst")
        nc, _ = write_a5b5_mst(mst_p, L=16.0, rho=3.0, seed=1000 + i)
        warm = [(25.0, 1500)] if modes[i] == 0 else [(float(init_a[i]), 7000)]
        phi, sb, bs = run_trajectory(mst_p, nc, 16.0, 16, 8, K16, warm, [(float(alphas[i]), 20000)])
        np.savez_compressed(out_p, phi=phi, s_bond=sb, b_stretch=bs, alpha=np.float32(alphas[i]), L=np.float32(16.0))
        os.remove(mst_p)

    # Multi-stage test sets (L=16 & zero-shot L=24 with 41,470 beads)
    tests_16 = [
        ("P1_QuenchMelt",     [(25.0, 1500)], [(52.0, 10000), (26.0, 10000)]),
        ("P2_AnnealQuench",   [(25.0, 1500)], [(38.0, 10000), (54.0, 10000)]),
        ("P3_3StageCycle",    [(25.0, 1500)], [(56.0, 7000), (31.0, 5000), (48.0, 8000)]),
        ("P4_ExtremeLong45k", [(25.0, 1500)], [(45.0, 45000)]),
    ]
    for tid, (pname, wst, rst) in enumerate([(p, w, r) for p, w, r in tests_16 for _ in range(6)]):
        if tid % args.num_workers != args.worker:
            continue
        s = tid % 6
        out_p = os.path.join(args.data_dir, f"test_L16_{pname}_s{s}.npz")
        if os.path.exists(out_p):
            continue
        mst_p = os.path.join(tmp_dir, f"te16_{tid}.mst")
        nc, _ = write_a5b5_mst(mst_p, L=16.0, rho=3.0, seed=5000 + tid)
        phi, sb, bs = run_trajectory(mst_p, nc, 16.0, 16, 8, K16, wst, rst)
        np.savez_compressed(out_p, phi=phi, s_bond=sb, b_stretch=bs, protocol=pname, L=np.float32(16.0), stages=np.array(rst, np.float32))
        os.remove(mst_p)

    K24 = build_gaussian_kernel_3d(24, 24.0, sigma=0.85)
    tests_24 = [
        ("P2_AnnealQuench", [(25.0, 1500)], [(38.0, 10000), (54.0, 10000)]),
        ("P3_3StageCycle",  [(25.0, 1500)], [(56.0, 7000), (31.0, 5000), (48.0, 8000)]),
    ]
    for tid, (pname, wst, rst) in enumerate([(p, w, r) for p, w, r in tests_24 for _ in range(4)]):
        if tid % args.num_workers != args.worker:
            continue
        s = tid % 4
        out_p = os.path.join(args.data_dir, f"test_L24_{pname}_s{s}.npz")
        if os.path.exists(out_p):
            continue
        mst_p = os.path.join(tmp_dir, f"te24_{tid}.mst")
        nc, _ = write_a5b5_mst(mst_p, L=24.0, rho=3.0, seed=9000 + tid)
        phi, sb, bs = run_trajectory(mst_p, nc, 24.0, 24, 12, K24, wst, rst)
        np.savez_compressed(out_p, phi=phi, s_bond=sb, b_stretch=bs, protocol=pname, L=np.float32(24.0), stages=np.array(rst, np.float32))
        os.remove(mst_p)


if __name__ == "__main__":
    main()
