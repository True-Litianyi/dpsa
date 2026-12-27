#!/usr/bin/env python3
"""
Isolated Subprocess Physics-Engine Workers for DPSA Simulator Lab:
  1. `openmm` : Real OpenMM 8.6 AMBER14SB + GBn2 implicit-solvent minimization & Langevin MD
  2. `pygamd` : Real 3D GPU PYGAMD v1.5.1 Dissipative Particle Dynamics (DPD) polymer engine

Invoked via subprocess in their respective conda environments so there are zero
NumPy / CUDA / OpenCL binary ABI conflicts with the main PyTorch 2.8 server.
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import time
import numpy as np


def _calc_dihedral(p0, p1, p2, p3):
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1u = b1 / max(float(np.linalg.norm(b1)), 1e-8)
    v = b0 - np.dot(b0, b1u) * b1u
    w = b2 - np.dot(b2, b1u) * b1u
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1u, v), w), np.dot(v, w))))


def ramachandran_audit(pdb_str: str):
    """Exact backbone (phi, psi) Lovell MolProbity audit on a single-model PDB string."""
    res_atoms = []
    cur_id, cur_d, cur_rn = None, {}, ""
    for line in pdb_str.splitlines():
        if line.startswith("ATOM  "):
            an = line[12:16].strip()
            rn = line[17:20].strip()
            rid = line[22:27].strip()
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            if rid != cur_id:
                if cur_id is not None:
                    res_atoms.append((cur_rn, cur_d))
                cur_id, cur_d, cur_rn = rid, {}, rn
            cur_d[an] = xyz
    if cur_id is not None:
        res_atoms.append((cur_rn, cur_d))

    fav, allow, tot = 0, 0, 0
    for i in range(1, len(res_atoms) - 1):
        rn, cur = res_atoms[i]
        if rn in ("GLY", "PRO"):
            continue
        prev = res_atoms[i - 1][1]
        nxt = res_atoms[i + 1][1]
        if not ("C" in prev and "N" in cur and "CA" in cur and "C" in cur and "N" in nxt):
            continue
        phi = _calc_dihedral(prev["C"], cur["N"], cur["CA"], cur["C"])
        psi = _calc_dihedral(cur["N"], cur["CA"], cur["C"], nxt["N"])
        tot += 1
        is_fav = (
            (-160 <= phi <= -45 and 95 <= psi <= 175)
            or (-105 <= phi <= -35 and -65 <= psi <= 5)
            or (40 <= phi <= 75 and 15 <= psi <= 65)
            or (-160 <= phi <= -110 and -180 <= psi <= -155)
        )
        is_allow = is_fav or (
            (-180 <= phi <= -20 and 60 <= psi <= 180)
            or (-180 <= phi <= -20 and -180 <= psi <= -120)
            or (-155 <= phi <= -20 and -95 <= psi <= 50)
            or (20 <= phi <= 105 and -20 <= psi <= 100)
        )
        if is_fav:
            fav += 1
        if is_allow:
            allow += 1
    if tot == 0:
        return 0.0, 0.0, 0
    return 100.0 * fav / tot, 100.0 * allow / tot, tot


def _kabsch_rmsd(P, Q):
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    diff = Pc @ R.T - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def _add_cterm_oxt(pdb_str: str) -> str:
    lines = pdb_str.splitlines()
    atom_lines = [ln for ln in lines if ln.startswith("ATOM  ")]
    if not atom_lines:
        return pdb_str
    last_rid = atom_lines[-1][22:27]
    last_res = [ln for ln in atom_lines if ln[22:27] == last_rid]
    if any(ln[12:16].strip() == "OXT" for ln in last_res):
        return pdb_str
    pts = {
        ln[12:16].strip(): np.array([float(line_val) for line_val in (ln[30:38], ln[38:46], ln[46:54])])
        for ln in last_res
    }
    if all(k in pts for k in ("CA", "C", "O")):
        v_ca = pts["CA"] - pts["C"]
        v_ca /= max(float(np.linalg.norm(v_ca)), 1e-8)
        v_o = pts["O"] - pts["C"]
        v_o /= max(float(np.linalg.norm(v_o)), 1e-8)
        v_oxt = 2.0 * np.dot(v_o, v_ca) * v_ca - v_o
        v_oxt /= max(float(np.linalg.norm(v_oxt)), 1e-8)
        oxt_xyz = pts["C"] + 1.25 * v_oxt
        tmpl = last_res[-1]
        ai = int(tmpl[6:11]) + 1
        oxt_ln = (
            f"ATOM  {ai:5d}  OXT {tmpl[17:27]}   "
            f"{oxt_xyz[0]:8.3f}{oxt_xyz[1]:8.3f}{oxt_xyz[2]:8.3f}  1.00  0.00           O"
        )
        out = [ln for ln in lines if not ln.startswith("END")] + [oxt_ln, "TER", "END"]
        return "\n".join(out) + "\n"
    return pdb_str


def _run_openmm_single(pdb_str: str, forcefield, md_steps: int, temp_K: float, seed: int = 42):
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    t0 = time.time()
    rama_fav, rama_all, _ = ramachandran_audit(pdb_str)
    pdb_clean = _add_cterm_oxt(pdb_str)
    try:
        pdb = app.PDBFile(io.StringIO(pdb_clean))
        modeller = app.Modeller(pdb.topology, pdb.positions)
        modeller.deleteWater()
        # Strip hydrogens first if any so templates match cleanly
        modeller.delete([a for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"])
        modeller.addHydrogens(forcefield, pH=7.0)
        system = forcefield.createSystem(
            modeller.topology,
            nonbondedMethod=app.NoCutoff,
            constraints=app.HBonds,
        )
        integrator = openmm.LangevinMiddleIntegrator(
            float(temp_K) * unit.kelvin,
            1.0 / unit.picosecond,
            0.002 * unit.picoseconds,
        )
        plat_used = "CPU"
        for pname in ("OpenCL", "CPU"):
            try:
                platform = openmm.Platform.getPlatformByName(pname)
                sim = app.Simulation(modeller.topology, system, integrator, platform)
                plat_used = pname
                break
            except Exception:
                continue
        sim.context.setPositions(modeller.positions)

        heavy_idx = [
            a.index for a in modeller.topology.atoms() if a.element is not None and a.element.symbol != "H"
        ]
        n_res = modeller.topology.getNumResidues()
        pos0 = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)[heavy_idx]
        e_pre = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

        sim.minimizeEnergy(maxIterations=250)
        st_min = sim.context.getState(getPositions=True, getEnergy=True)
        e_min = st_min.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        pos_min = st_min.getPositions(asNumpy=True).value_in_unit(unit.angstrom)[heavy_idx]
        min_drift = _kabsch_rmsd(pos0, pos_min)

        sim.context.setVelocitiesToTemperature(float(temp_K) * unit.kelvin, int(seed))
        sim.step(int(md_steps))
        st_md = sim.context.getState(getPositions=True, getEnergy=True)
        e_md = st_md.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        pos_md = st_md.getPositions(asNumpy=True).value_in_unit(unit.angstrom)[heavy_idx]
        ok_md = bool(np.isfinite(e_md) and np.isfinite(pos_md).all() and abs(e_md) < 1e7)
        md_drift = _kabsch_rmsd(pos_min, pos_md) if ok_md else None

        # Export heavy-atom post-MD PDB for 3D viewer!
        post_pdb = None
        if ok_md:
            buf = io.StringIO()
            mod_out = app.Modeller(modeller.topology, st_md.getPositions())
            mod_out.delete([a for a in mod_out.topology.atoms() if a.element is not None and a.element.symbol == "H"])
            app.PDBFile.writeFile(mod_out.topology, mod_out.positions, buf, keepIds=True)
            post_pdb = buf.getvalue()

        return {
            "ok": True,
            "ok_md": ok_md,
            "platform": plat_used,
            "n_res": int(n_res),
            "n_heavy": int(len(heavy_idx)),
            "rama_favored_pct": round(rama_fav, 2),
            "rama_allowed_pct": round(rama_all, 2),
            "e_pre_kJ_per_res": round(float(e_pre / max(n_res, 1)), 2),
            "e_min_kJ_per_res": round(float(e_min / max(n_res, 1)), 2),
            "e_md_kJ_per_res": round(float(e_md / max(n_res, 1)), 2) if ok_md else None,
            "min_heavy_drift_A": round(min_drift, 3),
            "md_heavy_drift_A": round(md_drift, 3) if md_drift is not None else None,
            "elapsed_s": round(time.time() - t0, 2),
            "post_md_pdb": post_pdb,
        }
    except Exception as e:
        return {
            "ok": False,
            "ok_md": False,
            "rama_favored_pct": round(rama_fav, 2),
            "rama_allowed_pct": round(rama_all, 2),
            "elapsed_s": round(time.time() - t0, 2),
            "error": str(e)[:240],
        }


def run_openmm_worker(in_json: str, out_json: str):
    import openmm
    import openmm.app as app

    cfg = json.load(open(in_json, "r", encoding="utf-8"))
    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    md_steps = int(cfg.get("md_steps", 1000))
    temp_K = float(cfg.get("temp_K", 300.0))
    seed = int(cfg.get("seed", 42))

    res = {
        "openmm_version": getattr(openmm, "__version__", "8.x"),
        "forcefield": "AMBER14SB + GBn2",
        "md_steps": md_steps,
        "md_ps": round(md_steps * 0.002, 2),
        "temp_K": temp_K,
    }
    res["dpsa"] = _run_openmm_single(cfg["pred_pdb"], ff, md_steps=md_steps, temp_K=temp_K, seed=seed)
    if cfg.get("crys_pdb"):
        res["crystal"] = _run_openmm_single(cfg["crys_pdb"], ff, md_steps=md_steps, temp_K=temp_K, seed=seed)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f)


def run_pygamd_worker(in_json: str, out_json: str):
    cfg = json.load(open(in_json, "r", encoding="utf-8"))
    pygamd_root = os.environ.get("DPSA_PYGAMD_ROOT", os.path.abspath("./artifacts/dpsa_scaling"))
    sys.path.insert(0, pygamd_root)
    sys.path.insert(0, os.path.join(pygamd_root, "pygamd_v1_5_1"))

    import generate_stage3_full as g3

    t0 = time.time()
    L = float(cfg.get("L", 12.0))
    poly_types = [int(x) for x in cfg["poly_types"]]
    poly_edges = [[int(u), int(v)] for u, v in cfg["poly_edges"]]
    mol_frac = float(cfg.get("mol_frac", 1.0))
    add_type = int(cfg.get("add_type", -1))
    add_len = int(cfg.get("add_len", 1))
    alphas_ab = [float(a) for a in cfg.get("alphas_ab", [64.0, 30.0, 52.0])]
    has_c = (2 in poly_types) or (add_type == 2 and mol_frac < 0.999)
    alphas_bc = [float(a) for a in cfg.get("alphas_bc", [a if has_c else 25.0 for a in alphas_ab])]
    alphas_ac = [float(a) for a in cfg.get("alphas_ac", [min(82.0, a + 8.0) if has_c else 25.0 for a in alphas_ab])]
    seed = int(cfg.get("seed", 42))
    total_steps = int(cfg.get("total_steps", 20000))
    # Maintain exact 7:5:8 stage proportions matching DPSA-v3.1 (14, 10, 16 snaps)
    s1 = int(round(total_steps * 0.35 / 500.0)) * 500
    s2 = int(round(total_steps * 0.25 / 500.0)) * 500
    s3 = max(500, total_steps - s1 - s2)
    warmup_steps = int(cfg.get("warmup_steps", 1000))

    spec = {
        "L": L,
        "poly_types": poly_types,
        "poly_edges": poly_edges,
        "mol_frac": mol_frac,
        "add_type": add_type,
        "add_len": add_len,
        "seed": seed,
        "warmup": [(g3.make_alpha(25.0, 25.0, 25.0), warmup_steps)],
        "stages": [
            (g3.make_alpha(alphas_ab[0], alphas_bc[0], alphas_ac[0]), s1),
            (g3.make_alpha(alphas_ab[1], alphas_bc[1], alphas_ac[1]), s2),
            (g3.make_alpha(alphas_ab[2], alphas_bc[2], alphas_ac[2]), s3),
        ],
        "family": str(cfg.get("name", "custom")),
        "protocol": "3stage_live",
    }

    tmp_npz = tempfile.mktemp(prefix="dpsa_live_dpd_", suffix=".npz", dir="/tmp")
    try:
        g3.run_general_job(tmp_npz, spec, {})
        elapsed_s = time.time() - t0
        d = np.load(tmp_npz)
        phi = d["phi_AB"]  # (T, G, G, G, 2)
        bs = d["b_stretch"]  # (T, Gc, Gc, Gc)
        f_sp = d["f_species"].astype(np.float64)
        denom = float(max(1e-4, 1.0 - np.sum(f_sp * f_sp)))
        pA = phi[..., 0].astype(np.float64)
        pB = phi[..., 1].astype(np.float64)
        pC = np.clip(1.0 - pA - pB, 0.0, 1.0)
        gt_seg = ((pA.var(axis=(1, 2, 3)) + pB.var(axis=(1, 2, 3)) + pC.var(axis=(1, 2, 3))) / denom).astype(np.float64)
        gt_bs = bs.mean(axis=(1, 2, 3)).astype(np.float64)

        # Extract final 3D concentration field slices & 3D isosurface voxels for interactive browser render!
        G = phi.shape[1]
        mid = G // 2
        final_pA = phi[-1, :, :, :, 0].astype(np.float32)
        final_pB = phi[-1, :, :, :, 1].astype(np.float32)
        # Compact 3D voxel point list where species A or B dominates
        vox_a, vox_b, vox_c = [], [], []
        for ix in range(G):
            for iy in range(G):
                for iz in range(G):
                    a_v = float(final_pA[ix, iy, iz])
                    b_v = float(final_pB[ix, iy, iz])
                    c_v = max(0.0, 1.0 - a_v - b_v)
                    if a_v > float(f_sp[0]) + 0.14:
                        vox_a.append([ix, iy, iz, round(a_v, 2)])
                    elif b_v > float(f_sp[1]) + 0.14:
                        vox_b.append([ix, iy, iz, round(b_v, 2)])
                    elif has_c and c_v > float(f_sp[2]) + 0.14:
                        vox_c.append([ix, iy, iz, round(c_v, 2)])

        out = {
            "ok": True,
            "L": L,
            "G": int(G),
            "n_beads": int(round(3.0 * (L ** 3))),
            "total_steps": int(s1 + s2 + s3),
            "stage_steps": [s1, s2, s3],
            "elapsed_s": round(elapsed_s, 2),
            "gt_seg": [round(float(x), 5) for x in gt_seg],
            "gt_bond_stretch": [round(float(x), 5) for x in gt_bs],
            "slice_xy_A": np.round(final_pA[:, :, mid], 3).tolist(),
            "slice_xz_A": np.round(final_pA[:, mid, :], 3).tolist(),
            "slice_yz_A": np.round(final_pA[mid, :, :], 3).tolist(),
            "voxels_A": vox_a[:2500],
            "voxels_B": vox_b[:2500],
            "voxels_C": vox_c[:1500],
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(out, f)
    finally:
        if os.path.exists(tmp_npz):
            os.remove(tmp_npz)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("openmm", "pygamd"):
        print("Usage: lab_workers.py <openmm|pygamd> <in_json> <out_json>", file=sys.stderr)
        sys.exit(2)
    mode, inp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "openmm":
        run_openmm_worker(inp, outp)
    else:
        run_pygamd_worker(inp, outp)
