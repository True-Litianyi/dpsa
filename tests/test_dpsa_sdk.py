"""Unit & integration test suite for the DPSA v4.1.0 SDK, CLI, Physics Invariants, Benchmarks, Spec Report & Workbench Server."""

import json
import os
import subprocess
import sys
import threading
import urllib.request

from dpsa.cli import main as cli_main
from dpsa.report_gen import generate_formulation_report
from dpsa.sdk import PolymerTopology, PolymerWorldModel, analyze_graph_rpa
from dpsa.server import create_server


def test_graph_rpa_exact_analytical_theorems():
    """Verify Proposition 2 (Colored-Laplacian Graph-RPA) exact parameter-free topological scaling."""
    lin = analyze_graph_rpa(PolymerTopology.linear(6, 6))
    tri = analyze_graph_rpa(PolymerTopology.triblock_aba(3, 6))
    ring = analyze_graph_rpa(PolymerTopology.ring(6, 6))
    penta = analyze_graph_rpa(PolymerTopology.pentablock(3, 3))
    dend = analyze_graph_rpa(PolymerTopology.dendrimer())

    assert abs(lin["N_RPA_AB"] - 12.083) < 0.05
    assert abs(tri["N_RPA_AB"] - ring["N_RPA_AB"]) < 0.01
    assert abs(ring["N_RPA_AB"] - 6.164) < 0.05
    assert abs(ring["g_topo"] - 0.504) < 0.01
    assert penta["N_RPA_AB"] < ring["N_RPA_AB"]
    assert dend["N_RPA_AB"] < penta["N_RPA_AB"]


def test_forward_simulation_conservation_and_speed():
    """Verify exact mass conservation, physical segregation bounds, and millisecond CPU inference."""
    model = PolymerWorldModel()
    res = model.simulate_3stage(PolymerTopology.ring(6, 6), alphas_ab=[64.0, 30.0, 52.0])
    assert len(res["segregation"]) == 41
    assert len(res["bond_stretch"]) == 41
    assert abs(res["mass_sum"] - 1.0) < 1e-4
    assert 0.0 < res["final_seg"] < 0.5
    assert 0.75 < res["final_bond_stretch"] < 1.25
    assert res["latency_ms"] < 250.0


def test_inverse_design_3stage_convergence():
    """Verify 3-stage inverse thermal annealing converges below 0.015 MAE on unseen Ring topology."""
    model = PolymerWorldModel()
    inv = model.inverse_design_3stage(PolymerTopology.ring(6, 6), target_seg=(0.22, 0.08, 0.18))
    assert inv["target_mae"] < 0.015
    assert len(inv["discovered_alphas"]) == 3
    assert len(inv["segregation_curve"]) == 41
    assert inv["discovered_alphas"][0] > inv["discovered_alphas"][1]


def test_inverse_design_stress_tradeoff():
    """Verify multi-objective stress penalty parameter works cleanly."""
    model = PolymerWorldModel()
    inv0 = model.inverse_design_3stage(PolymerTopology.star(4, 4, 4), target_seg=(0.24, 0.09, 0.22), stress_weight=0.0)
    inv_sw = model.inverse_design_3stage(PolymerTopology.star(4, 4, 4), target_seg=(0.24, 0.09, 0.22), stress_weight=0.5)
    assert inv_sw["stress_weight"] == 0.5
    assert inv_sw["final_bond_stretch"] <= inv0["final_bond_stretch"] + 0.02


def test_codesign_library_ranking():
    """Verify multi-objective co-design ranks feasible architectures by lowest internal chain stress."""
    model = PolymerWorldModel()
    co = model.codesign_library(target_seg=(0.26, 0.09, 0.26))
    assert len(co["all_candidates"]) == 10
    assert len(co["pareto_ranking"]) >= 5
    stresses = [r["final_bond_stretch"] for r in co["pareto_ranking"]]
    assert stresses == sorted(stresses)


def test_batch_csv_screening(tmp_path):
    """Verify batch CSV screening supports both inverse and forward modes and writes output CSV."""
    model = PolymerWorldModel()
    csv_in = (
        "name,topology,n_a,n_b,target_s1,target_s2,target_s3,alpha1,alpha2,alpha3\n"
        "RingInv,ring,6,6,0.22,0.08,0.18,,,\n"
        "StarFwd,star4,4,4,,,,62,32,54\n"
    )
    out_csv = tmp_path / "scored.csv"
    res = model.batch_screen_csv(csv_in, out_csv_path=str(out_csv))
    assert len(res) == 2
    assert res[0]["mode"] == "inverse" and res[0]["target_mae"] < 0.015
    assert res[1]["mode"] == "forward" and 0.75 < res[1]["final_bond_stretch"] < 1.25
    assert out_csv.exists() and "RingInv" in out_csv.read_text(encoding="utf-8")


def test_html_spec_report_generation():
    """Verify self-contained printable HTML/SVG engineering spec report renders all charts & metrics."""
    model = PolymerWorldModel()
    html = generate_formulation_report(model, PolymerTopology.ring(6, 6), target_seg=(0.22, 0.08, 0.18), include_codesign=True)
    assert "<!DOCTYPE html>" in html
    assert "<svg" in html
    assert "Ring_A6B6" in html
    assert "10-Architecture Multi-Objective Co-Design" in html


def test_rest_api_and_workbench_roundtrip():
    """Verify zero-dependency Workbench UI & REST server endpoints respond cleanly over HTTP."""
    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            page = r.read().decode("utf-8")
        assert "DPSA Polymer Formulation Workbench" in page

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            h = json.loads(r.read().decode("utf-8"))
        assert h["status"] == "ok" and h["m"] == 64 and h["sdk_version"] == "5.0.0"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/batch",
            data=json.dumps({"csv": "name,topology,n_a,n_b,target_s1,target_s2,target_s3\nR1,ring,6,6,0.22,0.08,0.18\n"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            bat = json.loads(r.read().decode("utf-8"))
        assert bat["rows_screened"] == 1 and bat["results"][0]["target_mae"] < 0.015

        req_rep = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/report",
            data=json.dumps({"topology": "ring", "target_seg": [0.22, 0.08, 0.18], "include_codesign": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_rep) as r:
            rep = r.read().decode("utf-8")
        assert "<svg" in rep and "Ring_A6B6" in rep
    finally:
        srv.shutdown()
        srv.server_close()


def test_v10_torch_physics_invariants():
    """Verify v1.0.0 exact Detailed Balance (~1e-16), ETD-1 conservation at large dt, and exact SE(3) equivariance."""
    try:
        import numpy as np
        import torch
    except ImportError:
        import pytest
        pytest.skip("torch not installed")
    from dpsa.bio import DPSAThermoDBModel, GraphDPSAv3Residue, SE3CrossProtFrameFlow, rodrigues_exp
    from dpsa.polymer_v3 import DPSAPolymerV3

    torch.manual_seed(0)
    # 1. Exact Detailed Balance + Zero Equilibrium Entropy Production + 100% Real Spectrum
    tdb = DPSAThermoDBModel(struct_dim=16, m=32, n_basis=4, rank=4, hidden=32).eval()
    inv = tdb.verify_detailed_balance(torch.randn(2, 16), torch.tensor([0.0, -0.15]))
    assert inv["db_residual"] < 1e-13
    assert inv["eq_entropy_prod"] < 1e-24
    assert inv["max_imag_eig"] < 1e-12
    assert inv["stationarity_err"] < 1e-13

    # 2. Exact ETD-1 Polymer Mass Conservation even at huge dt = 5.0
    poly = DPSAPolymerV3(m=16, rank=4, hidden=32, integrator="etd1").eval()
    p0 = torch.softmax(torch.randn(1, 4, 4, 4, 16), dim=-1)
    u = torch.randn(1, 48)
    p1 = poly.coupled_substep(p0, u, torch.tensor([[5.0]]))
    assert float((p1.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
    assert float(p1.min().item()) > 0.0

    # 3. Exact Graph-DPSA-v3 Per-Residue ETD-1 Conservation
    gd = GraphDPSAv3Residue(rf_dim=30, glob_dim=16, m_loc=16, hidden=32).eval()
    p_r = torch.softmax(torch.randn(1, 12, 16), dim=-1)
    h_r = torch.randn(1, 12, 32)
    adj = torch.eye(12).unsqueeze(0)
    p_r1 = gd.etd1_substep(p_r, h_r, adj, adj, torch.tensor([0.0]), dt_val=2.5)
    assert float((p_r1.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5

    # 4. Exact SE(3) Equivariance of SE3CrossProtFrameFlow in float64 (< 1e-12!)
    se3 = SE3CrossProtFrameFlow(cond_dim=16, dim=32, depth=2, n_heads=2).double().eval()
    B, L = 1, 10
    R0 = rodrigues_exp(torch.randn(B, L, 3, dtype=torch.float64) * 0.4)
    t0 = torch.randn(B, L, 3, dtype=torch.float64) * 5.0
    Rs = rodrigues_exp(torch.randn(B, L, 3, dtype=torch.float64) * 0.4)
    ts = t0 + torch.randn(B, L, 3, dtype=torch.float64) * 2.0
    cond = torch.randn(B, L, 16, dtype=torch.float64)
    nat = torch.zeros(B, L, L, dtype=torch.float64)
    msk = torch.ones(B, L, dtype=torch.float64)
    s_t = torch.tensor([0.5], dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    shift = torch.randn(1, 1, 3, dtype=torch.float64) * 17.0
    with torch.no_grad():
        vt1, vw1 = se3(Rs, ts, R0, t0, cond, nat, msk, s_t)
        vt2, vw2 = se3(
            torch.einsum("ij,bljk->blik", Q, Rs),
            torch.einsum("ij,blj->bli", Q, ts) + shift,
            torch.einsum("ij,bljk->blik", Q, R0),
            torch.einsum("ij,blj->bli", Q, t0) + shift,
            cond, nat, msk, s_t,
        )
        vt1_rot = torch.einsum("ij,blj->bli", Q, vt1)
        assert float((vt2 - vt1_rot).abs().max().item()) < 1e-12
        assert float((vw2 - vw1).abs().max().item()) < 1e-12


def test_v20_torch_physics_invariants():
    """Verify v2.0 Hellinger SqrtSimplexFlow2D, fp64 All-Atom SE(3)xT^4 equivariance, and SeqGraphDPSAv4 invariants."""
    try:
        import numpy as np
        import torch
    except ImportError:
        import pytest
        pytest.skip("torch not installed")
    from dpsa.bio import (
        AllAtomKinematics,
        SE3AllAtomCrossProtFlow,
        SeqGraphDPSAv4,
        SqrtSimplexFlow2D,
        rodrigues_exp,
    )

    torch.manual_seed(0)
    # 1. Strictly Markovian Hellinger-Spherical SqrtSimplexFlow2D(p_only)
    sf = SqrtSimplexFlow2D(m=32, hidden=32, depth=2).eval()
    p_sim = torch.softmax(torch.randn(4, 32), dim=-1)
    proto_u = torch.rand(32, 2) * 0.6 + 0.5
    loss_v = sf.loss(p_sim, proto_u, torch.rand(4) * 1.2, torch.rand(4) * 0.4 + 0.9)
    assert torch.isfinite(loss_v)
    ys = sf.sample_mc(p_sim, proto_u, mc=8, n_steps=4)
    assert ys.shape == (4, 8, 2)
    assert float(ys[..., 0].min().item()) >= -1e-6
    assert float(ys[..., 1].min().item()) >= 0.4499

    # 2. Exact float64 All-Atom SE(3) x T^4 Equivariance & Kinematics (< 1e-12!)
    kin = AllAtomKinematics().double().eval()
    aa_flow = SE3AllAtomCrossProtFlow(cond_dim=16, dim=36, depth=2, n_heads=3).double().eval()
    B, L = 1, 8
    R0 = rodrigues_exp(torch.randn(B, L, 3, dtype=torch.float64) * 0.4)
    t0 = torch.randn(B, L, 3, dtype=torch.float64) * 5.0
    chi0 = (torch.rand(B, L, 4, dtype=torch.float64) * 2.0 - 1.0) * 3.14
    Rs = rodrigues_exp(torch.randn(B, L, 3, dtype=torch.float64) * 0.4)
    ts = t0 + torch.randn(B, L, 3, dtype=torch.float64) * 1.5
    chis = (torch.rand(B, L, 4, dtype=torch.float64) * 2.0 - 1.0) * 3.14
    aa_idx = torch.randint(0, 20, (B, L))
    cond = torch.randn(B, L, 16, dtype=torch.float64)
    nat = torch.zeros(B, L, L, dtype=torch.float64)
    msk = torch.ones(B, L, dtype=torch.float64)
    s_t = torch.tensor([0.45], dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    shift = torch.randn(1, 1, 3, dtype=torch.float64) * 19.0
    with torch.no_grad():
        vt1, vw1, vc1 = aa_flow(Rs, ts, chis, R0, t0, chi0, cond, nat, msk, s_t)
        Rs_rot = torch.einsum("ij,bljk->blik", Q, Rs)
        ts_rot = torch.einsum("ij,blj->bli", Q, ts) + shift
        vt2, vw2, vc2 = aa_flow(
            Rs_rot, ts_rot, chis,
            torch.einsum("ij,bljk->blik", Q, R0),
            torch.einsum("ij,blj->bli", Q, t0) + shift,
            chi0, cond, nat, msk, s_t,
        )
        assert float((vt2 - torch.einsum("ij,blj->bli", Q, vt1)).abs().max().item()) < 1e-12
        assert float((vw2 - vw1).abs().max().item()) < 1e-12
        assert float((vc2 - vc1).abs().max().item()) < 1e-12
        # All-Atom Forward Kinematics SE(3) equivariance
        a1 = kin(Rs, ts, chis, aa_idx)
        a2 = kin(Rs_rot, ts_rot, chis, aa_idx)
        am = kin.atom_mask[aa_idx].double().unsqueeze(-1)
        a1_rot = (torch.einsum("ij,blaj->blai", Q, a1) + shift.unsqueeze(2)) * am
        assert float((a2 - a1_rot).abs().max().item()) < 1e-12

    # 3. Sequence-Only Per-Residue Detailed-Balance SeqGraphDPSAv4 Conservation & DB
    sg = SeqGraphDPSAv4(esm_dim=32, hidden=32, m_loc=8, n_heads=2).eval()
    esm_tok = torch.randn(2, 10, 32)
    mask = torch.ones(2, 10)
    mask[1, 7:] = 0.0
    inv_t = torch.tensor([0.0, -0.15])
    with torch.no_grad():
        h_r, _ = sg.encode_seq_graph(esm_tok, mask)
        Q_res, pi_eq = sg.get_res_Q(h_r, inv_t)
        J = pi_eq.unsqueeze(-1) * Q_res
        db_err = float((J - J.transpose(-1, -2)).abs().max().item())
        assert db_err < 1e-5
        traj, _, _ = sg.rollout_trajectory(esm_tok, mask, inv_t, [0, 100, 200, 300], n_sub_per_hop=1)
        assert traj.shape == (2, 4, 10, 8)
        assert float((traj.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
        assert float(traj.min().item()) >= 0.0
        phys, _ = sg.extract_site_physics(esm_tok, mask)
        assert phys.shape == (2, 10, 12) and torch.isfinite(phys).all()


def test_v30_torch_physics_invariants():
    """Verify v3.0 CholeskyHellingerFlow2D (Sobol-QMC), sp2 psi-O AllAtomKinematics, and sparse ATLAS SE(3) invariants."""
    try:
        import numpy as np
        import torch
    except ImportError:
        import pytest
        pytest.skip("torch not installed")
    from dpsa.bio import (
        AllAtomKinematics,
        CholeskyHellingerFlow2D,
        DPSAAtlasSE3AllAtomFlow,
        GraphDPSAAtlasSemigroup,
        backbone_torsions_sc,
        rodrigues_exp,
    )

    torch.manual_seed(0)
    # 1. Strictly Markovian CholeskyHellingerFlow2D + Randomized 2D Sobol-QMC
    cf = CholeskyHellingerFlow2D(m=32, hidden=48, depth=2).eval()
    p_sim = torch.softmax(torch.randn(4, 32), dim=-1)
    proto_u = torch.rand(32, 2) * 0.6 + 0.5
    loss_v = cf.loss(p_sim, proto_u, torch.rand(4) * 1.2, torch.rand(4) * 0.4 + 0.9)
    assert torch.isfinite(loss_v)
    ys_qmc = cf.sample_mc(p_sim, proto_u, mc=16, n_steps=4, qmc=True)
    assert ys_qmc.shape == (4, 16, 2)
    assert float(ys_qmc[..., 0].min().item()) >= -1e-6
    assert float(ys_qmc[..., 1].min().item()) >= 0.4499

    # 2. Exact sp2 trans-peptide carbonyl oxygen O(i) bond length (1.231 A) + fp64 SE(3) equivariance + torsion invariance
    kin = AllAtomKinematics().double().eval()
    B, L = 1, 10
    R = rodrigues_exp(torch.randn(B, L, 3, dtype=torch.float64) * 0.35)
    t = torch.cumsum(torch.tensor([[[3.8, 0.2, 0.1]]], dtype=torch.float64).expand(B, L, 3), dim=1) + torch.randn(B, L, 3, dtype=torch.float64) * 0.4
    chi = (torch.rand(B, L, 4, dtype=torch.float64) * 2.0 - 1.0) * 3.14
    aa_idx = torch.randint(0, 20, (B, L))
    Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    shift = torch.randn(1, 1, 3, dtype=torch.float64) * 17.0
    with torch.no_grad():
        a1 = kin(R, t, chi, aa_idx, use_peptide_oxygen=True)
        d_co = torch.linalg.norm(a1[:, :-1, 3] - a1[:, :-1, 2], dim=-1)
        assert float((d_co - 1.231).abs().max().item()) < 1e-6
        R_rot = torch.einsum("ij,bljk->blik", Q, R)
        t_rot = torch.einsum("ij,blj->bli", Q, t) + shift
        a2 = kin(R_rot, t_rot, chi, aa_idx, use_peptide_oxygen=True)
        am = kin.atom_mask[aa_idx].double().unsqueeze(-1)
        a1_rot = (torch.einsum("ij,blaj->blai", Q, a1) + shift.unsqueeze(2)) * am
        assert float((a2 - a1_rot).abs().max().item()) < 1e-12
        (sp1, cp1), (sq1, cq1), (so1, co1) = backbone_torsions_sc(a1[:, :, :4])
        (sp2, cp2), (sq2, cq2), (so2, co2) = backbone_torsions_sc(a2[:, :, :4])
        assert float((sp1 - sp2).abs().max().item()) < 1e-12
        assert float((sq1 - sq2).abs().max().item()) < 1e-12
        assert float((co1 - co2).abs().max().item()) < 1e-12

    # 3. Variable-length Sparse k-NN GraphDPSAAtlasSemigroup conservation & DPSAAtlasSE3AllAtomFlow fp64 equivariance
    L_sp, k_nb = 12, 6
    nbr = torch.randint(0, L_sp, (L_sp, k_nb))
    s1 = GraphDPSAAtlasSemigroup(phys_dim=16, esm_dim=24, dim=36, depth=2, m_loc=8, k_anm=6, k_gnn_modes=4).eval()
    with torch.no_grad():
        R0_s = rodrigues_exp(torch.randn(L_sp, 3) * 0.3)
        t0_s = torch.randn(L_sp, 3) * 6.0
        h_s = s1.encode_graph(torch.randn(L_sp, 16), torch.randn(L_sp, 24), R0_s, t0_s, nbr)
        p0_s = s1.encode_disp(torch.zeros(L_sp))
        p1_s = s1.etd1_substep(p0_s, h_s, nbr, dt_val=0.5)
        assert float((p1_s.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
        assert float(p1_s.min().item()) >= 0.0

    s2 = DPSAAtlasSE3AllAtomFlow(cond_dim=16, dim=32, depth=2, n_heads=4).double().eval()
    R0_d = rodrigues_exp(torch.randn(L_sp, 3, dtype=torch.float64) * 0.3)
    t0_d = torch.randn(L_sp, 3, dtype=torch.float64) * 6.0
    mu_d = t0_d + torch.randn(L_sp, 3, dtype=torch.float64) * 0.5
    c0_d = (torch.rand(L_sp, 4, dtype=torch.float64) * 2.0 - 1.0) * 3.14
    Rs_d = rodrigues_exp(torch.randn(2, L_sp, 3, dtype=torch.float64) * 0.3)
    ts_d = mu_d.unsqueeze(0) + torch.randn(2, L_sp, 3, dtype=torch.float64) * 1.2
    cs_d = (torch.rand(2, L_sp, 4, dtype=torch.float64) * 2.0 - 1.0) * 3.14
    cond_d = torch.randn(L_sp, 16, dtype=torch.float64)
    sv_d = torch.tensor([0.3, 0.7], dtype=torch.float64)
    with torch.no_grad():
        vt1, vw1, vc1 = s2(Rs_d, ts_d, cs_d, R0_d, t0_d, c0_d, mu_d, cond_d, nbr, sv_d)
        vt2, vw2, vc2 = s2(
            torch.einsum("ij,bljk->blik", Q, Rs_d),
            torch.einsum("ij,blj->bli", Q, ts_d) + shift,
            cs_d,
            torch.einsum("ij,ljk->lik", Q, R0_d),
            torch.einsum("ij,lj->li", Q, t0_d) + shift.squeeze(0),
            c0_d,
            torch.einsum("ij,lj->li", Q, mu_d) + shift.squeeze(0),
            cond_d, nbr, sv_d,
        )
        assert float((vt2 - torch.einsum("ij,blj->bli", Q, vt1)).abs().max().item()) < 1e-12
        assert float((vw2 - vw1).abs().max().item()) < 1e-12
        assert float((vc2 - vc1).abs().max().item()) < 1e-12


def test_v40_scaling_se3_invariants():
    """Verify v4.0 Scaling (49.22M arch) multi-scale k=32 graph, ETD-1 probability conservation, and strict fp64 SE(3)-IPA equivariance."""
    try:
        import numpy as np
        import torch
    except ImportError:
        import pytest
        pytest.skip("torch not installed")
    from dpsa.bio import (
        DPSAAtlasSE3AllAtomFlowLarge,
        GraphDPSAAtlasSemigroupLarge,
        build_multiscale_graph_v40,
        rodrigues_exp,
    )

    torch.manual_seed(7)
    L_sp = 36
    ca_np = np.cumsum(np.random.randn(L_sp, 3).astype(np.float32) * 1.5, axis=0)
    gnm_np = np.abs(np.random.randn(L_sp).astype(np.float32)) + 0.1
    nbr_np = build_multiscale_graph_v40(ca_np, gnm_np)
    assert nbr_np.shape == (L_sp, 32)
    nbr = torch.from_numpy(nbr_np)

    centers = torch.linspace(0.1, 2.5, 8)
    s1 = GraphDPSAAtlasSemigroupLarge(
        centers_1d=centers, sigma_1d=0.25,
        phys_dim=16, esm_dim=24, dim=32, edge_dim=16, depth=2, n_heads=4, m_loc=8, k_anm=6, k_gnn_modes=4, bridge_dim=16,
    ).double().eval()
    s2 = DPSAAtlasSE3AllAtomFlowLarge(cond_dim=20, dim=32, depth=2, n_heads=4, n_pts=2).double().eval()

    Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    shift = torch.randn(1, 3, dtype=torch.float64) * 13.0

    R0 = rodrigues_exp(torch.randn(L_sp, 3, dtype=torch.float64) * 0.3)
    t0 = torch.randn(L_sp, 3, dtype=torch.float64) * 6.0
    mu = t0 + torch.randn(L_sp, 3, dtype=torch.float64) * 0.5
    c_env = torch.tensor([0.267, 0.071, 1.0], dtype=torch.float64)
    np_f = torch.randn(L_sp, 16, dtype=torch.float64)
    esm_f = torch.randn(L_sp, 24, dtype=torch.float64)

    with torch.no_grad():
        h1 = s1.encode_graph(np_f, esm_f, R0, t0, nbr, c_env)
        h2 = s1.encode_graph(np_f, esm_f, torch.einsum("ij,ljk->lik", Q, R0), torch.einsum("ij,lj->li", Q, t0) + shift, nbr, c_env)
        assert float((h1 - h2).abs().max().item()) < 1e-10
        p0 = s1.encode_disp(torch.zeros(L_sp, dtype=torch.float64))
        p1 = s1.etd1_substep(p0, h1, nbr, c_env, dt_val=0.5)
        assert float((p1.sum(dim=-1) - 1.0).abs().max().item()) < 1e-12
        assert float(p1.min().item()) >= 0.0

        c0 = (torch.rand(L_sp, 4, dtype=torch.float64) * 2.0 - 1.0) * 3.14
        Rs = rodrigues_exp(torch.randn(2, L_sp, 3, dtype=torch.float64) * 0.3)
        ts = mu.unsqueeze(0) + torch.randn(2, L_sp, 3, dtype=torch.float64) * 1.2
        cs = (torch.rand(2, L_sp, 4, dtype=torch.float64) * 2.0 - 1.0) * 3.14
        cond = torch.randn(L_sp, 20, dtype=torch.float64)
        sv = torch.tensor([0.25, 0.75], dtype=torch.float64)
        vt1, vw1, vc1 = s2(Rs, ts, cs, R0, t0, c0, mu, cond, c_env, nbr, sv)
        vt2, vw2, vc2 = s2(
            torch.einsum("ij,bljk->blik", Q, Rs),
            torch.einsum("ij,blj->bli", Q, ts) + shift.unsqueeze(0),
            cs,
            torch.einsum("ij,ljk->lik", Q, R0),
            torch.einsum("ij,lj->li", Q, t0) + shift,
            c0,
            torch.einsum("ij,lj->li", Q, mu) + shift,
            cond, c_env, nbr, sv,
        )
        assert float((vt2 - torch.einsum("ij,blj->bli", Q, vt1)).abs().max().item()) < 1e-10
        assert float((vw2 - vw1).abs().max().item()) < 1e-10
        assert float((vc2 - vc1).abs().max().item()) < 1e-10


def test_v50_omniprot_se3_invariants():
    """Verify v5.0 pure-physics (0 frozen ESM-2) multi-scale semigroup + SE(3)-IPA flow invariants in fp64."""
    try:
        import numpy as np
        import torch
    except ImportError:
        import pytest
        pytest.skip("torch not installed")
    from dpsa.bio import (
        DPSAOmniprotSE3AllAtomFlowV5,
        GraphDPSAOmniprotSemigroupV5,
        build_multiscale_graph_v50,
        build_node_physics_v50,
        rodrigues_exp,
    )

    torch.manual_seed(0)
    L_sp = 28
    centers = torch.linspace(0.0, 3.1, 24, dtype=torch.float64)
    s1 = GraphDPSAOmniprotSemigroupV5(
        centers_1d=centers, sigma_1d=0.14, phys_dim=64, env_dim=4,
        dim=64, edge_dim=24, depth=2, n_heads=4, m_loc=24, k_anm=8, k_gnn_modes=8, bridge_dim=32,
    ).double().eval()
    s2 = DPSAOmniprotSE3AllAtomFlowV5(
        cond_dim=48, env_dim=4, dim=64, depth=2, n_heads=4, n_pts=4,
    ).double().eval()

    Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    shift = torch.randn(1, 3, dtype=torch.float64) * 17.0

    R0 = rodrigues_exp(torch.randn(L_sp, 3, dtype=torch.float64) * 0.3)
    t0 = torch.randn(L_sp, 3, dtype=torch.float64) * 6.0
    bb = t0.unsqueeze(1) + torch.randn(L_sp, 4, 3, dtype=torch.float64) * 0.6
    aa_idx = np.random.default_rng(0).integers(0, 20, size=L_sp)
    sasa = np.ones(L_sp, dtype=np.float32)
    gnm = np.ones(L_sp, dtype=np.float32)
    anm_v = np.zeros((L_sp, 3, 24), dtype=np.float32)
    anm_l = np.ones(24, dtype=np.float32)

    nbr_np = build_multiscale_graph_v50(t0.numpy(), gnm, anm_v, anm_l)
    assert nbr_np.shape == (L_sp, 40)
    phys_np = build_node_physics_v50(aa_idx, bb.numpy().astype(np.float32), sasa, gnm, anm_v, anm_l)
    assert phys_np.shape == (L_sp, 64) and np.isfinite(phys_np).all()

    nbr = torch.from_numpy(nbr_np)
    np_f = torch.from_numpy(phys_np).double()
    mu = t0 + torch.randn(L_sp, 3, dtype=torch.float64) * 0.5
    c_env = torch.tensor([0.266, 0.071, -0.211, 1.0], dtype=torch.float64)

    with torch.no_grad():
        h1 = s1.encode_graph(np_f, R0, t0, nbr, c_env)
        h2 = s1.encode_graph(np_f, torch.einsum("ij,ljk->lik", Q, R0), torch.einsum("ij,lj->li", Q, t0) + shift, nbr, c_env)
        assert float((h1 - h2).abs().max().item()) < 1e-10
        p0 = s1.encode_disp(torch.zeros(L_sp, dtype=torch.float64))
        p1 = s1.etd1_substep(p0, h1, nbr, c_env, dt_val=0.5)
        assert float((p1.sum(dim=-1) - 1.0).abs().max().item()) < 1e-12
        assert float(p1.min().item()) >= 0.0

        c0 = (torch.rand(L_sp, 4, dtype=torch.float64) * 2.0 - 1.0) * 3.14
        Rs = rodrigues_exp(torch.randn(2, L_sp, 3, dtype=torch.float64) * 0.3)
        ts = mu.unsqueeze(0) + torch.randn(2, L_sp, 3, dtype=torch.float64) * 1.2
        cs = (torch.rand(2, L_sp, 4, dtype=torch.float64) * 2.0 - 1.0) * 3.14
        cond = torch.randn(L_sp, 48, dtype=torch.float64)
        sv = torch.tensor([0.25, 0.75], dtype=torch.float64)
        vt1, vw1, vc1 = s2(Rs, ts, cs, R0, t0, c0, mu, cond, c_env, nbr, sv)
        vt2, vw2, vc2 = s2(
            torch.einsum("ij,bljk->blik", Q, Rs),
            torch.einsum("ij,blj->bli", Q, ts) + shift.unsqueeze(0),
            cs,
            torch.einsum("ij,ljk->lik", Q, R0),
            torch.einsum("ij,lj->li", Q, t0) + shift,
            c0,
            torch.einsum("ij,lj->li", Q, mu) + shift,
            cond, c_env, nbr, sv,
        )
        assert float((vt2 - torch.einsum("ij,blj->bli", Q, vt1)).abs().max().item()) < 1e-10
        assert float((vw2 - vw1).abs().max().item()) < 1e-10
        assert float((vc2 - vc1).abs().max().item()) < 1e-10


def test_cli_readme_commands_and_flags(tmp_path, capsys):
    """Automated doc-tests verifying every CLI command and flag documented in README.md executes cleanly."""
    # Exact README command including --n-a / --n-b flags
    rc = cli_main(["analyze", "--topology", "ring", "--n-a", "6", "--n-b", "6"])
    assert rc in (None, 0)
    out = capsys.readouterr().out
    assert "N_RPA" in out or "6.16" in out

    # Forward simulation with explicit block lengths
    rc = cli_main(["simulate", "--topology", "linear", "--n-a", "8", "--n-b", "8", "--alphas", "64,30,52"])
    assert rc in (None, 0)
    out = capsys.readouterr().out
    assert "final" in out.lower() or "seg" in out.lower()

    # 3-stage inverse design
    rc = cli_main(["inverse", "--topology", "ring", "--n-a", "6", "--n-b", "6", "--target", "0.22,0.08,0.18"])
    assert rc in (None, 0)
    out = capsys.readouterr().out
    assert "alpha" in out.lower() or "mae" in out.lower()

    # Co-design library ranking
    rc = cli_main(["codesign", "--target", "0.26,0.09,0.26"])
    assert rc in (None, 0)
    out = capsys.readouterr().out
    assert len(out.strip()) > 0

    # HTML spec report output
    rep_path = tmp_path / "ring_spec.html"
    rc = cli_main(["report", "--topology", "ring", "--n-a", "6", "--n-b", "6", "--target", "0.22,0.08,0.18", "--out", str(rep_path)])
    assert rc in (None, 0)
    assert rep_path.exists() and "<svg" in rep_path.read_text(encoding="utf-8")


def test_benchmarks_reproduce_tables_verifier():
    """Verify the zero-GPU benchmark split and table reproduction verifier exits 0."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(repo_root, "benchmarks", "reproduce_tables.py")
    assert os.path.exists(script)
    proc = subprocess.run([sys.executable, script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"reproduce_tables.py failed:\n{proc.stdout}\n{proc.stderr}"
    assert "ALL REPRODUCIBILITY CHECKS AND NUMERIC ASSERTIONS PASSED." in proc.stdout


def test_v41_leakage_and_stats_audits():
    """Verify v4.1 offline split/6-mer data-leakage audit and automated 10/13 win-loss + bootstrap stats audit."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    leak_script = os.path.join(repo_root, "benchmarks", "atlas300k", "verify_v40_leakage.py")
    proc_l = subprocess.run([sys.executable, leak_script], capture_output=True, text=True, check=False)
    assert proc_l.returncode == 0, f"verify_v40_leakage.py failed:\n{proc_l.stdout}\n{proc_l.stderr}"
    assert "PASS: No detected overlap" in proc_l.stdout

    stats_path = os.path.join(repo_root, "benchmarks", "results", "v41_stats_failure_audit.json")
    assert os.path.exists(stats_path)
    with open(stats_path, "r", encoding="utf-8") as f:
        st = json.load(f)
    assert st["atlas_82_official_win_loss"]["ESMFlow_MD_Templates_Distilled"]["n_wins"] == 10
    assert st["atlas_82_official_win_loss"]["ESMFlow_MD_Templates_Distilled"]["n_losses"] == 3
    assert st["atlas_82_official_win_loss"]["DPSA_v30_3.15M"]["n_wins"] == 13


def test_v50_omniprot_leakage_and_stats_audits():
    """Verify v5.0 zero-leakage (969 mdCATH + 1,112 ATLAS) and programmatic 9/13 vs Full ESMFlow & 12/13 vs v4.0."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    leak_script = os.path.join(repo_root, "benchmarks", "atlas300k", "verify_v50_leakage.py")
    proc_l = subprocess.run([sys.executable, leak_script], capture_output=True, text=True, check=False)
    assert proc_l.returncode == 0, f"verify_v50_leakage.py failed:\n{proc_l.stdout}\n{proc_l.stderr}"
    assert "PASS: No detected overlap" in proc_l.stdout

    st_path = os.path.join(repo_root, "benchmarks", "results", "v50_stats_failure_audit.json")
    assert os.path.exists(st_path)
    with open(st_path, "r", encoding="utf-8") as f:
        st = json.load(f)
    wl = st["atlas_82_official_win_loss"]
    assert wl["DPSA_v30_3.15M_ESM2"]["n_wins"] == 13
    assert wl["DPSA_v40_49.2M_ESM2"]["n_wins"] == 12
    assert wl["ESMFlow_MD_Templates_Distilled"]["n_wins"] == 10
    assert wl["ESMFlow_MD_Templates"]["n_wins"] == 9
    assert wl["AlphaFlow_MD_Templates"]["n_wins"] == 4


