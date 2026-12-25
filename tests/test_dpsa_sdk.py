"""Unit & integration test suite for the DPSA v0.7.0 CPU SDK, Batch CSV Screener, Spec Report & Workbench Server."""

import json
import threading
import urllib.request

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
        assert h["status"] == "ok" and h["m"] == 64 and h["sdk_version"] == "0.7.0"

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
