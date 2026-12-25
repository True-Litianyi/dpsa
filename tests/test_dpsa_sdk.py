"""Automated Verification Suite for DPSA-v3.1 Industrial SDK, Graph-RPA Invariants, Inverse Design & REST API."""

import json
import threading
import urllib.request

import pytest

from dpsa.sdk import PolymerTopology, PolymerWorldModel, analyze_graph_rpa
from dpsa.server import create_server


def test_graph_rpa_exact_analytical_theorems():
    lin = analyze_graph_rpa(PolymerTopology.linear(6, 6))
    ring = analyze_graph_rpa(PolymerTopology.ring(6, 6))
    aba = analyze_graph_rpa(PolymerTopology.triblock_aba(3, 6))
    penta = analyze_graph_rpa(PolymerTopology.pentablock(3, 3))
    dend = analyze_graph_rpa(PolymerTopology.dendrimer())

    assert abs(lin["N_RPA_AB"] - 12.08) < 0.05
    assert abs(ring["N_RPA_AB"] - 6.16) < 0.05
    # Exact Marko-Witten / Rouse-Kirchhoff equivalence: Ring A6B6 == Triblock A3B6A3!
    assert abs(ring["N_RPA_AB"] - aba["N_RPA_AB"]) < 1e-6
    assert abs(ring["g_topo"] - 0.50) < 0.02
    assert abs(penta["N_RPA_AB"] - 4.47) < 0.05
    assert abs(dend["N_RPA_AB"] - 3.94) < 0.05


def test_forward_simulation_conservation_and_speed():
    model = PolymerWorldModel()
    res = model.simulate_3stage(PolymerTopology.ring(6, 6), alphas_ab=(64.0, 30.0, 52.0))
    assert len(res["segregation"]) == 41
    assert abs(res["mass_sum"] - 1.0) < 1e-5
    assert res["segregation"][14] > res["segregation"][24]  # Stage-2 thermal anneal drops segregation
    assert res["segregation"][40] > res["segregation"][24]  # Stage-3 re-quench restores segregation
    assert res["latency_ms"] < 250.0


def test_inverse_design_3stage_convergence():
    model = PolymerWorldModel()
    inv = model.inverse_design_3stage(PolymerTopology.ring(6, 6), target_seg=(0.22, 0.08, 0.18))
    assert inv["target_mae"] < 0.015
    a1, a2, a3 = inv["discovered_alphas"]
    assert a1 > a2 and a3 > a2  # physically rediscovers quench -> anneal -> re-lock!


def test_codesign_library_ranking():
    model = PolymerWorldModel()
    co = model.codesign_library(target_seg=(0.26, 0.09, 0.26))
    assert len(co["all_candidates"]) == 10
    assert len(co["pareto_ranking"]) >= 5
    # Unseen Star4 should rank among lowest internal stress candidates
    top3 = [r["topology"] for r in co["pareto_ranking"][:3]]
    assert any("Star4" in t for t in top3)


def test_rest_api_roundtrip():
    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            h = json.loads(r.read().decode())
            assert h["status"] == "ok" and h["m"] == 64

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/inverse",
            data=json.dumps({"topology": "ring", "target_seg": [0.22, 0.08, 0.18]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.loads(r.read().decode())
            assert out["target_mae"] < 0.015
    finally:
        srv.shutdown()
        srv.server_close()
