"""Command-Line Interface (`dpsa-sim`) for DPSA-v3.1 Polymer World Model, Batch Screening & Report Export."""

import argparse
import json
import sys

from .report_gen import generate_formulation_report
from .sdk import PolymerTopology, PolymerWorldModel, analyze_graph_rpa
from .server import create_server


def _add_topo_args(p):
    p.add_argument("--topology", default="ring", help="linear|ring|triblock_aba|triblock_abc|pentablock|star3|star4|star5|comb|dendrimer|blend")
    p.add_argument("--n-a", type=int, default=None, help="Number of A beads (or arm_a for star)")
    p.add_argument("--n-b", type=int, default=None, help="Number of B beads (or arm_b for star)")
    p.add_argument("--n-c", type=int, default=None, help="Number of C beads (for triblock_abc)")


def _build_topo(args) -> PolymerTopology:
    kw = {}
    if getattr(args, "n_a", None) is not None:
        kw["n_a"] = args.n_a
        kw["arm_a"] = args.n_a
    if getattr(args, "n_b", None) is not None:
        kw["n_b"] = args.n_b
        kw["arm_b"] = args.n_b
    if getattr(args, "n_c", None) is not None:
        kw["n_c"] = args.n_c
    return PolymerTopology.from_preset(args.topology, **kw)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dpsa-sim", description="DPSA Polymer World Model & Inverse Formulation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Compute exact Colored-Laplacian Graph-RPA & Rouse invariants")
    _add_topo_args(p_an)

    p_sim = sub.add_parser("simulate", help="Simulate 20,000-step 3D DPD trajectory in milliseconds")
    _add_topo_args(p_sim)
    p_sim.add_argument("--alphas", default="64,30,52", help="Comma-separated 3-stage alpha_AB values")

    p_odt = sub.add_parser("odt", help="Scan 21-point Order-Disorder Transition phase curve")
    _add_topo_args(p_odt)

    p_inv = sub.add_parser("inverse", help="Solve 3-stage inverse thermal annealing protocol")
    _add_topo_args(p_inv)
    p_inv.add_argument("--target", default="0.22,0.08,0.18", help="Target segregation S1*,S2*,S3* at 7k,12k,20k")
    p_inv.add_argument("--stress-weight", type=float, default=0.0, help="Multi-objective stress penalty weight")

    p_co = sub.add_parser("codesign", help="Screen 10 polymer topologies x 3-stage annealing Pareto frontier")
    p_co.add_argument("--target", default="0.26,0.09,0.26")
    p_co.add_argument("--stress-weight", type=float, default=0.0)

    p_bat = sub.add_parser("batch", help="Batch-screen a CSV formulation table on CPU")
    p_bat.add_argument("input_csv", help="Path to input formulation CSV")
    p_bat.add_argument("--out", default=None, help="Optional output CSV path")

    p_rep = sub.add_parser("report", help="Generate printable HTML/SVG Engineering Process Recipe Report")
    _add_topo_args(p_rep)
    p_rep.add_argument("--target", default="0.22,0.08,0.18")
    p_rep.add_argument("--stress-weight", type=float, default=0.0)
    p_rep.add_argument("--out", default="dpsa_formulation_report.html", help="Output HTML report path")

    p_srv = sub.add_parser("serve", help="Start Formulation Workbench UI & JSON REST inference server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    p_lab = sub.add_parser("lab", help="Start unified 4-tab DPSA Simulator Lab (Proteins + Polymers + GT Arena)")
    p_lab.add_argument("--host", default="127.0.0.1")
    p_lab.add_argument("--port", type=int, default=8501)
    p_lab.add_argument("--device", default="cuda")

    args = parser.parse_args(argv)
    if args.cmd == "analyze":
        an = analyze_graph_rpa(_build_topo(args))
        print(json.dumps({k: v for k, v in an.items() if not k.startswith("_")}, indent=2))
        return

    if args.cmd == "serve":
        srv = create_server(args.host, args.port)
        print(f"DPSA Formulation Workbench & REST API listening on http://{args.host}:{args.port} (Ctrl+C to stop)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return

    if args.cmd == "lab":
        from .lab_server import create_lab_server
        srv = create_lab_server(host=args.host, port=args.port, device=args.device)
        print(f"DPSA Simulator Lab listening on http://{args.host}:{args.port} (Ctrl+C to stop)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return

    model = PolymerWorldModel()
    if args.cmd == "simulate":
        alphas = [float(x) for x in args.alphas.split(",")]
        print(json.dumps(model.simulate_3stage(_build_topo(args), alphas_ab=alphas), indent=2))
    elif args.cmd == "odt":
        print(json.dumps(model.scan_odt(_build_topo(args)), indent=2))
    elif args.cmd == "inverse":
        tgt = tuple(float(x) for x in args.target.split(","))
        res = model.inverse_design_3stage(_build_topo(args), target_seg=tgt, stress_weight=args.stress_weight)
        print(json.dumps({k: v for k, v in res.items() if not k.endswith("_curve")}, indent=2))
    elif args.cmd == "codesign":
        tgt = tuple(float(x) for x in args.target.split(","))
        print(json.dumps(model.codesign_library(target_seg=tgt, stress_weight=args.stress_weight), indent=2))
    elif args.cmd == "batch":
        res = model.batch_screen_csv(args.input_csv, out_csv_path=args.out)
        print(json.dumps({"rows_screened": len(res), "out_csv": args.out, "results": res}, indent=2))
    elif args.cmd == "report":
        tgt = tuple(float(x) for x in args.target.split(","))
        html = generate_formulation_report(model, _build_topo(args), target_seg=tgt, stress_weight=args.stress_weight)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"Saved printable engineering formulation report -> {args.out} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
