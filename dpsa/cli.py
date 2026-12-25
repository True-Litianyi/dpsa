"""Command-Line Interface (`dpsa-sim`) for DPSA-v3.1 Polymer World Model, Batch Screening & Report Export."""

import argparse
import json
import sys

from .report_gen import generate_formulation_report
from .sdk import PolymerTopology, PolymerWorldModel, analyze_graph_rpa
from .server import create_server


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dpsa-sim", description="DPSA-v3.1 Polymer World Model & Inverse Formulation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Compute exact Colored-Laplacian Graph-RPA & Rouse invariants")
    p_an.add_argument("--topology", default="ring", help="linear|ring|triblock_aba|triblock_abc|pentablock|star3|star4|star5|comb|dendrimer|blend")

    p_sim = sub.add_parser("simulate", help="Simulate 20,000-step 3D DPD trajectory in milliseconds")
    p_sim.add_argument("--topology", default="ring")
    p_sim.add_argument("--alphas", default="64,30,52", help="Comma-separated 3-stage alpha_AB values")

    p_odt = sub.add_parser("odt", help="Scan 21-point Order-Disorder Transition phase curve")
    p_odt.add_argument("--topology", default="ring")

    p_inv = sub.add_parser("inverse", help="Solve 3-stage inverse thermal annealing protocol")
    p_inv.add_argument("--topology", default="ring")
    p_inv.add_argument("--target", default="0.22,0.08,0.18", help="Target segregation S1*,S2*,S3* at 7k,12k,20k")
    p_inv.add_argument("--stress-weight", type=float, default=0.0, help="Multi-objective stress penalty weight")

    p_co = sub.add_parser("codesign", help="Screen 10 polymer topologies x 3-stage annealing Pareto frontier")
    p_co.add_argument("--target", default="0.26,0.09,0.26")
    p_co.add_argument("--stress-weight", type=float, default=0.0)

    p_bat = sub.add_parser("batch", help="Batch-screen a CSV formulation table on CPU")
    p_bat.add_argument("input_csv", help="Path to input formulation CSV")
    p_bat.add_argument("--out", default=None, help="Optional output CSV path")

    p_rep = sub.add_parser("report", help="Generate printable HTML/SVG Engineering Process Recipe Report")
    p_rep.add_argument("--topology", default="ring")
    p_rep.add_argument("--target", default="0.22,0.08,0.18")
    p_rep.add_argument("--stress-weight", type=float, default=0.0)
    p_rep.add_argument("--out", default="dpsa_formulation_report.html", help="Output HTML report path")

    p_srv = sub.add_parser("serve", help="Start Formulation Workbench UI & JSON REST inference server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    args = parser.parse_args(argv)
    if args.cmd == "analyze":
        an = analyze_graph_rpa(PolymerTopology.from_preset(args.topology))
        print(json.dumps({k: v for k, v in an.items() if not k.startswith("_")}, indent=2))
        return

    if args.cmd == "serve":
        srv = create_server(args.host, args.port)
        print(f"DPSA-v3.1 Formulation Workbench & REST API listening on http://{args.host}:{args.port} (Ctrl+C to stop)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return

    model = PolymerWorldModel()
    if args.cmd == "simulate":
        alphas = [float(x) for x in args.alphas.split(",")]
        print(json.dumps(model.simulate_3stage(PolymerTopology.from_preset(args.topology), alphas_ab=alphas), indent=2))
    elif args.cmd == "odt":
        print(json.dumps(model.scan_odt(PolymerTopology.from_preset(args.topology)), indent=2))
    elif args.cmd == "inverse":
        tgt = tuple(float(x) for x in args.target.split(","))
        res = model.inverse_design_3stage(PolymerTopology.from_preset(args.topology), target_seg=tgt, stress_weight=args.stress_weight)
        print(json.dumps({k: v for k, v in res.items() if not k.endswith("_curve")}, indent=2))
    elif args.cmd == "codesign":
        tgt = tuple(float(x) for x in args.target.split(","))
        print(json.dumps(model.codesign_library(target_seg=tgt, stress_weight=args.stress_weight), indent=2))
    elif args.cmd == "batch":
        res = model.batch_screen_csv(args.input_csv, out_csv_path=args.out)
        print(json.dumps({"rows_screened": len(res), "out_csv": args.out, "results": res}, indent=2))
    elif args.cmd == "report":
        tgt = tuple(float(x) for x in args.target.split(","))
        html = generate_formulation_report(model, PolymerTopology.from_preset(args.topology), target_seg=tgt, stress_weight=args.stress_weight)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"Saved printable engineering formulation report -> {args.out} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
