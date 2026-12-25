"""Command-Line Interface (`dpsa-sim`) for DPSA-v3.1 Polymer World Model & Inverse Design."""

import argparse
import json
import sys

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

    p_co = sub.add_parser("codesign", help="Screen 10 polymer topologies x 3-stage annealing Pareto frontier")
    p_co.add_argument("--target", default="0.26,0.09,0.26")

    p_srv = sub.add_parser("serve", help="Start JSON REST inference server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    args = parser.parse_args(argv)
    if args.cmd == "analyze":
        an = analyze_graph_rpa(PolymerTopology.from_preset(args.topology))
        print(json.dumps({k: v for k, v in an.items() if not k.startswith("_")}, indent=2))
        return

    if args.cmd == "serve":
        srv = create_server(args.host, args.port)
        print(f"DPSA-v3.1 REST server listening on http://{args.host}:{args.port} (Ctrl+C to stop)")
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
        print(json.dumps(model.inverse_design_3stage(PolymerTopology.from_preset(args.topology), target_seg=tgt), indent=2))
    elif args.cmd == "codesign":
        tgt = tuple(float(x) for x in args.target.split(","))
        print(json.dumps(model.codesign_library(target_seg=tgt), indent=2))


if __name__ == "__main__":
    main()
