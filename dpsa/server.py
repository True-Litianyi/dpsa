"""
Zero-Dependency JSON REST Inference Server for DPSA-v3.1 Polymer World Model.
Run via: `dpsa-sim serve --host 127.0.0.1 --port 8080`
Endpoints:
  GET  /health       -> service & model status
  POST /v1/analyze   -> exact Graph-RPA + Rouse spectral invariants
  POST /v1/simulate  -> 20,000-step 3D DPD trajectory (~15 ms CPU)
  POST /v1/odt       -> 21-point Order-Disorder Transition phase curve
  POST /v1/inverse   -> 3-stage inverse thermal annealing recipe solver
  POST /v1/codesign  -> multi-topology Pareto co-design screening
"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional

from .sdk import PolymerTopology, PolymerWorldModel, analyze_graph_rpa


def _parse_topology(payload: dict) -> PolymerTopology:
    if "poly_types" in payload and "poly_edges" in payload:
        return PolymerTopology(
            name=payload.get("name", "CustomGraph"),
            poly_types=[int(x) for x in payload["poly_types"]],
            poly_edges=[(int(u), int(v)) for u, v in payload["poly_edges"]],
            mol_frac=float(payload.get("mol_frac", 1.0)),
            add_type=int(payload.get("add_type", -1)),
            add_len=int(payload.get("add_len", 1)),
        )
    return PolymerTopology.from_preset(payload.get("topology", "ring"), **payload.get("params", {}))


def create_server(host: str = "127.0.0.1", port: int = 8080, weights_path: Optional[str] = None) -> HTTPServer:
    model = PolymerWorldModel(weights_path=weights_path)

    class DPSAHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": model.version, "m": model.m, "rank": model.rank})
            else:
                self._send_json(404, {"error": f"Unknown GET route: {self.path}"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                if self.path == "/v1/analyze":
                    an = analyze_graph_rpa(_parse_topology(payload))
                    resp = {k: v for k, v in an.items() if not k.startswith("_")}
                elif self.path == "/v1/simulate":
                    topo = _parse_topology(payload)
                    resp = model.simulate_3stage(topo, alphas_ab=payload.get("alphas_ab", [64.0, 30.0, 52.0]))
                elif self.path == "/v1/odt":
                    topo = _parse_topology(payload)
                    resp = model.scan_odt(topo)
                elif self.path == "/v1/inverse":
                    topo = _parse_topology(payload)
                    tgt = tuple(float(x) for x in payload.get("target_seg", [0.22, 0.08, 0.18]))
                    resp = model.inverse_design_3stage(topo, target_seg=tgt)
                elif self.path == "/v1/codesign":
                    tgt = tuple(float(x) for x in payload.get("target_seg", [0.26, 0.09, 0.26]))
                    resp = model.codesign_library(target_seg=tgt)
                else:
                    self._send_json(404, {"error": f"Unknown POST route: {self.path}"})
                    return
                self._send_json(200, resp)
            except Exception as e:
                self._send_json(400, {"error": str(e)})

    return HTTPServer((host, port), DPSAHandler)
