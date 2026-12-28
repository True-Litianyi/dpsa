#!/usr/bin/env python3
"""
DPSA Simulator Lab HTTP Server (`dpsa/lab_server.py`).
Multi-threaded zero-framework HTTP/JSON server hosting the unified 4-tab Simulator UI
and real GPU inference + real physics-engine GT comparison endpoints.

Usage:
    CUDA_VISIBLE_DEVICES=0 python3 -m dpsa.lab_server --host 127.0.0.1 --port 8501
"""
from __future__ import annotations

import argparse
import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .lab_runners import DPSALabEngine


def create_lab_server(host: str = "127.0.0.1", port: int = 8501, device: str = "cuda") -> ThreadingHTTPServer:
    engine = DPSALabEngine(device_str=device)
    ui_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab_ui.html")

    class LabHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_bytes(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, allow_nan=False).encode("utf-8")
            self._send_bytes(code, raw, "application/json; charset=utf-8")

        def do_OPTIONS(self):
            self._send_bytes(204, b"", "text/plain")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html", "/lab"):
                if os.path.exists(ui_path):
                    with open(ui_path, "rb") as f:
                        self._send_bytes(200, f.read(), "text/html; charset=utf-8")
                else:
                    self._send_json(404, {"error": "lab_ui.html not found"})
                return
            if path == "/api/status":
                self._send_json(200, engine.get_status_and_catalogs())
                return
            if path.startswith("/api/job/"):
                jid = path[len("/api/job/"):].strip("/")
                j = engine.get_job(jid)
                if j is None:
                    self._send_json(404, {"error": f"Unknown job {jid}"})
                else:
                    self._send_json(200, j)
                return
            self._send_json(404, {"error": f"Unknown GET route: {path}"})

        def do_POST(self):
            path = self.path.split("?")[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
                if path == "/api/atlas/simulate":
                    resp = engine.simulate_atlas(
                        protein_id=body.get("protein_id"),
                        custom_pdb=body.get("custom_pdb"),
                        n_samples=int(body.get("n_samples", 20)),
                        tau_ns=float(body.get("tau_ns", 100.0)),
                        polish=bool(body.get("polish", True)),
                        seed=int(body.get("seed", 42)),
                        model_version=str(body.get("model_version", "v50")),
                        temp_K=float(body.get("temp_K", 300.0)),
                    )
                elif path == "/api/atlas/openmm":
                    jid = engine.start_openmm_audit(
                        pred_pdb=str(body["pred_pdb"]),
                        crys_pdb=body.get("crys_pdb"),
                        md_steps=int(body.get("md_steps", 1000)),
                        temp_K=float(body.get("temp_K", 300.0)),
                    )
                    resp = {"job_id": jid, "status": "running"}
                elif path == "/api/mdcath/simulate":
                    resp = engine.simulate_mdcath(
                        dom_idx=body.get("dom_idx"),
                        temp_K=float(body.get("temp_K", 379.0)),
                        horizon_ns=float(body.get("horizon_ns", 300.0)),
                        model_key=str(body.get("model_key", "esm2_gnm")),
                        sampler=str(body.get("sampler", "sobol_qmc64")),
                        seed=int(body.get("seed", 42)),
                    )
                elif path == "/api/polymer/simulate":
                    resp = engine.simulate_polymer(body)
                elif path == "/api/polymer/pygamd":
                    jid = engine.start_pygamd_gt(body)
                    resp = {"job_id": jid, "status": "running"}
                elif path == "/api/seqmut/simulate":
                    resp = engine.simulate_seqmut(
                        wt_name=body.get("wt_name"),
                        custom_seq=body.get("custom_seq"),
                        pos=int(body.get("pos", 10)),
                        mut_aa=str(body.get("mut_aa", "A")),
                        temp_K=float(body.get("temp_K", 379.0)),
                        action=str(body.get("action", "mutate")),
                    )
                else:
                    self._send_json(404, {"error": f"Unknown POST route: {path}"})
                    return
                self._send_json(200, resp)
            except Exception as e:
                traceback.print_exc()
                self._send_json(400, {"error": str(e)})

    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, port), LabHandler)


def main():
    ap = argparse.ArgumentParser(description="DPSA Simulator Lab Interactive Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    srv = create_lab_server(host=args.host, port=args.port, device=args.device)
    print(f"[DPSA-Lab] Listening on http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
