"""
Self-Contained, Print-to-PDF Industrial Formulation & Process Recipe Spec Report Generator.
Produces zero-dependency HTML engineering reports with inline vector SVG kinetics, ODT phase diagrams,
and multi-topology Pareto charts directly from the DPSA-v3.1 CPU SDK.
"""

from datetime import datetime, timezone
from html import escape
from typing import Dict, List, Optional, Tuple

from .sdk import PolymerTopology, PolymerWorldModel, analyze_graph_rpa


def _svg_polyline(xs: List[float], ys: List[float], x0: float, x1: float, y0: float, y1: float,
                  w: float, h: float, pad_l: float = 46, pad_r: float = 16, pad_t: float = 16, pad_b: float = 30) -> str:
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    pts = []
    for x, y in zip(xs, ys):
        px = pad_l + (x - x0) / max(1e-9, x1 - x0) * pw
        py = pad_t + (1.0 - (y - y0) / max(1e-9, y1 - y0)) * ph
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def _render_kinetics_svg(seg: List[float], bs: List[float], targets: Tuple[float, float, float]) -> str:
    w, h = 520, 220
    pad_l, pad_r, pad_t, pad_b = 48, 48, 18, 32
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    ts = [i * 0.5 for i in range(len(seg))]  # 0..20k steps
    y_max = max(0.35, max(seg) * 1.15, max(targets) * 1.15)
    pts_seg = _svg_polyline(ts, seg, 0.0, 20.0, 0.0, y_max, w, h, pad_l, pad_r, pad_t, pad_b)
    bs_min, bs_max = min(bs) - 0.02, max(bs) + 0.02
    pts_bs = _svg_polyline(ts, bs, 0.0, 20.0, bs_min, bs_max, w, h, pad_l, pad_r, pad_t, pad_b)

    x_s1 = pad_l + 7.0 / 20.0 * pw
    x_s2 = pad_l + 12.0 / 20.0 * pw
    marks = []
    for t_val, tgt_v, lbl in ((7.0, targets[0], "S1*"), (12.0, targets[1], "S2*"), (20.0, targets[2], "S3*")):
        cx = pad_l + t_val / 20.0 * pw
        cy = pad_t + (1.0 - tgt_v / y_max) * ph
        marks.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="#e11d48" stroke="#fff" stroke-width="1.5"/>'
                     f'<text x="{cx - 4:.1f}" y="{cy - 8:.1f}" font-size="10" font-weight="700" fill="#be123c" text-anchor="end">{lbl}={tgt_v:.2f}</text>')

    return f"""<svg viewBox="0 0 {w} {h}" width="100%" style="background:#fff;border:1px solid #e2e8f0;border-radius:8px;">
      <rect x="{pad_l}" y="{pad_t}" width="{x_s1 - pad_l:.1f}" height="{ph}" fill="#eff6ff" opacity="0.55"/>
      <rect x="{x_s1:.1f}" y="{pad_t}" width="{x_s2 - x_s1:.1f}" height="{ph}" fill="#fef2f2" opacity="0.55"/>
      <rect x="{x_s2:.1f}" y="{pad_t}" width="{pad_l + pw - x_s2:.1f}" height="{ph}" fill="#f0fdf4" opacity="0.55"/>
      <line x1="{x_s1:.1f}" y1="{pad_t}" x2="{x_s1:.1f}" y2="{pad_t+ph}" stroke="#94a3b8" stroke-dasharray="3,3"/>
      <line x1="{x_s2:.1f}" y1="{pad_t}" x2="{x_s2:.1f}" y2="{pad_t+ph}" stroke="#94a3b8" stroke-dasharray="3,3"/>
      <line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#334155"/>
      <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#334155"/>
      <polyline fill="none" stroke="#0284c7" stroke-width="2.6" points="{pts_seg}"/>
      <polyline fill="none" stroke="#0d9488" stroke-width="1.8" stroke-dasharray="5,3" points="{pts_bs}"/>
      {"".join(marks)}
      <text x="{(pad_l + x_s1)/2:.1f}" y="{pad_t+12}" font-size="9.5" fill="#1d4ed8" text-anchor="middle" font-weight="600">Stage 1 (0–7k)</text>
      <text x="{(x_s1 + x_s2)/2:.1f}" y="{pad_t+12}" font-size="9.5" fill="#b91c1c" text-anchor="middle" font-weight="600">Stage 2 (7–12k)</text>
      <text x="{(x_s2 + pad_l + pw)/2:.1f}" y="{pad_t+12}" font-size="9.5" fill="#15803d" text-anchor="middle" font-weight="600">Stage 3 (12–20k)</text>
      <text x="{pad_l + pw/2:.1f}" y="{h - 6}" font-size="10.5" fill="#334155" text-anchor="middle">DPD Simulation Time (×1,000 Steps) · Solid Blue: Segregation | Dashed Teal: Stress &lt;r²&gt;</text>
      <text x="14" y="{pad_t + ph/2:.1f}" font-size="10.5" fill="#0284c7" text-anchor="middle" transform="rotate(-90 14 {pad_t + ph/2:.1f})">Segregation</text>
      <text x="{w - 12}" y="{pad_t + ph/2:.1f}" font-size="10" fill="#0d9488" text-anchor="middle" transform="rotate(90 {w - 12} {pad_t + ph/2:.1f})">&lt;r²&gt; Stress</text>
    </svg>"""


def _render_odt_svg(alphas: List[float], segs: List[float], alpha_odt: float) -> str:
    w, h = 420, 220
    pad_l, pad_r, pad_t, pad_b = 46, 18, 18, 32
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    a0, a1 = min(alphas), max(alphas)
    y_max = max(0.35, max(segs) * 1.15)
    pts = _svg_polyline(alphas, segs, a0, a1, 0.0, y_max, w, h, pad_l, pad_r, pad_t, pad_b)
    x_odt = pad_l + (alpha_odt - a0) / max(1e-9, a1 - a0) * pw
    return f"""<svg viewBox="0 0 {w} {h}" width="100%" style="background:#fff;border:1px solid #e2e8f0;border-radius:8px;">
      <line x1="{x_odt:.1f}" y1="{pad_t}" x2="{x_odt:.1f}" y2="{pad_t+ph}" stroke="#d97706" stroke-width="1.6" stroke-dasharray="4,3"/>
      <text x="{min(w - 60, x_odt + 5):.1f}" y="{pad_t + 16}" font-size="10" font-weight="700" fill="#b45309">ODT αc ≈ {alpha_odt:.1f}</text>
      <line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#334155"/>
      <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#334155"/>
      <polyline fill="none" stroke="#0369a1" stroke-width="2.6" points="{pts}"/>
      <text x="{pad_l + pw/2:.1f}" y="{h - 6}" font-size="10.5" fill="#334155" text-anchor="middle">Flory–Huggins Repulsion α_AB (DPD Units)</text>
      <text x="14" y="{pad_t + ph/2:.1f}" font-size="10.5" fill="#0369a1" text-anchor="middle" transform="rotate(-90 14 {pad_t + ph/2:.1f})">Equil. Seg.</text>
    </svg>"""


def generate_formulation_report(
    model: PolymerWorldModel,
    topo: PolymerTopology,
    target_seg: Tuple[float, float, float] = (0.22, 0.08, 0.18),
    stress_weight: float = 0.0,
    include_codesign: bool = True,
) -> str:
    """Generate a self-contained printable HTML Engineering Formulation Specification Report."""
    an = analyze_graph_rpa(topo)
    inv = model.inverse_design_3stage(topo, target_seg=target_seg, stress_weight=stress_weight)
    odt = model.scan_odt(topo)
    codesign = model.codesign_library(target_seg=target_seg, stress_weight=stress_weight) if include_codesign else None

    svg_kin = _render_kinetics_svg(inv["segregation_curve"], inv["bond_stretch_curve"], target_seg)
    svg_odt = _render_odt_svg(odt["alphas"], odt["segregation"], odt["alpha_odt_est"])
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    a1, a2, a3 = inv["discovered_alphas"]
    h1, h2, h3 = inv["predicted_hits"]

    codesign_html = ""
    if codesign:
        rows_html = []
        for rank, r in enumerate(codesign["pareto_ranking"][:8], start=1):
            hl = ' style="background:#f0f9ff;font-weight:700;"' if r["topology"] == topo.name else ""
            rows_html.append(
                f"<tr{hl}><td>#{rank}</td><td>{escape(str(r['topology']))}</td>"
                f"<td>{r['N_RPA_AB']:.2f}</td><td>{r['g_topo']:.3f}</td>"
                f"<td>[{r['discovered_alphas'][0]:.1f}, {r['discovered_alphas'][1]:.1f}, {r['discovered_alphas'][2]:.1f}]</td>"
                f"<td>{r['target_mae']:.4f}</td><td>{r['final_bond_stretch']:.4f}</td><td>{r['domain_spacing_L0']:.2f}</td></tr>"
            )
        codesign_html = f"""
        <h2>3. 10-Architecture Multi-Objective Co-Design Benchmark ({codesign['total_screen_ms']:.0f} ms CPU)</h2>
        <p class="note">Alternative polymer architectures automatically optimized for the exact same 3-stage target profile <code>{list(target_seg)}</code> and ranked by lowest internal chain-stretch stress &lt;r²&gt; (feasible MAE &lt; 0.03):</p>
        <table>
          <thead><tr><th>Rank</th><th>Architecture</th><th>Graph-RPA N<sub>eff</sub></th><th>Rouse g</th><th>Optimal α* [S1, S2, S3]</th><th>Target MAE</th><th>Internal Stress &lt;r²&gt;</th><th>Est. L<sub>0</sub></th></tr></thead>
          <tbody>{"".join(rows_html)}</tbody>
        </table>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>DPSA Formulation Spec Report — {escape(topo.name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; color:#0f172a; background:#fcfcfb; max-width:980px; margin:28px auto; padding:0 24px 48px; line-height:1.6; }}
  header {{ border-bottom:2px solid #0f172a; padding-bottom:14px; margin-bottom:22px; display:flex; justify-content:space-between; align-items:flex-end; }}
  h1 {{ margin:0; font-size:1.55rem; }}
  .sub {{ color:#475569; font-size:0.88rem; margin-top:4px; }}
  h2 {{ font-size:1.12rem; color:#0369a1; border-bottom:1px solid #e2e8f0; padding-bottom:4px; margin-top:26px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:16px 0 22px; }}
  .kpi {{ background:#fff; border:1px solid #e2e8f0; border-radius:8px; padding:12px 14px; }}
  .kpi .k {{ font-size:0.74rem; text-transform:uppercase; color:#64748b; letter-spacing:0.04em; }}
  .kpi .v {{ font-size:1.3rem; font-weight:700; color:#0f172a; font-family:"SF Mono",Menlo,monospace; margin-top:2px; }}
  .charts {{ display:grid; grid-template-columns:1.25fr 1fr; gap:16px; margin:16px 0; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.88rem; background:#fff; margin-top:10px; }}
  th, td {{ border-bottom:1px solid #e2e8f0; padding:8px 10px; text-align:left; font-family:"SF Mono",Menlo,monospace; }}
  th {{ background:#f8fafc; font-family:inherit; font-weight:700; color:#334155; }}
  .note {{ font-size:0.86rem; color:#475569; }}
  .scope {{ background:#f8fafc; border-left:3px solid #0284c7; padding:10px 14px; font-size:0.84rem; color:#334155; margin-top:24px; }}
  @media print {{ body {{ margin:0; background:#fff; }} .no-print {{ display:none; }} }}
</style>
</head>
<body>
  <header>
    <div>
      <h1>Polymer Formulation &amp; Thermal Process Specification</h1>
      <div class="sub">Architecture: <strong>{escape(topo.name)}</strong> &middot; Engine: <code>DPSA-v3.1 Dual-Scale (int8 CPU)</code> &middot; Generated {now_str}</div>
    </div>
    <button class="no-print" onclick="window.print()" style="background:#0369a1;color:#fff;border:none;border-radius:6px;padding:8px 14px;font-weight:600;cursor:pointer;">Print / Save PDF</button>
  </header>

  <div class="kpi-grid">
    <div class="kpi"><div class="k">Graph-RPA N<sub>eff</sub></div><div class="v">{an['N_RPA_AB']:.2f}</div></div>
    <div class="kpi"><div class="k">Rouse Contraction g</div><div class="v">{an['g_topo']:.3f}</div></div>
    <div class="kpi"><div class="k">Est. ODT α<sub>c</sub></div><div class="v">{odt['alpha_odt_est']:.1f}</div></div>
    <div class="kpi"><div class="k">3-Stage Target MAE</div><div class="v">{inv['target_mae']:.4f}</div></div>
    <div class="kpi"><div class="k">Internal Chain Stress &lt;r²&gt;</div><div class="v">{inv['final_bond_stretch']:.4f}</div></div>
    <div class="kpi"><div class="k">Domain Spacing L<sub>0</sub></div><div class="v">{inv['domain_spacing_L0']:.2f}</div></div>
    <div class="kpi"><div class="k">Beads / Fiedler λ<sub>2</sub></div><div class="v">{an['N']} / {an['fiedler_lambda2']:.3f}</div></div>
    <div class="kpi"><div class="k">CPU Inverse Solve</div><div class="v">{inv['solve_ms']:.0f} ms</div></div>
  </div>

  <h2>1. Discovered 3-Stage Thermal Annealing Process Recipe</h2>
  <table>
    <thead><tr><th>Process Stage</th><th>DPD Horizon</th><th>Optimal Repulsion α<sub>AB</sub>*</th><th>Target Segregation</th><th>Predicted Hit</th><th>Abs. Error</th></tr></thead>
    <tbody>
      <tr><td>Stage 1 · Initial Quench</td><td>0 → 7,000 steps</td><td><strong>{a1:.2f}</strong></td><td>{target_seg[0]:.4f}</td><td>{h1:.4f}</td><td>{abs(h1 - target_seg[0]):.4f}</td></tr>
      <tr><td>Stage 2 · Intermediate Reheat</td><td>7,000 → 12,000 steps</td><td><strong>{a2:.2f}</strong></td><td>{target_seg[1]:.4f}</td><td>{h2:.4f}</td><td>{abs(h2 - target_seg[1]):.4f}</td></tr>
      <tr><td>Stage 3 · Final Morphology Lock</td><td>12,000 → 20,000 steps</td><td><strong>{a3:.2f}</strong></td><td>{target_seg[2]:.4f}</td><td>{h3:.4f}</td><td>{abs(h3 - target_seg[2]):.4f}</td></tr>
    </tbody>
  </table>

  <h2>2. Predicted 3D Microphase Kinetics &amp; Order–Disorder Phase Margin</h2>
  <div class="charts">
    <div>{svg_kin}</div>
    <div>{svg_odt}</div>
  </div>

  {codesign_html}

  <div class="scope">
    <strong>Engineering Validation &amp; Scope Notice:</strong> Predictions are generated by the H100-trained <code>DPSA-v3.1 Dual-Scale</code> continuous-time Metzler Markov semigroup (11-OOD 3D <code>PYGAMD v1.5.1</code> Seg MAE = 0.0470 &plusmn; 0.0021; internal stress MAE = 0.008–0.014 across 12k–98k-bead benchmarks). Repulsion parameters α<sub>AB</sub> map to Flory–Huggins χ via χ &approx; 0.306(α<sub>AB</sub> &minus; 25). Recommended practice: run final top-ranked candidates through one confirmatory 3D DPD/MD verification before pilot synthesis.
  </div>
</body>
</html>"""
