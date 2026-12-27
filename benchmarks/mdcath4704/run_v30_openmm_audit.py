#!/usr/bin/env python3
"""
DPSA v3.0 — Independent 3rd-Party OpenMM 8.6 (AMBER14SB + GBn2 Implicit Solvent, OpenCL GPU)
30-Domain Unseen Full All-Atom Physical Certification Suite (Zero OpenCL Context Leak!).

Runs each domain (1 crystal + 3 DPSA + 3 Autoreg = 7 models) in a clean child process so
NVIDIA's per-process OpenCL context limit is never hit -> 100% reliable across all 30 domains (210 models)!
"""
import argparse, gc, glob, json, os, subprocess, sys, time
import numpy as np


def run_single_domain(pdb_dir, dn, md_steps, out_json):
    import openmm.app as app
    from audit_v30_openmm_pdb import split_pdb_models, audit_single_model_openmm
    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    res = {"crystal": [], "dpsa": [], "autoreg": []}
    for role in ("crystal", "dpsa", "autoreg"):
        fp = os.path.join(pdb_dir, f"{dn}_{role}.pdb")
        if not os.path.exists(fp):
            continue
        models = split_pdb_models(fp)
        for mi, ms in enumerate(models):
            r = audit_single_model_openmm(ms, ff, md_steps=md_steps)
            r["domain"] = dn; r["model_idx"] = mi
            res[role].append(r)
            gc.collect()
    json.dump(res, open(out_json, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb_dir", default="./data/v30/se3_allatom_1k/audit_pdbs")
    ap.add_argument("--out", default="./data/v30/se3_allatom_1k/res_v30_openmm_30dom_audit.json")
    ap.add_argument("--md_steps", type=int, default=1000)
    ap.add_argument("--max_doms", type=int, default=30)
    ap.add_argument("--single_dom", default="")
    ap.add_argument("--single_out", default="")
    args = ap.parse_args()

    if args.single_dom:
        run_single_domain(args.pdb_dir, args.single_dom, args.md_steps, args.single_out)
        return

    crys_files = sorted(glob.glob(os.path.join(args.pdb_dir, "*_crystal.pdb")))[: args.max_doms]
    doms = [os.path.basename(p).replace("_crystal.pdb", "") for p in crys_files]
    tmp_dir = os.path.join(args.pdb_dir, "_openmm_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    print(f"=== OpenMM 8.6 AMBER14SB+GBn2 Clean-Subprocess Audit on {len(doms)} UNSEEN CATH Domains (md_steps={args.md_steps}) ===", flush=True)

    t0 = time.time()
    all_rows = {"crystal": [], "dpsa": [], "autoreg": []}
    for di, dn in enumerate(doms):
        so = os.path.join(tmp_dir, f"{dn}.json")
        if not os.path.exists(so):
            subprocess.run(
                [sys.executable, __file__, "--pdb_dir", args.pdb_dir, "--md_steps", str(args.md_steps), "--single_dom", dn, "--single_out", so],
                check=True,
            )
        d_res = json.load(open(so))
        for role in ("crystal", "dpsa", "autoreg"):
            all_rows[role].extend(d_res[role])
        if (di + 1) % 5 == 0 or di == len(doms) - 1:
            d_ok = [r for r in all_rows["dpsa"] if r["ok"]]
            d_md = [r for r in all_rows["dpsa"] if r["ok_md"]]
            a_md = [r for r in all_rows["autoreg"] if r["ok_md"]]
            print(f"  Audited {di+1:2d}/{len(doms)} doms ({len(all_rows['dpsa'])} models) | "
                  f"DPSA ZeroCrash={100*len(d_md)/max(len(all_rows['dpsa']),1):.1f}% MinDrift={np.mean([r['min_heavy_drift_A'] for r in d_ok]):.3f}Å "
                  f"| Autoreg ZeroCrash={100*len(a_md)/max(len(all_rows['autoreg']),1):.1f}% | {time.time()-t0:.1f}s", flush=True)

    summary = {"n_domains": len(doms), "md_steps": args.md_steps, "elapsed_s": time.time() - t0}
    for role in ("crystal", "dpsa", "autoreg"):
        rows = all_rows[role]
        ok_r = [r for r in rows if r["ok"]]
        md_r = [r for r in rows if r["ok_md"]]
        # Use median E_min alongside mean (since single exploding Autoreg clash can push mean to +1e12 kJ/res!)
        e_mins = [r["e_min_kJ_per_res"] for r in ok_r if np.isfinite(r["e_min_kJ_per_res"])]
        e_neg_pct = float(100.0 * np.mean([e < 0.0 for e in e_mins])) if e_mins else 0.0
        s = {
            "n_models": len(rows),
            "openmm_load_ok_pct": float(100.0 * len(ok_r) / max(len(rows), 1)),
            "openmm_md_zero_crash_pct": float(100.0 * len(md_r) / max(len(rows), 1)),
            "negative_amber_energy_pct": e_neg_pct,
            "rama_favored_pct": float(np.mean([r["rama_favored_pct"] for r in rows])),
            "rama_allowed_pct": float(np.mean([r["rama_allowed_pct"] for r in rows])),
            "median_e_min_kJ_per_res": float(np.median(e_mins)) if e_mins else float("nan"),
            "mean_e_min_kJ_per_res": float(np.mean(e_mins)) if e_mins else float("nan"),
            "mean_min_heavy_drift_A": float(np.mean([r["min_heavy_drift_A"] for r in ok_r])) if ok_r else float("nan"),
            "std_min_heavy_drift_A": float(np.std([r["min_heavy_drift_A"] for r in ok_r])) if ok_r else float("nan"),
            "mean_md_2ps_drift_A": float(np.mean([r["md_2ps_heavy_drift_A"] for r in md_r])) if md_r else float("nan"),
            "std_md_2ps_drift_A": float(np.std([r["md_2ps_heavy_drift_A"] for r in md_r])) if md_r else float("nan"),
        }
        summary[role] = s
        print(f"  >>> [{role:8s} n={s['n_models']:3d}] ZeroCrashMD={s['openmm_md_zero_crash_pct']:5.1f}% (NegE={e_neg_pct:5.1f}%) | "
              f"Rama={s['rama_favored_pct']:5.1f}%/{s['rama_allowed_pct']:5.1f}% | "
              f"MedE_min={s['median_e_min_kJ_per_res']:7.1f} kJ/res | MinDrift={s['mean_min_heavy_drift_A']:.3f}±{s['std_min_heavy_drift_A']:.3f}Å | "
              f"MD2psDrift={s['mean_md_2ps_drift_A']:.3f}±{s['std_md_2ps_drift_A']:.3f}Å", flush=True)

    json.dump({"summary": summary, "per_model": all_rows}, open(args.out, "w"), indent=2)
    print(f"SAVED {args.out}", flush=True)


if __name__ == "__main__":
    main()
