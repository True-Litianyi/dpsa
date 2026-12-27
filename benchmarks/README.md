# DPSA Reproducibility & Benchmark Artifact Suite (`v3.0.0`)

This directory provides the exact data split manifests, raw experimental JSON logs, sanitized preprocessing/training scripts for DPSA and all benchmarked baselines, pretrained checkpoint verification tools, and a zero-GPU table-reproduction verifier.

## 1. Zero-GPU One-Command Verification (All Main Tables & Splits)

Verify the exact `4,234 / 470` zero-homolog CATH domain split (`0` PDB4 overlap, `0` CATH H-superfamily overlap) and recompute every `v1.0`, `v2.0`, and `v3.0` headline metric and 3-seed `Mean ± Std` directly from the committed raw JSON logs:

```bash
python3 benchmarks/reproduce_tables.py
```

## 2. Pretrained Protein Checkpoints (`v3.0.0`)

Six pretrained `v3.0.0` protein checkpoints (`~82 MB` compressed) are attached to GitHub Release `v3.0.0`:

- `ckpt_DPSA_ThermoDB_CholFlow_s42.pt` — Detailed-balance `DPSA-ThermoDB + CholeskyHellingerFlow2D` (`mdCATH-4704`, `DB = 2.3×10⁻¹⁸`, Sobol-QMC64 `2D-JSD = 0.00106`, beating 3-seed `AdaLN-DiT 0.00110`)
- `ckpt_DPSA_GNM_CholFlow_s42.pt` — Pure crystal `DPSA-GNM + CholeskyHellingerFlow2D` (`mdCATH-4704`, `RMSD = 1.277 Å`, `W1 = 1.644 Å`)
- `ckpt_DPSA_ESM2_GNM_CholFlow_s42.pt` — Crystal `GNM + ESM-2 + CholeskyHellingerFlow2D` (`mdCATH-4704`, Sobol-QMC64 `W1 = 1.612 Å`, `2D-JSD = 0.00100`, all-column sweep at `22.9×` speedup)
- `ckpt_se3_allatom_1k_v3.pt` — `DPSA-SE(3)-AllAtom-v3` (`613` CATH domains `50–200 AA`, exact $sp^2$ trans-peptide carbonyl `O(i)` + $(\phi,\psi,\omega)$ torsion supervision, `90.9%` Rama Favored, `98.9%` OpenMM AMBER14SB+GBn2 2 ps MD zero-crash)
- `ckpt_seq_graph_dpsa_v4_1k.pt` — Sequence-only per-residue `SeqGraph-DPSA-v4` scaled to `613` CATH domains (`50–200 AA`, zero crystal input, `MegaScale ΔΔG` zero-shot `+0.0200` / `+0.0217` $\rho$)
- `ckpt_dpsa_atlas_300k.pt` — Variable-length (`38–800 AA`, zero truncation) `DPSA-ATLAS-300K` (`GraphDPSAAtlasSemigroup` + `DPSAAtlasSE3AllAtomFlow`) trained on official ATLAS 300 K MD

Download and verify exact detailed-balance (`~4.3×10⁻¹⁹`) and Chapman–Kolmogorov (`~7.8×10⁻¹⁴`) invariants locally (CPU or GPU):

```bash
curl -LO https://github.com/True-Litianyi/dpsa/releases/download/v3.0.0/dpsa_v300_protein_checkpoints.tar.gz
mkdir -p checkpoints && tar -xzf dpsa_v300_protein_checkpoints.tar.gz -C checkpoints/
python3 benchmarks/mdcath4704/eval_checkpoint.py --ckpt checkpoints/ckpt_DPSA_ThermoDB_CholFlow_s42.pt
```

*(Prior `v2.0.0` and `v1.0.1` checkpoint archives remain permanently available on their respective GitHub Releases.)*

## 3. Public External Datasets

All external datasets used in the benchmarks are publicly accessible:

| Benchmark | Public Source | License / Citation |
|---|---|---|
| **ATLAS 300 K** (official 82-protein `atlas_test.csv` & AlphaFlow protocol) | [ATLAS MD Database](https://www.dcmb.med.umich.edu/atlas/) / [bjing2016/alphaflow](https://github.com/bjing2016/alphaflow) | Vander Meersche et al., *NAR* 2024; Jing et al., *ICML* 2024 |
| **mdCATH-4704** (4,704 domains × 5 T × 5 replicates) | [mdCATH on HuggingFace / PlayMolecule](https://huggingface.co/datasets/compsciencelab/mdCATH) | Mirarchi et al., *Sci. Data* 2024 |
| **Chignolin (CLN025)** | [Timewarp / D. E. Shaw Research](https://zenodo.org/records/10035702) | Klein et al., *NeurIPS* 2023; Lindorff-Larsen et al., *Science* 2011 |
| **Meltome Atlas ($T_m$)** | [Meltome Atlas](https://meltomeatlas.proteomics.wzw.tum.de/) | Jarzab et al., *Nat. Methods* 2020 |
| **MegaScale ($\Delta G / \Delta\Delta G$)** | [Zenodo 7992926](https://zenodo.org/records/7992926) | Tsuboyama et al., *Nature* 2023 |

## 4. Directory Contents

- `splits/mdcath4704_split_4234_470.json` — Exact train/test domain IDs and 4-level CATH H-superfamily assignments (`4,234` train, `470` test; `0` PDB4 overlap, `0` CATH H-superfamily overlap).
- `splits/atlas_test_82.csv` — Official 82-protein ATLAS 300 K test set (`39–724 AA`) from `bjing2016/alphaflow` (evaluated with zero length truncation using unmodified `analyze_ensembles.py` and `print_analysis.py`).
- `results/*.json` — Committed raw JSON logs from every `v0.8–v3.0` benchmark run (`mdCATH-4704` 9 paradigms, `v1.0` ThermoDB-GMM, `v2.0` SqrtFlow/AllAtom/SeqGraph, **`v3.0` 3-seed `CholeskyHellingerFlow2D` + Sobol-QMC64**, **`v3.0` 613-domain `50–200 AA` All-Atom `SE(3)×T⁴` & `SeqGraph-DPSA-v4`**, **`v3.0` independent OpenMM 8.6 `AMBER14SB+GBn2` 30-domain 2 ps MD audit**, and **`v3.0` official ATLAS 300 K 82-protein evaluation**).
- `mdcath4704/` — Complete preprocessing, 9-paradigm baseline training, `v1.0–v2.0` scripts, plus **`v3.0` scripts**: `train_v30_cholflow_sweep.py`, `train_v30_cholflow_3seeds.py`, `audit_v30_cholflow_qmc.py`, `train_v30_se3_allatom_613dom.py`, `audit_v30_openmm_pdb.py`, `run_v30_openmm_audit.py`, and `run_v30_seqgraph_613dom_ddg.py`.
- `atlas300k/` — Variable-length (`38–800 AA`) `train_dpsa_atlas_300k.py` (`GraphDPSAAtlasSemigroup` + `DPSAAtlasSE3AllAtomFlow`) for official ATLAS 300 K ensemble & `0 → 100 ns` kinetics benchmarks.
- `chignolin/` — 3-seed matched-budget Chignolin folding and 92-heavy-atom internal-coordinate projection.
- `polymer/` — Polymer `ETD-1` vs `Euler` convergence and 11-OOD / 5-CoDesign stress transfer.
