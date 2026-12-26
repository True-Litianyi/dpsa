# DPSA Reproducibility & Benchmark Artifact Suite

This directory provides the exact data split manifest, raw experimental logs, preprocessing/training scripts for DPSA and all 9 benchmarked paradigms, pretrained checkpoint verification tools, and a zero-GPU table-reproduction verifier.

## 1. Zero-GPU One-Command Verification (All Main Tables & Splits)

Verify the exact `4,234 / 470` zero-homolog CATH domain split (`0` PDB4 overlap, `0` CATH H-superfamily overlap) and recompute every headline metric and 3-seed `Mean ± Std` directly from the committed raw JSON logs:

```bash
python3 benchmarks/reproduce_tables.py
```

## 2. Pretrained Protein Checkpoints

Six pretrained protein checkpoints (`53 MB` compressed) are attached to the GitHub Release (`v1.0.1`):

- `ckpt_DPSA_ThermoDB_GMM_30k_s42.pt` — Detailed-balance `DPSA-ThermoDB + GMM` (mdCATH-4704)
- `ckpt_DPSA_GNM_GMM_30k_s42.pt` — Unconstrained `DPSA-GNM + GMM` (mdCATH-4704)
- `ckpt_dpsa_seqonly_esm2_s42.pt` — Sequence-only `ESM-2 + DPSA-ThermoDB`
- `ckpt_dpsa_gnm_esm2_s42.pt` — Crystal `GNM + ESM-2 + DPSA-ThermoDB`
- `ckpt_graph_dpsa_v3.pt` — Residue-level `Graph-DPSA-v3` semigroup
- `ckpt_se3_crossprot_v2.pt` — `DPSA-SE(3)-CrossProt-3D v2` (`dim=192, depth=6`) 3D backbone flow decoder

Download and verify exact detailed-balance and Chapman–Kolmogorov invariants locally (CPU or GPU):

```bash
curl -LO https://github.com/True-Litianyi/dpsa/releases/download/v1.0.1/dpsa_v101_protein_checkpoints.tar.gz
mkdir -p checkpoints && tar -xzf dpsa_v101_protein_checkpoints.tar.gz -C checkpoints/
python3 benchmarks/mdcath4704/eval_checkpoint.py --ckpt checkpoints/ckpt_DPSA_ThermoDB_GMM_30k_s42.pt
```

## 3. Public External Datasets

All external datasets used in the benchmarks are publicly accessible:

| Benchmark | Public Source | License / Citation |
|---|---|---|
| **mdCATH-4704** (4,704 domains × 5 T × 5 replicates) | [mdCATH on HuggingFace / PlayMolecule](https://huggingface.co/datasets/compsciencelab/mdCATH) | Mirarchi et al., *Sci. Data* 2024 |
| **Chignolin (CLN025)** | [Timewarp / D. E. Shaw Research](https://zenodo.org/records/10035702) | Klein et al., *NeurIPS* 2023; Lindorff-Larsen et al., *Science* 2011 |
| **Meltome Atlas ($T_m$)** | [Meltome Atlas](https://meltomeatlas.proteomics.wzw.tum.de/) | Jarzab et al., *Nat. Methods* 2020 |
| **MegaScale ($\Delta G / \Delta\Delta G$)** | [Zenodo 7992926](https://zenodo.org/records/7992926) | Tsuboyama et al., *Nature* 2023 |

## 4. Directory Contents

- `splits/mdcath4704_split_4234_470.json` — Exact train/test domain IDs and 4-level CATH H-superfamily assignments (`4,234` train, `470` test; `0` PDB4 overlap, `0` CATH H-superfamily overlap).
- `results/*.json` — Committed raw JSON logs from every benchmark run (`mdCATH-4704` 9 paradigms, 3-seed matched-30k audit, `MC=1` vs `MC=32` AdaLN-DiT, `DPSA-ThermoDB-GMM`, `DPSA-GNM-GMM`, ablations, scaling curves, `ESM-2` Meltome/MegaScale wet-lab transfer, `Graph-DPSA-v3`, `DPSA-SE(3)-CrossProt-3D`, Chignolin 3-seed matched & 92-atom SC-Proj, and Polymer ETD-1 / Stress transfer).
- `mdcath4704/` — Complete preprocessing (`extract_mdcath_all.py`, `merge_mdcath_all.py`), 9-paradigm baseline training (`train_9paradigm_baselines.py`), strict matched-30k audit (`audit_matched30k.py`), `DPSA-ThermoDB-GMM` (`train_thermodb_gmm.py`), `ESM-2` wet-lab transfer (`run_esm2_wetlab.py`, `run_esm2_gnm_and_ddg.py`), `Graph-DPSA-v3` (`train_graph_dpsa_rmsf.py`), and `DPSA-SE(3)-CrossProt-3D` (`train_se3_crossprot_3d.py`).
- `chignolin/` — 3-seed matched-budget Chignolin folding (`run_chignolin_3seed_matched.py`) and 92-heavy-atom internal-coordinate projection (`train_chignolin_allatom_ic.py`).
- `polymer/` — Polymer `ETD-1` vs `Euler` convergence and 11-OOD / 5-CoDesign stress transfer (`train_polymer_etd_stress.py`).
