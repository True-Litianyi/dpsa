# DPSA Reproducibility & Benchmark Artifact Suite

This directory provides the exact data split manifest, raw experimental logs, preprocessing/training scripts for DPSA and all 9 benchmarked paradigms, pretrained checkpoint verification tools, and a zero-GPU table-reproduction verifier.

## 1. Zero-GPU One-Command Verification (All Main Tables & Splits)

Verify the exact `4,234 / 470` zero-homolog CATH domain split (`0` PDB4 overlap, `0` CATH H-superfamily overlap) and recompute every headline metric and 3-seed `Mean ± Std` directly from the committed raw JSON logs:

```bash
python3 benchmarks/reproduce_tables.py
```

## 2. Pretrained Protein Checkpoints

Seven pretrained protein checkpoints (`62 MB` compressed) are attached to the GitHub Release (`v2.0.0`):

- `ckpt_DPSA_ThermoDB_SqrtFlow_s42.pt` — Detailed-balance `DPSA-ThermoDB + Hellinger-SqrtFlow` (`mdCATH-4704`, `DB = 3.5e-18`, `2D-JSD = 0.00144`)
- `ckpt_DPSA_GNM_SqrtFlow_s42.pt` — Unconstrained `DPSA-GNM + Hellinger-SqrtFlow` (`mdCATH-4704`, `RMSD = 1.264 Å`, `W1 = 1.672 Å`)
- `ckpt_DPSA_ESM2_GNM_SqrtFlow_s42.pt` — Crystal `GNM + ESM-2 + Hellinger-SqrtFlow` (`mdCATH-4704`, `W1 = 1.634 Å`, `2D-JSD = 0.00140`)
- `ckpt_dpsa_seqonly_esm2_s42.pt` — Sequence-only `ESM-2 + DPSA-ThermoDB` (`mdCATH-4704`, zero crystal input)
- `ckpt_graph_dpsa_v3.pt` — Residue-level `Graph-DPSA-v3` semigroup
- `ckpt_se3_allatom_crossprot.pt` — `DPSA-SE(3)-AllAtom-CrossProt` (`SE(3) × T⁴`, full `atom14` heavy-atom 3D `.pdb` generator)
- `ckpt_seq_graph_dpsa_v4.pt` — Sequence-only per-residue `SeqGraph-DPSA-v4` (`ESM-2` tokens, zero crystal input, `MegaScale ΔΔG` fusion)

Download and verify exact detailed-balance and Chapman–Kolmogorov invariants locally (CPU or GPU):

```bash
curl -LO https://github.com/True-Litianyi/dpsa/releases/download/v2.0.0/dpsa_v200_protein_checkpoints.tar.gz
mkdir -p checkpoints && tar -xzf dpsa_v200_protein_checkpoints.tar.gz -C checkpoints/
python3 benchmarks/mdcath4704/eval_checkpoint.py --ckpt checkpoints/ckpt_DPSA_ThermoDB_SqrtFlow_s42.pt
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
- `results/*.json` — Committed raw JSON logs from every benchmark run (`mdCATH-4704` 9 paradigms, 3-seed matched-30k audit, `MC=1` vs `MC=32` AdaLN-DiT, `DPSA-ThermoDB-GMM`, `DPSA-GNM-GMM`, **v2.0 3-seed `Hellinger-SqrtSimplexFlow2D`**, ablations, scaling curves, `ESM-2` Meltome/MegaScale wet-lab transfer, `Graph-DPSA-v3`, `DPSA-SE(3)-CrossProt-3D`, **v2.0 `DPSA-SE(3)-AllAtom-CrossProt`**, **v2.0 `SeqGraph-DPSA-v4 + MegaScale ΔΔG`**, Chignolin 3-seed matched & 92-atom SC-Proj, and Polymer ETD-1 / Stress transfer).
- `mdcath4704/` — Complete preprocessing (`extract_mdcath_all.py`, `merge_mdcath_all.py`, `extract_mdcath_allatom.py`), 9-paradigm baseline training (`train_9paradigm_baselines.py`), strict matched-30k audit (`audit_matched30k.py`), `DPSA-ThermoDB-GMM` (`train_thermodb_gmm.py`), **v2.0 `train_frontier1_sqrtflow_3seeds.py`**, `ESM-2` wet-lab transfer (`run_esm2_wetlab.py`, `run_esm2_gnm_and_ddg.py`, `run_local_ddg_fusion.py`, **v2.0 `run_seq_graph_dpsa_v4_ddg.py`**), `Graph-DPSA-v3` (`train_graph_dpsa_rmsf.py`), and 3D SE(3) decoders (`train_se3_crossprot_3d.py`, `train_se3_crossprot_v2.py`, **v2.0 `train_se3_allatom_crossprot.py`**).
- `chignolin/` — 3-seed matched-budget Chignolin folding (`run_chignolin_3seed_matched.py`) and 92-heavy-atom internal-coordinate projection (`train_chignolin_allatom_ic.py`).
- `polymer/` — Polymer `ETD-1` vs `Euler` convergence and 11-OOD / 5-CoDesign stress transfer (`train_polymer_etd_stress.py`).
