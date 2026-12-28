# DPSA Reproducibility & Benchmark Artifact Suite (`v5.0.0`)

This directory provides the exact data split manifests, leakage audit tools, raw experimental JSON logs, sanitized preprocessing/training/evaluation scripts, SHA256 checksums (`SHA256SUMS.txt`), and a **3-Level Independent Reproducibility Pipeline** for **`DPSA-OmniProt-v5.0`** (`77.98M` pure-physics, `0` frozen ESM-2, `300–450 K`) as well as `v4.1 / v4.0 / v3.0 / v1.0` protein and polymer benchmarks.

---

## 3-Level Independent Reproduction Architecture

| Level | Scope | Hardware Needed | Approx. Runtime | Command Entrypoint |
|---|---|---|---:|---|
| **Level 1** | Recompute all `v1.0–v5.0` headline metrics, programmatic 13-metric win/loss counts (`v5.0`: `9/13` vs. full `650M ESMFlow`, `12/13` vs. `v4.0`), 95% paired bootstrap CIs, Holm–Bonferroni tests, failure cases, and offline `v5.0` (`1,112 / 39 / 82 / 969 / 151`) & `v4.0` split disjointness + 6-mer leakage audits | CPU only | `< 5 s` | `python3 benchmarks/reproduce_tables.py`<br>`python3 benchmarks/atlas300k/verify_v50_leakage.py`<br>`python3 benchmarks/atlas300k/verify_v40_leakage.py` |
| **Level 2** | Download published **`DPSA-OmniProt-v5.0`** pure-physics checkpoint (`ckpt_dpsa_v50_omniprot_purephys.pt`, `298 MB`, **zero ESM-2 dependency!**), verify SHA256, `77,976,920` trainable / `0` frozen params, `fp64` SE(3) equivariance (`<1e-9`), regenerate `20,500` CHARMM-ordered ATLAS-82 `.pdb` models, and score with pinned unmodified `bjing2016/alphaflow` | 1× GPU (e.g. H100 / A100 / 4090) | `~27 min` (1× H100) | `python3 benchmarks/atlas300k/eval_v50_checkpoint.py` |
| **Level 3** | Stream raw official ATLAS 300 K & full-length 5-T `mdCATH` trajectories from public archives, run leakage filtering, retrain `DPSA-OmniProt-v5.0` Stage 1 (`35.52M`) + Stage 2 (`42.46M`) from scratch, and evaluate both ATLAS-82 and zero-homolog `mdCATH` `320–450 K` | 1–2× H100 (80 GB) | `~5 h` total | `download_and_extract_atlas.py`<br>`stream_mdcath_v50_full.py`<br>`train_v50_omniprot.py` |

---

## Level 1: Zero-GPU Independent Verification (Tables, Win/Loss, Stats & Leakage)

```bash
# 1. Verify all split manifests, exact win/loss tallies (10/13 vs ESMFlow-Dist, 13/13 vs v3.0),
#    v1.0-v4.1 tables, causal ablations, and empirical CK/calibration JSON assertions:
python3 benchmarks/reproduce_tables.py

# 2. Verify zero detected overlap across 1,112 ATLAS train, 39 ATLAS val, 82 ATLAS test,
#    514 mdCATH joint domains (including all 514 sequences against 6-mer overlap <= 15%), and 470 mdCATH unseen:
python3 benchmarks/atlas300k/verify_v40_leakage.py

# 3. Recompute B=10,000 paired bootstrap 95% CIs, Holm-Bonferroni Wilcoxon tests, failure cases,
#    and 3-seed mdCATH statistical checks:
python3 benchmarks/atlas300k/stats_audit_v40.py

# 4. Verify local manifest & JSON SHA256 checksums:
shasum -a 256 -c benchmarks/SHA256SUMS.txt --ignore-missing
```

---

## Level 2: Single-GPU Reproduction from Published Pretrained Checkpoints

### Published Checkpoints & SHA256 Verification

- **Unified Pure-Physics `DPSA-OmniProt-v5.0` (`77.98M` trainable, `0` frozen ESM-2, `300–450 K`, `298 MB`)**:
  - Asset: [`ckpt_dpsa_v50_omniprot_purephys.pt`](https://github.com/True-Litianyi/dpsa/releases/download/v5.0.0/ckpt_dpsa_v50_omniprot_purephys.pt)
  - SHA256: `083ef9fb719e0dd99631145bccc21a768e14b84be105a0006b3a1aa67c22fcfd`
- **ATLAS 300 K `DPSA-ATLAS-Large v4.0` (`49.22M` trainable + `148.90M` frozen ESM-2, `188 MB`)**:
  - Asset: [`ckpt_dpsa_v40_atlas_large_49m.pt`](https://github.com/True-Litianyi/dpsa/releases/download/v4.0.0/ckpt_dpsa_v40_atlas_large_49m.pt)
  - SHA256: `d2936781cad75d183c53546090442302616e82fac78c2c5c1298750473ab5f66`
- **`mdCATH-4704` & `v3.0.0` Protein Checkpoints (`6` checkpoints, `~82 MB` compressed)**:
  - Asset: [`dpsa_v300_protein_checkpoints.tar.gz`](https://github.com/True-Litianyi/dpsa/releases/download/v3.0.0/dpsa_v300_protein_checkpoints.tar.gz)
  - Includes `ckpt_DPSA_ThermoDB_CholFlow_s42.pt`, `ckpt_DPSA_GNM_CholFlow_s42.pt`, `ckpt_DPSA_ESM2_GNM_CholFlow_s42.pt`, `ckpt_se3_allatom_1k_v3.pt`, `ckpt_seq_graph_dpsa_v4_1k.pt`, and `ckpt_dpsa_atlas_300k.pt`.

### Pinned Official AlphaFlow Evaluation Environment

All ATLAS 300 K metrics are computed using the unmodified official `bjing2016/alphaflow` evaluation repository pinned to:
- Repository: `https://github.com/bjing2016/alphaflow`
- Pinned commit: **`0408d7c89dac444a43a9089d7427ce470b0a5e67`**
- `SHA256(scripts/analyze_ensembles.py)`: `379b0631956a3816d5c6b0b425b4e7d1100cab3df5ae63d5fc49e894162e18ae`
- `SHA256(scripts/print_analysis.py)`: `bf046f025ef46fdf70aad0eac471f75836b6e0967bb738e6d3914a973e3ab72f`
- Reference Python environment: Python `3.9–3.11`, `torch>=2.1`, `numpy>=1.24`, `scipy>=1.10`, `mdtraj>=1.10`, `biopython`, `openmm>=8.1` (for optional AMBER14SB+GBn2 audit).

### One-Command Level-2 Execution

```bash
# Step 1: Download v4.0 checkpoint and run instant SHA256 + parameter + fp64 SE(3) verification (~5s)
mkdir -p checkpoints
curl -L -o checkpoints/ckpt_dpsa_v40_atlas_large_49m.pt \
  https://github.com/True-Litianyi/dpsa/releases/download/v4.0.0/ckpt_dpsa_v40_atlas_large_49m.pt
python3 benchmarks/atlas300k/eval_v40_checkpoint.py \
  --ckpt checkpoints/ckpt_dpsa_v40_atlas_large_49m.pt \
  --verify-only

# Step 2: Clone pinned official bjing2016/alphaflow evaluator
git clone https://github.com/bjing2016/alphaflow external/alphaflow
git -C external/alphaflow checkout 0408d7c89dac444a43a9089d7427ce470b0a5e67

# Step 3: Download & extract the 82 ATLAS test proteins, then run full Level-2 generation + official scoring
python3 benchmarks/atlas300k/download_and_extract_atlas.py \
  --mode download --split-csv benchmarks/splits/atlas_test_82.csv --raw-dir ./data/atlas_test_zips
python3 benchmarks/atlas300k/download_and_extract_atlas.py \
  --mode train_zips --raw-dir ./data/atlas_test_zips --out-dir ./data/atlas_test_npz --workers 12
python3 benchmarks/atlas300k/eval_v40_checkpoint.py \
  --ckpt checkpoints/ckpt_dpsa_v40_atlas_large_49m.pt \
  --atlas-test-npz ./data/atlas_test_npz \
  --esm-cache ./data/atlas_esm2_cache \
  --ref-pdb-dir ./data/atlas_test_ref_pdbs \
  --pdb-out-dir ./outputs/dpsa_v40_pdbs \
  --alphaflow-repo ./external/alphaflow \
  --atlas-raw-dir ./data/atlas_test_raw
```

To verify the `mdCATH-4704` detailed-balance and Chapman–Kolmogorov invariants locally:

```bash
curl -LO https://github.com/True-Litianyi/dpsa/releases/download/v3.0.0/dpsa_v300_protein_checkpoints.tar.gz
tar -xzf dpsa_v300_protein_checkpoints.tar.gz -C checkpoints/
python3 benchmarks/mdcath4704/eval_checkpoint.py --ckpt checkpoints/ckpt_DPSA_ThermoDB_CholFlow_s42.pt
```

---

## Level 3: Full From-Scratch Data Preprocessing, Training & Causal Ablations

```bash
export DPSA_DATA_ROOT=./data

# 1. Download & extract all 1,112 ATLAS train + 39 ATLAS val proteins from official ATLAS database
python3 benchmarks/atlas300k/download_and_extract_atlas.py \
  --mode download --split-csv benchmarks/splits/atlas_v40_train_1112.csv --raw-dir "$DPSA_DATA_ROOT/atlas_train_zips"
python3 benchmarks/atlas300k/download_and_extract_atlas.py \
  --mode download --split-csv benchmarks/splits/atlas_v40_val_39.csv --raw-dir "$DPSA_DATA_ROOT/atlas_train_zips"
python3 benchmarks/atlas300k/download_and_extract_atlas.py \
  --mode train_zips --raw-dir "$DPSA_DATA_ROOT/atlas_train_zips" --out-dir "$DPSA_DATA_ROOT/dpsa_v30/atlas_train_npz" --workers 16

# 2. Build leak-checked 514-domain mdCATH multi-temperature (320-379 K) joint-pretraining NPZ set
python3 benchmarks/atlas300k/build_mdcath_joint_dataset.py \
  --mdcath-cache "$DPSA_DATA_ROOT/dpsa_v30/mdcath_1k_cache" \
  --atlas-splits benchmarks/splits \
  --atlas-train-npz "$DPSA_DATA_ROOT/dpsa_v30/atlas_train_npz" \
  --atlas-test-npz "$DPSA_DATA_ROOT/dpsa_v30/atlas_test_npz" \
  --out-dir "$DPSA_DATA_ROOT/dpsa_v40/mdcath_joint_npz"

# 3. Retrain full DPSA-ATLAS-Large v4.0 (49.22M trainable params, seed=42; supports 1x or 2x GPU DDP)
#    Stage 1 (23.62M): 28 joint epochs + 14 ATLAS 300K fine-tuning epochs (AdamW, lr=2.5e-4 -> 6e-5, wd=8e-3, EMA)
python3 benchmarks/atlas300k/train_v40_dpsa_atlas_large.py \
  --phase s1 --seed 42 --s1-joint-epochs 28 --s1-ft-epochs 14 --mdcath-temps 0,1,2
#    Stage 2 (25.60M): 22k joint + 16k ATLAS fine-tuning steps (torchrun 2x GPU DDP or single GPU)
torchrun --nproc_per_node=2 benchmarks/atlas300k/train_v40_dpsa_atlas_large.py \
  --phase s2 --seed 42 --s2-joint-steps 22000 --s2-ft-steps 16000 --mdcath-temps 0,1,2

# 4. Run strictly controlled 7-way causal architecture ablation suite (matched budget, seed=42)
for V in full_dpsa_no_mdcath no_semigroup_direct_mlp no_metzler_unconstrained \
         no_physics_priors no_esm2_physics_only matched_neural_ode; do
  python3 benchmarks/atlas300k/run_v41_causal_ablations.py --variant "$V" --epochs 18 --seed 42
done

# 5. Run empirical MD Chapman-Kolmogorov & 3-replicate uncertainty calibration audit
python3 benchmarks/atlas300k/empirical_ck_calibration_audit.py \
  --ckpt checkpoints/ckpt_dpsa_v40_atlas_large_49m.pt
```

---

## Public External Datasets & Third-Party Licenses

| Resource | Public Source | License / Citation |
|---|---|---|
| **ATLAS 300 K MD** | [ATLAS MD Database](https://www.dcmb.med.umich.edu/atlas/) / [bjing2016/alphaflow](https://github.com/bjing2016/alphaflow) | CC-BY 4.0 / MIT; Vander Meersche et al., *NAR* 2024; Jing et al., *ICML* 2024 |
| **mdCATH-4704** | [mdCATH on HuggingFace](https://huggingface.co/datasets/compsciencelab/mdCATH) | CC-BY 4.0; Mirarchi et al., *Sci. Data* 2024 |
| **ESM-2 (`esm2_t30_150M_UR50D`)** | [Meta FAIR ESM](https://huggingface.co/facebook/esm2_t30_150M_UR50D) | MIT; Lin et al., *Science* 2023 (`148,897,421` frozen parameters) |
| **Chignolin (CLN025)** | [Zenodo 10035702](https://zenodo.org/records/10035702) | CC-BY 4.0; Klein et al., *NeurIPS* 2023; Lindorff-Larsen et al., *Science* 2011 |
| **Meltome Atlas ($T_m$)** | [Meltome Atlas](https://meltomeatlas.proteomics.wzw.tum.de/) | Jarzab et al., *Nat. Methods* 2020 |
| **MegaScale ($\Delta G / \Delta\Delta G$)** | [Zenodo 7992926](https://zenodo.org/records/7992926) | CC-BY 4.0; Tsuboyama et al., *Nature* 2023 |
| **OpenMM 8.6 / PYGAMD v1.5.1** | [openmm.org](https://openmm.org) / [PYGAMD](https://github.com/youliangzhu/pygamd-v1) | MIT / LGPL / GPL-3.0 (used purely as external ground-truth / audit engines) |

---

## Directory Inventory

- `SHA256SUMS.txt` — Cryptographic SHA256 checksums for released checkpoints, split manifests, and headline result JSONs.
- `splits/` — Exact immutable manifests: `atlas_v40_train_1112.csv`, `atlas_v40_val_39.csv`, `atlas_test_82.csv`, `mdcath_v40_joint_514.json` (with 514 sequences), and `mdcath4704_split_4234_470.json` (`4,234 / 470` zero-homolog CATH split).
- `results/*.json` — Raw committed JSON logs covering every `v0.8–v4.1` benchmark, including `v40_atlas_82prot_scaling_49m.json`, `v41_stats_failure_audit.json`, `v41_empirical_ck_calibration.json`, and `v41_causal_ablations_atlas82.json`.
- `atlas300k/` — `download_and_extract_atlas.py`, `build_mdcath_joint_dataset.py`, `verify_v40_leakage.py`, `train_dpsa_atlas_300k.py`, `train_v40_dpsa_atlas_large.py`, `eval_v40_checkpoint.py`, `run_v41_causal_ablations.py`, `stats_audit_v40.py`, `empirical_ck_calibration_audit.py`, and `plot_v40_atlas_scaling.py`.
- `mdcath4704/`, `chignolin/`, `polymer/` — Complete sanitized preprocessing, 9-paradigm baseline training, OpenMM audit, and evaluation scripts for all earlier benchmarks.
