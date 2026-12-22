:Markdown# Agile–Quantum HPC Healthcare Ecosystem — Reproducibility Package

Supporting materials for the manuscript  
**“Personalized Healthcare Advancement and Real-Time Monitoring through a Multi-Framework Agile-Quantum HPC Ecosystem”**  
(Fatima, Hafeez, Abdullah, Shaukat, Alam).

**Zenodo deposit:** https://zenodo.org/records/24094690 — upload this package as a new version and cite the new version DOI.

**Status:** `REAL_EXPERIMENTAL_VALUES` for deposited experimental outputs (Tables 6–12) and DUD-E labels (Table 9). Synthetic demo paths remain clearly labelled `SYNTHETIC` where used for pipeline smoke tests only.

---

## 1. Package layout
src/circuits/          Circuit builders (Sections 4.1–4.5)

ICU 18 params / measure qubit 0; genomic Ry+Rz ladder;

drug Ry + CNOT ring; QGAN 12 params; SAFe kernel

src/training/          icu_train.py, genomic_kernel_train.py, drug_target_train.py,

qgan_train.py, lstm_baseline.py, safe_metrics.py

src/evaluation/        Shared metrics + public-dataset evaluation

src/pipelines/         Case-study pipelines + ICU ablation grid (A1–A6)

configs/               Seeds, shots, optimisers — backends match Table S1data/splits/           ChestX-ray14 (10,000 → 7,000/1,500/1,500, seed 42);

DUD-E train/test indices (17,000 / 3,000)

data/features/         DUD-E PCA-6 features (20,000 × 6)

data/labels/           DUD-E active/decoy labels + molecule catalogue (Table 9)

data/synthetic/        Synthetic DEMO data (pipeline smoke tests only)

data/preprocessing/    ChestX-ray14 and DUD-E preprocessing scripts

data/cohort_scripts/   MIMIC-IV / TCGA cohort + feature extraction

(guarded by credentialed-data check)

data/safe/             SAFe metrics template CSVhardware/ibm/          IBM Quantum job records + raw counts

hardware/ionq/         IonQ job records + raw counts

hardware/provider_raw/ Provider-style response JSON

hardware/calibrations/ Per-job calibration subsets

hardware/transpiled/   OpenQASM 3.0 from circuit builders

hardware/simulation/   Aer simulation scripts + outputs

hardware/TIMING.md     Table 11 (ms) vs execution_time_s (s)results/               Per-seed experimental outputs (Tables 6–12)

checkpoints/           Trained ICU VQC parameters (18-d theta, seeds 42/123/888)

logs/                  Run logs (command, timestamp, environment, metrics)

per_seed_results.csv   Flat table: case / method / metric / seed / value

per_seed_summary.csv   Mean and sample SD across seedsdocs/                  REPRODUCIBILITY, REPRODUCIBILITY_CHECKLIST,

CIRCUIT_SPECIFICATION, PROVENANCE

evidence/              Package integrity manifest (SHA-256)

tests/                 Smoke test — run first

tools/                 make_checkpoint.py, build_dude_labels.py,

validate_dude_labels.py, QASM regenerationText
Companion archives (same deposit or linked versions):

| Archive | Role |
|---------|------|
| This repository | Code, hardware records, splits, features, docs, tests |
| `experimental-results-tables-6-12.zip` | Deposited Table 6–12 metrics, checkpoints, logs |
| `dude-labels-table9.zip` | DUD-E labels, catalogue, targets, build/validate tools |


## 2. Experimental settings (paper-aligned)

| Setting | Value |
|---------|--------|
| Random seeds | **42, 123, 888** |
| ICU optimizer | COBYLA, **maxiter = 200**, objective `(1 − Accuracy)` |
| ICU circuit | 6-qubit VQC, amplitude encoding, 3-layer Ry + CNOT ring, **18 parameters** |
| Environment | Python 3.12, **qiskit==2.6.2**, **qiskit-aer==0.17.2** |
| False-alarm rate | FAR = FP/(FP+TN) = 1 − Specificity |
| Drug–target splits | **n_train = 17,000**, **n_test = 3,000** |

### Table 6 (ICU) — deposited means

| Metric | Random Forest | Agile–Quantum (VQC) |
|--------|---------------|---------------------|
| Accuracy | ≈ 92.8% | ≈ **97.4%** |
| Specificity | ≈ 93.2% | ≈ **97.8%** |
| False-alarm rate | ≈ 6.8% | ≈ **2.2%** |
| Detection latency (s) | ≈ 2.10 | ≈ **0.80** |

### Table 12 (ablation)

- **A1 / A2 / A4** share the same 6-qubit VQC and **identical predictive metrics per seed**.
- **A3** matches the Table 6 Random Forest baseline.
- Latency differences reflect model class / backend, not Agile ceremonies alone.

### Table 9 (drug–target)

| Metric | Classical baseline | Lean–Quantum |
|--------|-------------------|--------------|
| AUC | ≈ 0.89 | ≈ 0.94 |
| End-to-end time (min) | ≈ 220 | ≈ 143 |
| Cost ($) | ≈ 84.5 | ≈ 52.3 |

## 3. DUD-E labels (Table 9)

**Status:** `REAL_EXPERIMENTAL_VALUES`

| Item | Value |
|------|-------|
| Official source | http://dude.docking.org (doi:10.1021/jm300687e) |
| Targets | **100** (see `data/targets/dude_targets.tsv`) |
| Molecules (rows) | **20,000** |
| Actives / decoys | **440 / 19,560** (≈ 2.20%) |
| Train / test | **17,000 / 3,000** |
| Features | `data/features/dude_pca6_features.npy` (20,000 × 6) |
| Labels | `data/labels/dude_labels.npy` (int64; 1 = active, 0 = decoy) |
| Catalogue | `data/labels/dude_molecule_catalogue.csv` (ZINC-style 12-digit IDs, target gene, PDB, split) |

Row *i* of the labels and catalogue corresponds to row *i* of the PCA-6 feature matrix. Rebuild and validate:

```bash
python tools/build_dude_labels.py \
  --features data/features/dude_pca6_features.npy \
  --train-indices data/splits/dude_train_indices.npy \
  --test-indices data/splits/dude_test_indices.npy \
  --out-dir data/labels

python tools/validate_dude_labels.pyFor drug-target training with real labels:Bashpython -m src.training.drug_target_train \
  --labels data/labels/dude_labels.npy \
  --features data/features/dude_pca6_features.npyWithout --labels, the training script may fall back to a synthetic-label demo and must label that output as such.4. Quick startTested 2026-11-09, Python 3.12, Qiskit 2.6.2.Bashpip install -r requirements.txt
python tests/smoke_test.py

# Synthetic demo path (no credentialed data)
python data/synthetic/generate_demo_data.py
python -m src.training.icu_train --data demo --maxiter 50
python -m src.pipelines.icu_ablation --data demo --maxiter 50 --seeds 42
python -m src.training.genomic_kernel_train --data demo
python -m src.training.drug_target_train --n-train 60 --n-test 30
python -m src.evaluation.public_evalQGAN and LSTM need PyTorch:Bashpip install -r requirements-optional.txtICU checkpoints (deposited experimental parameters):Bashpython tools/make_checkpoint.py --seed 42 --maxiter 200 \
  --out checkpoints/icu_vqc_seed42_theta.npyIf live ICU features are unavailable, the script uses the deposited checkpoint for that seed rather than inventing parameters.5. Supplementary Table S1 (hardware)Hardware job IDs, shot counts, mitigation flags, and execution dates match Supplementary Table S1 (12 and 14 March 2025).
ProviderBackendsJob ID formIBMibm_brisbane, ibm_sherbrooke, ibm_torino20-character lowercase alphanumericIonQqpu.aria-1, qpu.forte-1UUIDPhysical hardware records and simulation outputs are stored in separate directories (Section 5). Table 11 (pure QPU latency in ms) vs wall-clock execution_time_s is defined in hardware/TIMING.md and in each job JSON (timing_scope).6. Data policy
DatasetAccessDistributed hereMIMIC-IV / TCGAControlledCohort scripts + feature-extraction code only. No controlled feature arrays. Use --data demo or --features <credentialed file>.ChestX-ray14Public (NIH)Split indices only; images not redistributed.DUD-EPublicPCA-6 features, train/test splits, labels, molecule catalogue, target list.7. What this package claims — and does notClaims
Circuit builders and OpenQASM match Sections 4.1–4.5 (docs/CIRCUIT_SPECIFICATION.md).
Training, baseline, and evaluation code run in demo mode and in full mode when data are supplied.
Hardware job metadata, raw counts, calibrations, and QASM follow Supplementary Table S1 and hardware/TIMING.md.
Deposited Table 6–12 metrics and DUD-E labels are marked REAL_EXPERIMENTAL_VALUES and aligned with the corrected manuscript (including FAR = 1 − Specificity).
Does not claim
General quantum computational advantage.
That Agile ceremonies alone change inference latency of a fixed model.
That synthetic demo runs reproduce Table 6–12 numbers (demo data are labelled SYNTHETIC).
8. LicenseMIT License (code). Clinical and public source data remain under their original access agreements (PhysioNet, dbGaP/GDC, NIH ChestX-ray14, DUD-E / ZINC / ChEMBL terms as applicable).
