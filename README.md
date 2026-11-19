# Quantum Simulation in Medical Sciences for Early Cancer Detection

A machine learning pipeline comparing classical and quantum classification on the **GSE44076** colorectal cancer gene expression dataset.

## Pipeline Overview
All preprocessing and feature selection steps are fit on the training split before evaluating on held-out test data:
1. **Train/Test Split (`80/20`):** Splits the dataset (`train_test_split`) so test samples stay separate during preprocessing and evaluation.
2. **Gene Filtering:** Selects the top 500 genes by absolute mean difference between Healthy (`0`) and Tumor (`1`) samples on the training set.
3. **Scaling & PCA:** Scales features to $[-\pi, \pi]$ (`MinMaxScaler`) for quantum rotation gates and applies `PCA` to match the qubit count (6 components / 6 qubits).
4. **Model Training & Evaluation:** Compares a classical baseline against quantum variational and kernel-based models.

## Benchmark Results
> *Variational quantum circuit (VQC) results vary across runs due to random weight initialization and optimizer behavior (observed AUCs roughly between `0.50` and `0.69`), which is typical for near-term quantum simulations.*

| Model Type | Algorithm / Architecture | Test ROC-AUC | Notes |
| :--- | :--- | :---: | :--- |
| **Classical Baseline** | Random Forest (`classical_model.py`) | **1.00** | Strong performance on the PCA-reduced features |
| **Quantum Model 1** | VQC (`ZZFeatureMap` + `EfficientSU2` + `COBYLA`) | **0.53 – 0.56** *(up to 0.69 observed)* | Varies across runs depending on optimization path |
| **Quantum Model 2** | QSVC (`quantum_qsvc_model.py`) | *Pending* | Run `train_and_save_qsvc.py` and `evaluate_qsvc.py` to log final score |

## Visualizations
- Classical ROC curve: `classical_roc_curve.png`
- Quantum VQC ROC curve: `vqc_roc_curve.png`

## Repository Contents
- `data_loader.py` — Loads and prepares `GSE44076_series_matrix.txt`
- `classical_model.py` — Classical baseline model and ROC curve generation
- `quantum_model.py` — Builds and trains the VQC model
- `train_and_save.py` — Runs VQC training and saves the model and test split artifacts
- `evaluate_model.py` — Evaluates the saved VQC model and saves `vqc_roc_curve.png`
- `quantum_qsvc_model.py` — Quantum Support Vector Classifier (QSVC) model definition
- `train_and_save_qsvc.py` — Trains and saves the QSVC model
- `evaluate_qsvc.py` — Evaluates the saved QSVC model

## How to Run
1. Place `GSE44076_series_matrix.txt` in the project folder (ignored by Git via `.gitignore`).
2. Run the classical baseline:
   ```bash
   python classical_model.py
