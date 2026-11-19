# Quantum Simulation in Medical Sciences for Early Cancer Detection

This repository contains the codebase and experimental evaluation for our university coursework project on **Quantum Simulation in Medical Sciences for Early Cancer Detection**. The project bridges medical oncology, quantum computing theory, and applied machine learning by examining how quantum-enhanced methods can support early biomarker-based cancer screening.

Early cancer detection remains a major clinical challenge because subtle molecular and gene-expression changes are often difficult to separate in high-dimensional biological data. While quantum simulation holds long-term promise for modeling molecular systems, protein folding, and cancer-related biomarkers beyond classical limits, near-term quantum devices still face hardware noise, limited qubit counts, and optimization constraints. To test these ideas in practice, we evaluate both classical and quantum classifiers on the **GSE44076** colorectal cancer gene expression dataset (`GSE44076_series_matrix.txt`)[cite: 2, 10].

## Experimental Workflow & Architecture

To keep the comparison fair across models, all preprocessing steps are fitted exclusively on the `80%` training split before transforming the `20%` held-out test set. After loading the expression matrix via `data_loader.py`[cite: 10], the pipeline selects the top 500 genes with the largest mean expression divergence between healthy (`0`) and tumor (`1`) samples, scales the features to $[-\pi, \pi]$ for quantum angle encoding, and applies Principal Component Analysis (`PCA`) to compress the representation down to 6 features matching our 6-qubit circuits.

Using this shared representation, the repository benchmarks three classification approaches:
- **Classical Baseline (`classical_model.py`):** A Random Forest classifier that establishes a classical reference point and outputs `classical_roc_curve.png`[cite: 10].
- **Variational Quantum Classifier (`quantum_model.py`, `train_and_save.py`, `evaluate_model.py`):** A parameterized quantum circuit built with `ZZFeatureMap`, `EfficientSU2`, and the `COBYLA` optimizer, saving model artifacts locally and generating `vqc_roc_curve.png`[cite: 10].
- **Quantum Support Vector Classifier (`quantum_qsvc_model.py`, `train_and_save_qsvc.py`, `evaluate_qsvc.py`):** A kernel-based quantum classifier evaluated on the same held-out test split[cite: 10].

## Results & Discussion

| Model | Approach | Test ROC-AUC | Observations |
| :--- | :--- | :---: | :--- |
| **Random Forest** | Classical ensemble baseline | **1.00** | Cleanly separates the PCA-reduced gene expression features |
| **VQC** | Variational circuit (`6 qubits`) | **0.53 – 0.56** *(up to 0.69)* | Performance fluctuates with random parameter initialization and optimizer convergence |
| **QSVC** | Quantum kernel SVM (`6 qubits`) | *Pending* | Generated upon running `train_and_save_qsvc.py` and `evaluate_qsvc.py`[cite: 10] |

The contrast between the classical baseline (`1.00` ROC-AUC) and the variational quantum circuit (`0.50–0.69` across runs) highlights the current reality of near-term quantum machine learning: while quantum feature maps can encode complex correlations, variational training on small qubit counts remains sensitive to initialization and barren-plateau-like optimization behavior.

## Running the Project

Ensure `GSE44076_series_matrix.txt` is placed in the root project directory (excluded from version control via `.gitignore`)[cite: 2, 10], then run the scripts sequentially from your terminal:

```bash
# 1. Run the classical Random Forest baseline and save classical_roc_curve.png
python classical_model.py

# 2. Train and evaluate the Variational Quantum Classifier (saves vqc_roc_curve.png)
python train_and_save.py
python evaluate_model.py

# 3. Train and evaluate the Quantum Support Vector Classifier
python train_and_save_qsvc.py
python evaluate_qsvc.py
