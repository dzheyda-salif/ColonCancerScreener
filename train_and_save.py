import numpy as np
import os
import dill as pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from data_loader import load_raw_data
from quantum_model import build_and_train_vqc

if __name__ == "__main__":
    print("--- 1. LOADING RAW DATA ---")
    X, y = load_raw_data('GSE44076_series_matrix.txt')

    # SPLIT FIRST: Absolute isolation of test data to prevent data leakage
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n--- 2. APPLYING BIO-FILTER (TRAIN SET ONLY) ---")
    X_train_healthy = X_train_raw[y_train == 0]
    X_train_tumor = X_train_raw[y_train == 1]

    # Compute mean divergence strictly on training split
    mean_diff = np.abs(X_train_tumor.mean(axis=0) - X_train_healthy.mean(axis=0))
    top_genes = mean_diff.nlargest(500).index

    X_train_filtered = X_train_raw[top_genes]
    X_test_filtered = X_test_raw[top_genes]

    print("\n--- 3. QUANTUM SCALING & PCA (FITTED ON TRAIN ONLY) ---")
    # MinMaxScaler scaled to [-pi, pi] is ideal for quantum rotation encoding (ZZFeatureMap)
    scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_train_scaled = scaler.fit_transform(X_train_filtered)
    X_test_scaled = scaler.transform(X_test_filtered)

    n_qubits = 6
    pca = PCA(n_components=n_qubits)
    X_train_reduced = pca.fit_transform(X_train_scaled)
    X_test_reduced = pca.transform(X_test_scaled)

    print(f"Final quantum-ready shape for {n_qubits} qubits: {X_train_reduced.shape}")

    print("\n--- 4. TRAINING VQC MODEL ---")
    vqc_model = build_and_train_vqc(X_train_reduced, y_train, n_qubits=n_qubits)

    print("Saving trained VQC model using dill...")
    with open('trained_vqc_model.pkl', 'wb') as f:
        pickle.dump(vqc_model, f)
        f.flush()
        os.fsync(f.fileno())

    print("Saving shared test data...")
    with open('test_data.pkl', 'wb') as f:
        pickle.dump({"X_test": X_test_reduced, "y_test": y_test}, f)
        f.flush()
        os.fsync(f.fileno())

    print("\nVQC Training complete and clean test data saved successfully!")