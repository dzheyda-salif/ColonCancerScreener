from sklearn.model_selection import train_test_split
from data_loader import load_and_preprocess_data
from quantum_qsvc_model import build_and_train_qsvc
import pickle
import os

if __name__ == "__main__":
    print("--- STEP 1: Loading and Preprocessing Data ---")
    n_qubits = 6
    X, y = load_and_preprocess_data('GSE44076_series_matrix.txt', n_qubits=n_qubits)

    # Same exact train/test split to keep it a fair comparison
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n--- STEP 2: Training Quantum QSVC Model ---")
    qsvc_model = build_and_train_qsvc(X_train, y_train, n_qubits=n_qubits)

    # Save the QSVC model separately using pickle (QSVC handles standard pickle fine!)
    print("Saving trained QSVC model...")
    with open('trained_qsvc_model.pkl', 'wb') as f:
        pickle.dump(qsvc_model, f)
        f.flush()
        os.fsync(f.fileno())

    print("\nQSVC Training complete! Saved to 'trained_qsvc_model.pkl'.")