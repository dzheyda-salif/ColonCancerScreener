import numpy as np
from qiskit.circuit.library import ZZFeatureMap, EfficientSU2
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit_algorithms.optimizers import COBYLA


def build_and_train_vqc(X_train, y_train, n_qubits=6):
    # Set a seed to stabilize random parameter initialization and avoid bad local traps
    np.random.seed(42)

    print(f"Initializing VQC with {n_qubits} qubits...")

    # ZZFeatureMap encodes classical data into quantum rotation gates
    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=2, entanglement='full')

    # EfficientSU2 ansatz optimized with a balanced depth (reps=2) to avoid barren plateaus
    ansatz = EfficientSU2(num_qubits=n_qubits, reps=2, entanglement='full')

    # COBYLA optimizer with increased maxiter to allow better convergence
    optimizer = COBYLA(maxiter=300)

    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer
    )

    print("Training enhanced Quantum VQC model (this will take a couple of minutes)...")
    vqc.fit(X_train, y_train)
    print("VQC training complete!")

    return vqc