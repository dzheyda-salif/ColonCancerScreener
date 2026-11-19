import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import dill as pickle

from data_loader import load_raw_data

if __name__ == "__main__":
    print("--- 1. LOADING RAW DATA ---")
    X, y = load_raw_data('GSE44076_series_matrix.txt')

    # SPLIT FIRST: Keep test set completely isolated
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n--- 2. APPLYING BIO-FILTER (TRAIN SET ONLY) ---")
    # Compute mean divergence strictly on training healthy vs tumor subsets
    X_train_healthy = X_train_raw[y_train == 0]
    X_train_tumor = X_train_raw[y_train == 1]

    mean_diff = np.abs(X_train_tumor.mean(axis=0) - X_train_healthy.mean(axis=0))
    top_genes = mean_diff.nlargest(500).index

    # Filter both train and test using the TRAINING-derived gene list
    X_train_filtered = X_train_raw[top_genes]
    X_test_filtered = X_test_raw[top_genes]

    print("\n--- 3. SCALING & PCA (FITTED ON TRAIN ONLY) ---")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_filtered)
    X_test_scaled = scaler.transform(X_test_filtered)  # Transform test using train params

    n_components = 6
    pca = PCA(n_components=n_components)
    X_train_reduced = pca.fit_transform(X_train_scaled)
    X_test_reduced = pca.transform(X_test_scaled)  # Transform test using train PCA

    print(f"Final leakage-free reduced shape: {X_train_reduced.shape}")

    print("\n--- 4. TRAINING CLASSICAL RANDOM FOREST ---")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_reduced, y_train)

    print("\n--- 5. EVALUATING ON UNSEEN TEST DATA ---")
    y_pred = clf.predict(X_test_reduced)
    y_prob = clf.predict_proba(X_test_reduced)[:, 1]

    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred, target_names=['Healthy (0)', 'Tumor (1)']))

    print("\n--- CONFUSION MATRIX ---")
    print(confusion_matrix(y_test, y_pred))

    auc_score = roc_auc_score(y_test, y_prob)
    print(f"\nRigorous Classical ROC-AUC Score: {auc_score:.4f}")

    # Plot and Save ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color='green', lw=2, label=f'Rigorous RF (AUC = {auc_score:.2f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic - Rigorous Classical Baseline')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig('classical_roc_curve.png')
    plt.show()