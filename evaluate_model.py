from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from qiskit_machine_learning.algorithms.classifiers import VQC
import matplotlib.pyplot as plt
import pickle

if __name__ == "__main__":
    print("--- STEP 3: Loading Saved Model and Test Data ---")

    # 1. Load the model using Qiskit's dill loader (matches train_and_save.py)
    vqc_model = VQC.from_dill('trained_vqc_model.pkl')

    # 2. Load the test arrays from test_data.pkl
    with open('test_data.pkl', 'rb') as f:
        test_data = pickle.load(f)

    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

    print("\n--- RUNNING ADVANCED TEST METRICS ---")

    # Generate predictions on the unseen test set
    y_pred = vqc_model.predict(X_test)
    y_prob = vqc_model.predict_proba(X_test)[:, 1] if hasattr(vqc_model, "predict_proba") else y_pred

    # Print Detailed Text Metrics (Precision, Recall, F1-Score)
    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred, target_names=['Healthy (0)', 'Tumor (1)']))

    # Compute Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\n--- CONFUSION MATRIX ---")
    print(cm)

    # Compute AUC Score
    try:
        auc_score = roc_auc_score(y_test, y_prob)
        print(f"\nROC-AUC Score: {auc_score:.4f}")
    except Exception as e:
        auc_score = 0.5
        print("\nROC-AUC could not be computed directly from discrete predictions:", e)

    # Plot and Save the ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'Quantum VQC (AUC = {auc_score:.2f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title('Receiver Operating Characteristic - Quantum VQC')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig('vqc_roc_curve.png')
    print("\nROC curve image saved as 'vqc_roc_curve.png' in your project directory.")
    plt.show()