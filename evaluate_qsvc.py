from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import pickle

if __name__ == "__main__":
    print("--- LOADING QSVC MODEL AND TEST DATA ---")
    with open('trained_qsvc_model.pkl', 'rb') as f:
        qsvc_model = pickle.load(f)

    with open('test_data.pkl', 'rb') as f:
        test_data = pickle.load(f)
    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

    print("\n--- RUNNING QSVC TEST METRICS ---")
    y_pred = qsvc_model.predict(X_test)

    # Use decision_function for QSVC margin distances if predict_proba isn't calibrated
    if hasattr(qsvc_model, "predict_proba"):
        y_prob = qsvc_model.predict_proba(X_test)[:, 1]
    else:
        y_prob = qsvc_model.decision_function(X_test)

    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred, target_names=['Healthy (0)', 'Tumor (1)'], zero_division=0))

    print("\n--- CONFUSION MATRIX ---")
    print(confusion_matrix(y_test, y_pred))

    try:
        auc_score = roc_auc_score(y_test, y_prob)
        print(f"\nROC-AUC Score: {auc_score:.4f}")
    except Exception as e:
        auc_score = 0.5
        print("\nROC-AUC could not be computed:", e)

    # Plot and Save ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color='purple', lw=2, label=f'Quantum QSVC (AUC = {auc_score:.2f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic - Quantum QSVC')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig('qsvc_roc_curve.png')
    print("\nROC curve saved as 'qsvc_roc_curve.png'.")
    plt.show()