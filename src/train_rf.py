# src/train_rf.py
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.preprocess import split_and_scale, FEATURES

def train_and_save(data_path="data/synthetic_accounts.csv",
                   model_path="models/rf_model.joblib",
                   scaler_path="models/scaler.joblib",
                   outputs_dir="outputs"):
    X_train, X_test, y_train, y_test, scaler = split_and_scale(data_path, scaler_path=scaler_path)
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
    rf.fit(X_train, y_train)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({'model': rf, 'scaler': scaler, 'features': FEATURES}, model_path)
    print("Saved RF model to:", model_path)

    # Evaluate
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:,1]
    report = classification_report(y_test, y_pred)
    print(report)
    os.makedirs(outputs_dir, exist_ok=True)
    with open(os.path.join(outputs_dir, "rf_classification_report.txt"), "w") as f:
        f.write(report)

    # ROC
    auc = roc_auc_score(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f'RF AUC={auc:.3f}')
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig(os.path.join(outputs_dir, "rf_roc.png"))
    plt.close()

    # Feature importance
    fi = rf.feature_importances_
    idx = np.argsort(fi)[::-1]
    features = np.array(FEATURES)
    plt.figure(figsize=(8,6))
    plt.barh(features[idx], fi[idx])
    plt.title("Feature Importances (RandomForest)")
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, "feature_importance.png"))
    plt.close()
    print("Saved outputs to:", outputs_dir)

if __name__ == "__main__":
    train_and_save()
