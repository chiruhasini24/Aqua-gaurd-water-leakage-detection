"""Train and evaluate the AquaGuard demonstration leakage classifier."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "water_leakage_synthetic.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
FEATURES = [
    "flow_rate_lpm",
    "pressure_bar",
    "previous_flow_rate_lpm",
    "usage_duration_min",
    "hour",
    "day_of_week",
]

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    data = pd.read_csv(DATA_PATH)
    X = data[FEATURES]
    y = data["leakage"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, target_names=["Normal", "Potential leakage"], output_dict=True
        ),
        "feature_importance": dict(
            sorted(
                zip(FEATURES, model.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )
        ),
        "dataset_rows": int(len(data)),
        "test_rows": int(len(y_test)),
        "note": "Metrics are from a synthetic demonstration dataset, not real pipeline measurements.",
    }

    joblib.dump({"model": model, "features": FEATURES}, MODEL_DIR / "leakage_model.joblib")
    (OUTPUT_DIR / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Training complete.")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}")
    print(f"Model saved to: {MODEL_DIR / 'leakage_model.joblib'}")
    print(f"Metrics saved to: {OUTPUT_DIR / 'evaluation_metrics.json'}")

if __name__ == "__main__":
    main()
