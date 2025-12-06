import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


def load_processed_data():
    X_train = np.load(os.path.join(DATA_PROCESSED_DIR, "X_train.npy"))
    X_test = np.load(os.path.join(DATA_PROCESSED_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(DATA_PROCESSED_DIR, "y_train.npy"))
    y_test = np.load(os.path.join(DATA_PROCESSED_DIR, "y_test.npy"))
    print(f"Loaded X_train: {X_train.shape}, X_test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    models = {}

    log_reg = LogisticRegression(max_iter=200, n_jobs=-1)
    models["logistic_regression"] = log_reg

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    models["random_forest"] = rf

    best_model_name = None
    best_model = None
    best_acc = 0.0
    report_lines = []

    for name, model in models.items():
        print(f"\nTraining model: {name}")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, digits=4)

        report_lines.append(f"Model: {name}\nAccuracy: {acc:.4f}\n{report}\n")
        print(f"{name} accuracy: {acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_model = model

    best_model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    joblib.dump(best_model, best_model_path)
    print(f"\nBest model: {best_model_name} (accuracy={best_acc:.4f})")
    print(f"Saved best model to: {best_model_path}")

    results_path = os.path.join(REPORTS_DIR, "results.txt")
    with open(results_path, "w") as f:
        f.write("\n\n".join(report_lines))
    print(f"Saved results to: {results_path}")


def main():
    X_train, X_test, y_train, y_test = load_processed_data()
    train_and_evaluate_models(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
