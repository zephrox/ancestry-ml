import os
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
FIG_DIR = os.path.join(REPORTS_DIR, "figures")

os.makedirs(FIG_DIR, exist_ok=True)


def load_data_and_model():
    X_train = np.load(os.path.join(DATA_PROCESSED_DIR, "X_train.npy"))
    X_test = np.load(os.path.join(DATA_PROCESSED_DIR, "X_test.npy"))

    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    label_encoder_path = os.path.join(MODELS_DIR, "label_encoder.pkl")

    model = joblib.load(model_path)
    label_encoder = joblib.load(label_encoder_path)

    print(f"Loaded model from: {model_path}")
    print(f"Loaded label encoder from: {label_encoder_path}")

    return X_train, X_test, model, label_encoder


def explain_model(X_train, X_test, model, label_encoder):
    print("Building SHAP explainer...")
    try:
        explainer = shap.TreeExplainer(model)
        explainer_type = "tree"
    except Exception:
        explainer = shap.KernelExplainer(model.predict_proba, shap.sample(X_train, 200))
        explainer_type = "kernel"

    print(f"Using SHAP explainer type: {explainer_type}")

    X_sample = shap.sample(X_test, 300)
    print(f"Computing SHAP values on sample of shape: {X_sample.shape}")

    shap_values = explainer.shap_values(X_sample)

    if isinstance(shap_values, list):
        mean_abs = np.mean([np.mean(np.abs(sv), axis=0) for sv in shap_values], axis=0)
    else:
        mean_abs = np.mean(np.abs(shap_values), axis=0)

    ranked_indices = np.argsort(mean_abs)[::-1]
    top_k = 20
    top_indices = ranked_indices[:top_k]
    top_importances = mean_abs[top_indices]

    feat_imp_path = os.path.join(REPORTS_DIR, "top_feature_importances.txt")
    with open(feat_imp_path, "w") as f:
        for rank, (idx, imp) in enumerate(zip(top_indices, top_importances), start=1):
            f.write(f"Rank {rank}: Feature {idx} | Importance: {imp:.6f}\n")
    print(f"Saved top feature importances to: {feat_imp_path}")

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_sample,
        show=False,
        plot_type="bar",
        max_display=20,
    )
    fig_path = os.path.join(FIG_DIR, "shap_summary_bar.png")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved SHAP summary plot to: {fig_path}")


def main():
    X_train, X_test, model, label_encoder = load_data_and_model()
    explain_model(X_train, X_test, model, label_encoder)


if __name__ == "__main__":
    shap.initjs()
    main()
