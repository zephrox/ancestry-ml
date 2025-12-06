import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import LabelEncoder
import joblib

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

GENOTYPE_FILE = os.path.join(DATA_RAW_DIR, "genotypes_raw.csv")
LABELS_FILE = os.path.join(DATA_RAW_DIR, "labels_raw.csv")

TARGET_ANCESTRIES = ["AFR", "EUR", "EAS", "SAS", "AMR"]
VARIANCE_THRESHOLD = 0.01
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data():
    print(f"Loading genotypes from: {GENOTYPE_FILE}")
    X = pd.read_csv(GENOTYPE_FILE, index_col=0)

    print(f"Loading labels from: {LABELS_FILE}")
    y = pd.read_csv(LABELS_FILE)

    if not {"sample_id", "ancestry"}.issubset(y.columns):
        raise ValueError("labels_raw.csv must contain 'sample_id' and 'ancestry' columns")

    y = y.set_index("sample_id").loc[X.index]

    if TARGET_ANCESTRIES:
        mask = y["ancestry"].isin(TARGET_ANCESTRIES)
        X = X.loc[mask]
        y = y.loc[mask]

    print(f"Shape after ancestry filtering: X={X.shape}, y={y.shape}")
    return X, y["ancestry"]


def feature_selection(X):
    print("Performing variance-based feature selection...")
    selector = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    X_selected = selector.fit_transform(X)

    print(f"Original features: {X.shape[1]}, Selected: {X_selected.shape[1]}")

    selector_path = os.path.join(MODELS_DIR, "variance_selector.pkl")
    joblib.dump(selector, selector_path)
    print(f"Saved variance selector to: {selector_path}")

    return X_selected


def encode_labels(y):
    print("Encoding ancestry labels...")
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    le_path = os.path.join(MODELS_DIR, "label_encoder.pkl")
    joblib.dump(le, le_path)
    print(f"Saved label encoder to: {le_path}")

    return y_encoded


def main():
    X, y = load_data()
    X_selected = feature_selection(X)
    y_encoded = encode_labels(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_selected,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )

    np.save(os.path.join(DATA_PROCESSED_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(DATA_PROCESSED_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(DATA_PROCESSED_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(DATA_PROCESSED_DIR, "y_test.npy"), y_test)

    print("Saved processed data to data/processed/")


if __name__ == "__main__":
    main()
