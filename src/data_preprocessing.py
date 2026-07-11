"""
Data loading + preprocessing for the gene expression dataset.
Handles the Kaggle "Gene expression cancer RNA-Seq" dataset (data.csv + labels.csv).
If those files are not found, generates a synthetic dataset so the pipeline
can still be tested end-to-end.
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)
N_FEATURES = 10  # number of PCA components -> also number of qubits used


def _load_real_dataset():
    data_path = os.path.join(DATA_DIR, "data.csv")
    labels_path = os.path.join(DATA_DIR, "labels.csv")

    if not (os.path.exists(data_path) and os.path.exists(labels_path)):
        return None, None

    X = pd.read_csv(data_path, index_col=0)
    y = pd.read_csv(labels_path, index_col=0)

    # labels file usually has one column, e.g. "Class"
    y = y.iloc[:, 0]
    return X.values, y.values


def _generate_synthetic_dataset(n_samples=400, n_genes=2000, n_classes=5, seed=42):
    """Fallback synthetic gene-expression-like dataset for pipeline testing."""
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_genes))
    y = rng.integers(0, n_classes, size=n_samples)

    # inject class-dependent signal into a handful of genes so the model
    # actually has something learnable
    for c in range(n_classes):
        idx = y == c
        signal_genes = rng.choice(n_genes, size=20, replace=False)
        X[np.ix_(idx, signal_genes)] += (c + 1) * 1.5

    labels = np.array([f"CLASS_{c}" for c in y])
    return X, labels


def load_and_prepare_data(test_size=0.2, seed=42):
    X, y = _load_real_dataset()
    used_synthetic = False

    if X is None:
        print("[INFO] data/data.csv or data/labels.csv not found.")
        print("[INFO] Generating a synthetic dataset instead (for pipeline testing).")
        X, y = _generate_synthetic_dataset()
        used_synthetic = True
    else:
        print(f"[INFO] Loaded real dataset: {X.shape[0]} samples, {X.shape[1]} genes.")

    # Encode string labels -> integers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Standardize before PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Reduce to N_FEATURES components (quantum circuits need small feature counts)
    pca = PCA(n_components=N_FEATURES, random_state=seed)
    X_reduced = pca.fit_transform(X_scaled)

    # Scale to [0, pi] for quantum angle encoding
    minmax = MinMaxScaler(feature_range=(0, np.pi))
    X_quantum_ready = minmax.fit_transform(X_reduced)

    X_train, X_test, y_train, y_test = train_test_split(
        X_quantum_ready, y_encoded, test_size=test_size, random_state=seed, stratify=y_encoded
    )

    print(f"[INFO] Features reduced to {N_FEATURES} components via PCA "
          f"(explained variance: {pca.explained_variance_ratio_.sum():.2%})")
    print(f"[INFO] Classes: {list(le.classes_)}")
    print(f"[INFO] Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    # Save preprocessing artifacts so predict.py can transform new samples later
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(pca, os.path.join(MODELS_DIR, "pca.pkl"))
    joblib.dump(minmax, os.path.join(MODELS_DIR, "minmax.pkl"))
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "class_names": le.classes_,
        "pca": pca,
        "used_synthetic": used_synthetic,
    }


if __name__ == "__main__":
    load_and_prepare_data()
