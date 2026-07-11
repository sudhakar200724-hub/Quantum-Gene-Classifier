"""
Test a single sample against the trained Classical and Quantum models.

Usage:
    python src/predict.py sample_5
    python src/predict.py sample_120
    python src/predict.py --random        (picks a random sample from the dataset)

Requires: python src/main.py must have been run at least once already
(it saves the trained models + preprocessing artifacts into the models/ folder).
"""

import os
import sys
import random
import numpy as np
import pandas as pd
import joblib
import torch

from quantum_model import HybridQuantumClassifier

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_artifacts():
    required = ["scaler.pkl", "pca.pkl", "minmax.pkl", "label_encoder.pkl",
                "classical_model.pkl", "quantum_model.pt"]
    missing = [f for f in required if not os.path.exists(os.path.join(MODELS_DIR, f))]
    if missing:
        print("[ERROR] Missing saved model files:", missing)
        print("[ERROR] Run 'python src/main.py' first to train and save the models.")
        sys.exit(1)

    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    pca = joblib.load(os.path.join(MODELS_DIR, "pca.pkl"))
    minmax = joblib.load(os.path.join(MODELS_DIR, "minmax.pkl"))
    le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    classical_model = joblib.load(os.path.join(MODELS_DIR, "classical_model.pkl"))

    checkpoint = torch.load(os.path.join(MODELS_DIR, "quantum_model.pt"), weights_only=False)
    quantum_model = HybridQuantumClassifier(checkpoint["n_classes"])
    quantum_model.load_state_dict(checkpoint["state_dict"])
    quantum_model.eval()

    return scaler, pca, minmax, le, classical_model, quantum_model


def get_sample(sample_id=None):
    data_path = os.path.join(DATA_DIR, "data.csv")
    labels_path = os.path.join(DATA_DIR, "labels.csv")

    X = pd.read_csv(data_path, index_col=0)
    y = pd.read_csv(labels_path, index_col=0).iloc[:, 0]

    if sample_id is None:
        sample_id = random.choice(X.index.tolist())

    if sample_id not in X.index:
        print(f"[ERROR] Sample id '{sample_id}' not found in data.csv.")
        print(f"[INFO] Example valid ids: {X.index[:5].tolist()}")
        sys.exit(1)

    row = X.loc[sample_id].values.reshape(1, -1)
    true_label = y.loc[sample_id]
    return sample_id, row, true_label


def predict(sample_id=None):
    scaler, pca, minmax, le, classical_model, quantum_model = load_artifacts()
    sample_id, raw_row, true_label = get_sample(sample_id)

    # Apply the exact same preprocessing pipeline used during training
    scaled = scaler.transform(raw_row)
    reduced = pca.transform(scaled)
    ready = minmax.transform(reduced)

    # Classical prediction
    classical_pred_idx = classical_model.predict(ready)[0]
    classical_pred_label = le.inverse_transform([classical_pred_idx])[0]
    classical_proba = classical_model.predict_proba(ready)[0]

    # Quantum prediction
    with torch.no_grad():
        logits = quantum_model(torch.tensor(ready, dtype=torch.float32))
        quantum_pred_idx = logits.argmax(dim=1).item()
        quantum_proba = torch.softmax(logits, dim=1).numpy()[0]
    quantum_pred_label = le.inverse_transform([quantum_pred_idx])[0]

    print("=" * 55)
    print(f"Sample ID     : {sample_id}")
    print(f"Actual Class  : {true_label}")
    print("-" * 55)
    print(f"Classical Prediction : {classical_pred_label}  "
          f"(confidence: {classical_proba[classical_pred_idx]:.2%})")
    print(f"Quantum Prediction   : {quantum_pred_label}  "
          f"(confidence: {quantum_proba[quantum_pred_idx]:.2%})")
    print("-" * 55)
    correct_c = "✓ CORRECT" if classical_pred_label == true_label else "✗ WRONG"
    correct_q = "✓ CORRECT" if quantum_pred_label == true_label else "✗ WRONG"
    print(f"Classical Result : {correct_c}")
    print(f"Quantum Result   : {correct_q}")
    print("=" * 55)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] != "--random":
        predict(sample_id=sys.argv[1])
    else:
        predict(sample_id=None)
