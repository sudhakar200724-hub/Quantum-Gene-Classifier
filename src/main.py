"""
Main entry point.
Run with:  python src/main.py
"""

import os
import numpy as np
import joblib
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from data_preprocessing import load_and_prepare_data, MODELS_DIR
from classical_model import train_classical_model
from quantum_model import train_quantum_model, HybridQuantumClassifier

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_comparison(classical_metrics, quantum_metrics):
    labels = ["accuracy", "precision", "recall", "f1"]
    classical_vals = [classical_metrics[k] for k in labels]
    quantum_vals = [quantum_metrics[k] for k in labels]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width / 2, classical_vals, width, label="Classical (Random Forest)")
    ax.bar(x + width / 2, quantum_vals, width, label="Quantum (Hybrid)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Classical vs Quantum Model — Performance Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "comparison.png"), dpi=150)
    plt.close()
    print(f"[SAVED] {OUTPUT_DIR}/comparison.png")


def plot_confusion_matrix(y_test, y_pred, class_names, model_name):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    fname = f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150)
    plt.close()
    print(f"[SAVED] {OUTPUT_DIR}/{fname}")


def plot_feature_importance(pca, n_features):
    importance = np.abs(pca.components_).sum(axis=0)
    top_idx = np.argsort(importance)[::-1][:15]

    plt.figure(figsize=(8, 5))
    plt.barh(range(len(top_idx)), importance[top_idx][::-1])
    plt.yticks(range(len(top_idx)), [f"Gene_{i}" for i in top_idx][::-1])
    plt.xlabel("Contribution to Principal Components")
    plt.title("Top Contributing Genes (Explainability)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()
    print(f"[SAVED] {OUTPUT_DIR}/feature_importance.png")


def main():
    print("=" * 60)
    print("QT-2.1 — Quantum ML Disease Gene Classification")
    print("=" * 60)

    data = load_and_prepare_data()
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    class_names = data["class_names"]
    n_classes = len(class_names)

    # 1. Classical baseline
    classical_model, y_pred_classical, classical_metrics = train_classical_model(
        X_train, y_train, X_test, y_test
    )

    # 2. Quantum hybrid model
    quantum_model, y_pred_quantum, quantum_metrics = train_quantum_model(
        X_train, y_train, X_test, y_test, n_classes
    )

    # 2b. Save trained models so predict.py can reuse them without retraining
    joblib.dump(classical_model, os.path.join(MODELS_DIR, "classical_model.pkl"))
    torch.save({
        "state_dict": quantum_model.state_dict(),
        "n_classes": n_classes,
    }, os.path.join(MODELS_DIR, "quantum_model.pt"))
    print(f"\n[SAVED] Trained models saved to: {MODELS_DIR}")

    # 3. Compare + visualize
    plot_comparison(classical_metrics, quantum_metrics)
    plot_confusion_matrix(y_test, y_pred_classical, class_names, "Classical")
    plot_confusion_matrix(y_test, y_pred_quantum, class_names, "Quantum")
    plot_feature_importance(data["pca"], n_features=X_train.shape[1])

    # 4. Summary table
    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)
    print(f"{'Metric':<12}{'Classical':<12}{'Quantum':<12}")
    for k in ["accuracy", "precision", "recall", "f1"]:
        print(f"{k:<12}{classical_metrics[k]:<12.4f}{quantum_metrics[k]:<12.4f}")

    if data["used_synthetic"]:
        print("\n[NOTE] Synthetic data used — replace data/data.csv and data/labels.csv "
              "with the real Kaggle dataset for actual results.")

    print(f"\nAll plots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
