"""
Hybrid Quantum-Classical classifier using PennyLane + PyTorch.

Architecture:
  1. Angle Embedding  -> encodes classical (PCA-reduced) features into qubit rotations
  2. Variational Circuit (Ansatz) -> trainable RY/RZ rotations + CNOT entanglement layers
  3. Measurement -> expectation values fed into a small classical linear layer for classification
"""

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

N_QUBITS = 10          # must match N_FEATURES in data_preprocessing.py
N_LAYERS = 5           # depth of the variational circuit
EPOCHS = 80
LR = 0.05

dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    # Encode classical features as rotation angles
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")

    # Variational layers: trainable rotations + entanglement
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))

    # Measure expectation value of Pauli-Z on each qubit
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


class HybridQuantumClassifier(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        weight_shape = qml.StronglyEntanglingLayers.shape(n_layers=N_LAYERS, n_wires=N_QUBITS)
        self.q_weights = nn.Parameter(0.01 * torch.randn(weight_shape))
        self.classical_head = nn.Sequential(
            nn.Linear(N_QUBITS, 16),
            nn.ReLU(),
            nn.Linear(16, n_classes),
        )

    def forward(self, x):
        # x: (batch, N_QUBITS)
        # PennyLane broadcasts over the batch dimension in a single circuit
        # execution instead of looping sample-by-sample (much faster).
        q_out = quantum_circuit(x, self.q_weights)
        q_out = torch.stack(q_out, dim=1).float()  # (batch, N_QUBITS)
        return self.classical_head(q_out)


def train_quantum_model(X_train, y_train, X_test, y_test, n_classes):
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    model = HybridQuantumClassifier(n_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss()

    print("\n[Quantum Model - Training]")
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        outputs = model(X_train_t)
        loss = loss_fn(outputs, y_train_t)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            with torch.no_grad():
                preds = model(X_test_t).argmax(dim=1)
                acc = accuracy_score(y_test_t.numpy(), preds.numpy())
            print(f"  Epoch {epoch+1}/{EPOCHS} | Loss: {loss.item():.4f} | Test Acc: {acc:.4f}")

    with torch.no_grad():
        y_pred = model(X_test_t).argmax(dim=1).numpy()

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    metrics = {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    print("\n[Quantum Model - Final Metrics]")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    return model, y_pred, metrics
