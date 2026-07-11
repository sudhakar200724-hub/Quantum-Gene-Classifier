"""
Classical baseline: Random Forest classifier.
Used to compare against the quantum model (for the "Innovation" evaluation criteria).
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def train_classical_model(X_train, y_train, X_test, y_test):
    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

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

    print("\n[Classical Model - Random Forest]")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    return model, y_pred, metrics
