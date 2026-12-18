import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/network_data.csv")
MODEL_PATH = Path("models/random_forest.pkl")
RESULTS_DIR = Path("results")

FEATURE_COLS = [
    "latency_ms",
    "jitter_ms",
    "packet_loss_pct",
    "bandwidth_mbps",
    "cpu_load_pct",
    "retransmissions",
]

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_weighted": float(precision_score(y_test, y_pred, average="weighted")),
        "recall_weighted": float(recall_score(y_test, y_pred, average="weighted")),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
    }

    report_text = classification_report(y_test, y_pred, digits=4)
    print("=== Métriques globales (weighted) ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print("\n=== Rapport détaillé ===")
    print(report_text)

    # Sauvegarde modèle + métadonnées
    artifact = {
        "model": model,
        "features": FEATURE_COLS,
        "classes": sorted(y.unique().tolist()),
        "metrics": metrics,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Modèle sauvegardé : {MODEL_PATH}")

    # Sauvegarde métriques & rapport
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (RESULTS_DIR / "classification_report.txt").write_text(report_text, encoding="utf-8")

    # Matrice de confusion
    labels = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("SmartNet AI — Matrice de confusion (Random Forest)")
    plt.xlabel("Prédiction")
    plt.ylabel("Réalité")
    plt.tight_layout()
    cm_path = RESULTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Matrice de confusion sauvegardée : {cm_path}")

    # Importance des variables
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("\n=== Importance des features ===")
    print(importances.round(4))

if __name__ == "__main__":
    main()
