"""
train.py — Script d'entraînement du modèle de classification
Dataset : Iris (sklearn built-in)
Auteur  : EZZAYTOUNI Yougarten
École   : HETIC — Module MLOps
"""

import os
import pickle
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler


def train():
    print("=" * 50)
    print("  Entraînement du modèle — Dataset Iris")
    print("=" * 50)

    # ── 1. Chargement du dataset ──────────────────────
    print("\n[1/4] Chargement du dataset Iris...")
    iris = load_iris()
    X, y = iris.data, iris.target
    print(f"      Nombre d'échantillons : {X.shape[0]}")
    print(f"      Nombre de features    : {X.shape[1]}")
    print(f"      Classes               : {list(iris.target_names)}")

    # ── 2. Prétraitement ──────────────────────────────
    print("\n[2/4] Prétraitement des données...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    print(f"      Train : {X_train.shape[0]} échantillons")
    print(f"      Test  : {X_test.shape[0]} échantillons")

    # ── 3. Entraînement ───────────────────────────────
    print("\n[3/4] Entraînement du RandomForestClassifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("      Modèle entraîné avec succès.")

    # ── 4. Évaluation ─────────────────────────────────
    print("\n[4/4] Évaluation du modèle...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n      Accuracy : {acc * 100:.2f}%")
    print("\n      Rapport de classification :")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # ── 5. Sauvegarde ─────────────────────────────────
    os.makedirs("models", exist_ok=True)
    artifact = {"model": model, "scaler": scaler, "target_names": list(iris.target_names)}
    with open("models/model.pkl", "wb") as f:
        pickle.dump(artifact, f)
    print("      Modèle sauvegardé dans models/model.pkl")
    print("\n" + "=" * 50)
    print("  Entraînement terminé avec succès ✓")
    print("=" * 50)


if __name__ == "__main__":
    train()
