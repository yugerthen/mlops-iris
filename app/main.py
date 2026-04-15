"""
app/main.py — API de prédiction avec FastAPI
Auteur : EZZAYTOUNI Yougarten
École  : HETIC — Module MLOps
"""

import pickle
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List

# ── Initialisation de l'application ───────────────────
app = FastAPI(
    title="Iris Prediction API",
    description="API de prédiction basée sur le dataset Iris — Mini projet MLOps",
    version="1.0.0",
)

# ── Chargement du modèle au démarrage ─────────────────
MODEL_PATH = "models/model.pkl"
artifact = None

try:
    with open(MODEL_PATH, "rb") as f:
        artifact = pickle.load(f)
    print(f"[INFO] Modèle chargé depuis {MODEL_PATH}")
except FileNotFoundError:
    print(f"[WARNING] Modèle introuvable à {MODEL_PATH}. Lancez train.py d'abord.")


# ── Schémas de données ────────────────────────────────
class PredictRequest(BaseModel):
    features: List[float] = Field(
        ...,
        min_items=4,
        max_items=4,
        example=[5.1, 3.5, 1.4, 0.2],
        description=(
            "Liste de 4 features : "
            "sepal_length, sepal_width, petal_length, petal_width"
        ),
    )


class PredictResponse(BaseModel):
    prediction: int
    label: str
    confidence: float


# ── Endpoints ─────────────────────────────────────────
@app.get("/health", summary="Vérification de l'état du service")
def health():
    """Retourne le statut du service et la disponibilité du modèle."""
    model_loaded = artifact is not None
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "version": "1.0.0",
    }


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Prédiction de la classe d'une fleur Iris",
)
def predict(request: PredictRequest):
    """
    Prédit la classe d'une fleur Iris à partir de 4 mesures.

    - **features** : [sepal_length, sepal_width, petal_length, petal_width]
    """
    if artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle n'est pas disponible. Veuillez le ré-entraîner.",
        )

    model = artifact["model"]
    scaler = artifact["scaler"]
    target_names = artifact["target_names"]

    X = np.array(request.features).reshape(1, -1)
    X_scaled = scaler.transform(X)

    prediction = int(model.predict(X_scaled)[0])
    probabilities = model.predict_proba(X_scaled)[0]
    confidence = float(np.max(probabilities))
    label = target_names[prediction]

    return PredictResponse(
        prediction=prediction,
        label=label,
        confidence=round(confidence, 4),
    )
