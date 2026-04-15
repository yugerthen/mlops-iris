# ── Dockerfile — Mini projet MLOps ───────────────────
# Auteur : EZZAYTOUNI Yougarten — HETIC
# ─────────────────────────────────────────────────────

# Image de base légère Python 3.11
FROM python:3.11-slim

# Métadonnées
LABEL maintainer="EZZAYTOUNI Yougarten"
LABEL description="Iris Prediction API — Mini projet MLOps HETIC"
LABEL version="1.0.0"

# Répertoire de travail dans le conteneur
WORKDIR /app

# Copie et installation des dépendances en premier (cache Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du code source
COPY train.py .
COPY app/ ./app/

# Entraînement du modèle lors du build de l'image
RUN python train.py

# Exposition du port sur lequel FastAPI écoute
EXPOSE 8000

# Commande de démarrage de l'API
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
