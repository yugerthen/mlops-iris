# 🌸 Iris Prediction API — Mini projet MLOps

> **Auteur** : EZZAYTOUNI Yougarten | **École** : HETIC | **Module** : MLOps

---

## Description

Ce projet met en œuvre un pipeline MLOps complet :
- Entraînement d'un modèle de classification sur le dataset Iris
- Exposition du modèle via une API REST (FastAPI)
- Conteneurisation avec Docker
- Automatisation CI/CD avec GitHub Actions

---

## Structure du projet

```
mlops_project/
├── train.py                    # Script d'entraînement
├── app/
│   └── main.py                 # API FastAPI
├── models/
│   └── model.pkl               # Artefact du modèle (généré)
├── Dockerfile                  # Image Docker
├── requirements.txt            # Dépendances Python
└── .github/
    └── workflows/
        └── ci.yml              # Pipeline CI/CD
```

---

## Lancer le projet localement

### 1. Entraîner le modèle
```bash
pip install -r requirements.txt
python train.py
```

### 2. Démarrer l'API
```bash
uvicorn app.main:app --reload --port 8000
```

### 3. Tester l'API
```bash
# Health check
curl http://localhost:8000/health

# Prédiction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

### 4. Avec Docker
```bash
docker build -t iris-api .
docker run -p 8000:8000 iris-api
```

---

## Pipeline CI/CD

| Branche | Actions déclenchées |
|---|---|
| `feature/*` | Installation deps + Entraînement |
| `develop` | Installation deps + Entraînement + Build Docker + Push |

---

## Documentation de l'API

Une fois l'API démarrée, la documentation Swagger est disponible sur :
`http://localhost:8000/docs`
