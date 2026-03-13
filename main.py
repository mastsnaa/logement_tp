from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

# Charger ton modèle
model = joblib.load("model.pkl")

app = FastAPI(
    title="API - Prédiction du Prix d'un Logement",
    description="API pour prédire le prix d'un logement selon 5 paramètres.",
    version="1.0"
)

# Structure des données reçues
class LogementData(BaseModel):
    surface: float
    pieces: int
    distance_centre: float
    etage: int
    annee_construction: int

@app.post("/predict")
def predict(data: LogementData):

    df = pd.DataFrame([data.dict()])  # Convertir en DataFrame

    prediction = model.predict(df)[0]

    return {
        "prediction": float(prediction)
    }