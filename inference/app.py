from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow
import pandas as pd

MODEL_URI = "models:/WineQualityClassifier/4"

app = FastAPI(title="Wine Quality Inference")


class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float


model = None


@app.on_event("startup")
def load_model():
    global model
    try:
        model = mlflow.pyfunc.load_model(MODEL_URI)
        print(f"Model loaded: {MODEL_URI}")
    except Exception as e:
        model = None
        print(f"Model not available yet ({MODEL_URI}). API will start without it.")
        print(e)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: WineFeatures):
    global model

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet. Please try again later."
        )

    # Convert request to table (1 row) – sklearn expects that way
    X = pd.DataFrame([features.model_dump()]) 

    pred = model.predict(X)
    return {"prediction": int(pred[0])}
