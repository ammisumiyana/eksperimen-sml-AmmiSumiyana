"""
inference.py
============
Script inference untuk model Heart Disease yang sudah di-deploy.
Mendukung serving via MLflow model serve dan FastAPI.

Author  : Ammii
Program : MSML — Kriteria 4
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import uvicorn

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_URI           = os.getenv("MODEL_URI", "models:/HeartDisease/Production")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# ── FastAPI App ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Heart Disease Prediction API",
    description="REST API untuk prediksi penyakit jantung menggunakan model ML",
    version="1.0.0",
)

# Load model once at startup
model = None


@app.on_event("startup")
async def load_model():
    global model
    try:
        logger.info(f"Loading model from: {MODEL_URI}")
        model = mlflow.pyfunc.load_model(MODEL_URI)
        logger.info("✅ Model loaded successfully!")
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        logger.info("Continuing without pre-loaded model (use /load-model endpoint)")


# ── Request / Response Schemas ─────────────────────────────────────────────────
class PredictionInput(BaseModel):
    features: List[List[float]]

    class Config:
        schema_extra = {
            "example": {
                "features": [[0.5, -0.3, 1.2, 0.8, -0.5, 0.1, 0.9, -0.2, 0.4, 0.7, -0.1, 0.3, 0.6]]
            }
        }


class PredictionOutput(BaseModel):
    predictions: List[int]
    probabilities: List[List[float]]
    model_version: str = "1.0.0"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    tracking_uri: str


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Cek status layanan dan apakah model sudah dimuat."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "tracking_uri": MLFLOW_TRACKING_URI,
    }


@app.post("/predict", response_model=PredictionOutput, tags=["Inference"])
async def predict(input_data: PredictionInput):
    """
    Melakukan prediksi penyakit jantung berdasarkan fitur klinis.

    - **features**: list of feature vectors (each with 13 features)
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        df = pd.DataFrame(input_data.features)
        logger.info(f"Prediction request — batch size: {len(df)}")

        preds = model.predict(df)

        # Get probabilities if supported
        try:
            proba = model.predict_proba(df).tolist()
        except Exception:
            proba = [[1 - int(p), int(p)] for p in preds]

        logger.info(f"Predictions: {preds.tolist()}")
        return {
            "predictions"  : preds.tolist(),
            "probabilities": proba,
            "model_version": "1.0.0",
        }
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/load-model", tags=["Admin"])
async def reload_model(model_uri: str = MODEL_URI):
    """Muat ulang model dari MLflow."""
    global model
    try:
        model = mlflow.pyfunc.load_model(model_uri)
        return {"status": "Model loaded", "uri": model_uri}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model-info", tags=["Admin"])
async def model_info():
    """Informasi model yang sedang digunakan."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "model_uri"     : MODEL_URI,
        "tracking_uri"  : MLFLOW_TRACKING_URI,
        "model_type"    : "RandomForestClassifier",
        "dataset"       : "Heart Disease UCI",
        "target_classes": {0: "No Disease", 1: "Disease"},
        "n_features"    : 13,
    }


# ── Entry Point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("Starting Heart Disease Prediction API…")
    logger.info("API Docs: http://localhost:8080/docs")
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
