"""
main.py — FastAPI backend for wastewater quality prediction
Team Pootugallu (CINTEL & NWC)

Endpoints:
  POST /predict  → classify water quality from 6 parameters
  GET  /health   → health check
  GET  /          → serves the dashboard UI
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import joblib
import numpy as np
import time

# ── App setup ──────────────────────────────────────────────
app = FastAPI(
    title="Smart Wastewater Monitor API",
    description="AI-powered industrial wastewater quality classification",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model + scaler at startup ─────────────────────────
model = None
scaler = None

LABEL_MAP = {0: "Critical", 1: "Moderate", 2: "Safe"}

TREATMENT_MAP = {
    "Safe": "Standard filtration — water quality is within safe limits. Continue routine monitoring.",
    "Moderate": "Aeration treatment recommended — increase dissolved oxygen levels and monitor pH adjustments.",
    "Critical": "Immediate coagulation + flocculation required — add coagulants (alum/FeCl₃), followed by sedimentation and advanced filtration. Halt discharge.",
}


@app.on_event("startup")
def load_model():
    global model, scaler
    try:
        model = joblib.load("model.pkl")
        scaler = joblib.load("scaler.pkl")
        print("[OK] Model and scaler loaded successfully.")
    except FileNotFoundError as e:
        print(f"[!] Model files not found: {e}")
        print("   Run `python train.py` first to generate model.pkl and scaler.pkl.")


# ── Schemas ────────────────────────────────────────────────
class WaterInput(BaseModel):
    pH: float = Field(..., ge=0, le=14, description="pH level (0-14)")
    TDS: float = Field(..., ge=0, description="Total Dissolved Solids (mg/L)")
    DO: float = Field(..., ge=0, description="Dissolved Oxygen (mg/L)")
    Temperature: float = Field(..., description="Temperature (°C)")
    BOD: float = Field(..., ge=0, description="Biochemical Oxygen Demand (mg/L)")
    COD: float = Field(..., ge=0, description="Chemical Oxygen Demand (mg/L)")


class PredictionResult(BaseModel):
    classification: str
    probabilities: dict
    treatment: str
    inference_time_ms: float


# ── Endpoints ──────────────────────────────────────────────
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
    }


@app.post("/predict", response_model=PredictionResult)
def predict(data: WaterInput):
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run train.py first.",
        )

    start = time.perf_counter()

    # Prepare features
    features = np.array([[data.pH, data.TDS, data.DO, data.Temperature, data.BOD, data.COD]])
    features_scaled = scaler.transform(features)

    # Predict
    pred_class = int(model.predict(features_scaled)[0])
    pred_proba = model.predict_proba(features_scaled)[0]

    elapsed_ms = (time.perf_counter() - start) * 1000

    label = LABEL_MAP[pred_class]

    return PredictionResult(
        classification=label,
        probabilities={
            "Critical": round(float(pred_proba[0]) * 100, 2),
            "Moderate": round(float(pred_proba[1]) * 100, 2),
            "Safe": round(float(pred_proba[2]) * 100, 2),
        },
        treatment=TREATMENT_MAP[label],
        inference_time_ms=round(elapsed_ms, 2),
    )


# ── Serve frontend ────────────────────────────────────────
@app.get("/")
def serve_frontend():
    return FileResponse("index.html", media_type="text/html")


# ── Run directly ──────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
