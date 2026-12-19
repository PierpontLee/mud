import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[2] / "models"))
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    art = joblib.load(MODEL_DIR / "crop_svm.joblib")
    state["model"] = art["model"]
    state["features"] = art["features"]
    state["classes"] = art["classes"]
    profiles = json.loads((MODEL_DIR / "crop_profiles.json").read_text())
    state["profiles"] = profiles
    # overall min/max of each feature in the training data
    state["range"] = {
        f: (min(p[f"{f}_min"] for p in profiles.values()),
            max(p[f"{f}_max"] for p in profiles.values()))
        for f in art["features"]
    }
    yield
    state.clear()


app = FastAPI(title="Crop Recommendation API", lifespan=lifespan)


class SoilInput(BaseModel):
    N: float = Field(..., ge=0, le=300, description="Nitrogen")
    P: float = Field(..., ge=0, le=300, description="Phosphorus")
    K: float = Field(..., ge=0, le=300, description="Potassium")
    temperature: float = Field(..., ge=-10, le=60, description="Degrees Celsius")
    humidity: float = Field(..., ge=0, le=100, description="Relative humidity, %")
    ph: float = Field(..., ge=0, le=14)
    rainfall: float = Field(..., ge=0, le=1000, description="mm")

    model_config = {"json_schema_extra": {"example": {
        "N": 90, "P": 42, "K": 43, "temperature": 20.9,
        "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}}}


class CropScore(BaseModel):
    crop: str
    probability: float


class PredictResponse(BaseModel):
    top_crops: list[CropScore]
    warnings: list[str]


@app.get("/health")
def health():
    return {"status": "ok", "n_crops": len(state["classes"])}


@app.post("/predict", response_model=PredictResponse)
def predict(req: SoilInput):
    feats = state["features"]
    row = pd.DataFrame([[getattr(req, f) for f in feats]], columns=feats)
    proba = state["model"].predict_proba(row)[0]
    top = np.argsort(proba)[::-1][:3]

    warnings = []
    for f in feats:
        v, (lo, hi) = getattr(req, f), state["range"][f]
        if v < lo or v > hi:
            warnings.append(f"{f}={v} is outside the training range "
                            f"[{lo:.1f}, {hi:.1f}]; the prediction may be unreliable.")

    return PredictResponse(
        top_crops=[CropScore(crop=state["classes"][i], probability=round(float(proba[i]), 4))
                   for i in top],
        warnings=warnings)


@app.get("/profile/{crop}")
def profile(crop: str):
    p = state["profiles"].get(crop.lower())
    if p is None:
        raise HTTPException(status_code=404, detail=f"Unknown crop '{crop}'")
    return p