import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[2] / "models"))
_state = {}


def load():
    if _state:
        return
    art = joblib.load(MODEL_DIR / "crop_svm.joblib")
    profiles = json.loads((MODEL_DIR / "crop_profiles.json").read_text())
    feats = art["features"]
    _state.update(
        model=art["model"], features=feats, classes=art["classes"], profiles=profiles,
        range={f: (min(p[f"{f}_min"] for p in profiles.values()),
                   max(p[f"{f}_max"] for p in profiles.values())) for f in feats})


def predict(values: dict, k: int = 3) -> dict:
    load()
    feats = _state["features"]
    row = pd.DataFrame([[float(values[f]) for f in feats]], columns=feats)
    proba = _state["model"].predict_proba(row)[0]
    top = np.argsort(proba)[::-1][:k]
    warnings = []
    for f in feats:
        v, (lo, hi) = float(values[f]), _state["range"][f]
        if v < lo or v > hi:
            warnings.append(f"{f}={v} is outside the training range [{lo:.1f}, {hi:.1f}]; "
                            f"the prediction may be unreliable.")
    return {"top_crops": [{"crop": _state["classes"][i], "probability": round(float(proba[i]), 4)}
                          for i in top],
            "warnings": warnings}


def get_profile(crop: str):
    load()
    return _state["profiles"].get(crop.strip().lower())


def compare_to_profile(crop: str, values: dict) -> dict:
    p = get_profile(crop)
    if p is None:
        return {"error": f"Unknown crop '{crop}'", "known_crops": list(_state["classes"])}
    rows = []
    for f in _state["features"]:
        v = float(values[f])
        lo, hi, mean = p[f"{f}_min"], p[f"{f}_max"], p[f"{f}_mean"]
        status = ("below typical range" if v < lo
                  else "above typical range" if v > hi else "within typical range")
        rows.append({"feature": f, "value": v, "typical_min": lo, "typical_max": hi,
                     "typical_mean": mean, "status": status})
    return {"crop": crop.strip().lower(), "comparison": rows}