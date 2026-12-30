import datetime
import json
import os
from pathlib import Path

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
FALLBACK = Path(__file__).resolve().parents[2] / "data" / "farm_plans_fallback.jsonl"


def save_plan(doc: dict) -> dict:
    doc = {**doc, "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    try:
        from pymongo import MongoClient
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        res = client["crop_advisor"]["farm_plans"].insert_one(dict(doc))
        return {"saved_to": "mongodb", "id": str(res.inserted_id)}
    except Exception:
        FALLBACK.parent.mkdir(exist_ok=True)
        with open(FALLBACK, "a", encoding="utf-8") as f:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
        return {"saved_to": "local file (MongoDB not reachable)", "path": str(FALLBACK)}