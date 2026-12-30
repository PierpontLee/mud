import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import find_dotenv, load_dotenv
from google import genai
from google.genai import types

load_dotenv(find_dotenv(usecwd=True))

INDEX_DIR = Path(os.getenv("INDEX_DIR", Path(__file__).resolve().parents[2] / "data" / "index"))
EMBED_MODEL = "gemini-embedding-001"
DIM = 768
MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.65"))

_state = {}
_client = None


def get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def load():
    if _state:
        return
    _state["E"] = np.load(INDEX_DIR / "embeddings.npy")
    _state["chunks"] = pd.read_json(INDEX_DIR / "chunks.jsonl", lines=True)
    assert len(_state["E"]) == len(_state["chunks"]), "index files are out of sync"


def _embed_query(text: str):
    for attempt in range(4):
        try:
            r = get_client().models.embed_content(
                model=EMBED_MODEL, contents=[text],
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY",
                                                output_dimensionality=DIM))
            v = np.array(r.embeddings[0].values, dtype="float32")
            return v / np.linalg.norm(v)
        except Exception as e:
            if "429" in str(e) and attempt < 3:
                time.sleep(15 * (attempt + 1))
            else:
                raise


def search(query: str, k: int = 4, crop: str | None = None, min_score: float | None = None):
    """Return up to k chunks whose similarity is at least min_score (default 0.65)."""
    load()
    min_score = MIN_SCORE if min_score is None else min_score
    q = _embed_query(f"{crop}: {query}" if crop else query)
    scores = _state["E"] @ q
    out = []
    for i in np.argsort(scores)[::-1][:k]:
        if scores[i] < min_score:
            continue
        row = _state["chunks"].iloc[i]
        out.append({"score": round(float(scores[i]), 3), "source": str(row["source"]),
                    "page": int(row["page"]), "text": str(row["text"])})
    return out