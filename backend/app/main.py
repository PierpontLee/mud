from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import agent, rag
from . import model_service as ms


@asynccontextmanager
async def lifespan(app: FastAPI):
    ms.load()
    rag.load()
    yield


app = FastAPI(title="MUD: Multiclass Underground Decision-maker", lifespan=lifespan)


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


class ChatTurn(BaseModel):
    role: Literal["user", "model"]
    text: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatTurn] = []


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: SoilInput):
    return ms.predict(req.model_dump())


@app.get("/profile/{crop}")
def profile(crop: str):
    p = ms.get_profile(crop)
    if p is None:
        raise HTTPException(status_code=404, detail=f"Unknown crop '{crop}'")
    return p


@app.get("/search")
def search(q: str, crop: str | None = None, k: int = 4):
    return rag.search(q, k=k, crop=crop)


@app.post("/chat")
def chat(req: ChatRequest):
    return agent.chat([t.model_dump() for t in req.history], req.message)