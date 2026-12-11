"""FastAPI app that serves the trained California house price model."""
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.schemas import HouseFeatures, PredictionResponse

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "model" / "model.joblib"
INDEX_PAGE = BASE_DIR / "static" / "index.html"
TARGET_UNIT = 100_000  # the model predicts in $100,000s

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once when the server starts, not on every request
    state["model"] = joblib.load(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(title="California House Price API", version="1.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(INDEX_PAGE)


@app.get("/health")
def health():
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model_loaded": True, "model": type(model).__name__}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures):
    model = state["model"]
    prediction = model.predict([features.as_row()])[0]
    return PredictionResponse(
        predicted_price=round(float(prediction) * TARGET_UNIT, 2),
        model=type(model).__name__,
    )
