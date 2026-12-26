"""Serve the saved logistic model using the original feature transformations."""
from contextlib import asynccontextmanager
import os
from time import perf_counter
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from src.bridge_features import logit, prepare_frame

MODEL_PATH = Path(__file__).resolve().parents[1] / "results" / "models" / "logistic.joblib"
Code = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16)]
Rating = Annotated[int, Field(ge=0, le=9)]
ComponentRating = Rating | Literal["N"] | None
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
SourceYear = Annotated[int, Field(ge=1800, le=2100)]
ReconstructionYear = SourceYear | Literal[0] | None


class BridgeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    inventory_year: Annotated[int, Field(ge=2020, le=2025)]
    STRUCTURE_NUMBER_008: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    YEAR_BUILT_027: SourceYear | None
    YEAR_RECONSTRUCTED_106: ReconstructionYear
    ADT_029: Nonnegative | None
    LOWEST_RATING: Rating
    DECK_COND_058: ComponentRating
    SUPERSTRUCTURE_COND_059: ComponentRating
    SUBSTRUCTURE_COND_060: ComponentRating
    CULVERT_COND_062: ComponentRating
    PERCENT_ADT_TRUCK_109: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)] | None
    STRUCTURE_LEN_MT_049: Nonnegative | None
    DECK_AREA: Nonnegative | None
    INSPECT_FREQ_MONTHS_091: Nonnegative | None
    BRIDGE_CONDITION: Literal["G", "F", "P"]
    HIGHWAY_DISTRICT_002: Code | None
    OWNER_022: Code | None
    FUNCTIONAL_CLASS_026: Code | None
    STRUCTURE_KIND_043A: Code | None
    STRUCTURE_TYPE_043B: Code | None
    WATERWAY_EVAL_071: Code | None
    SCOUR_CRITICAL_113: Code | None

    @model_validator(mode="after")
    def check_consistency(self):
        expected = "G" if self.LOWEST_RATING >= 7 else "F" if self.LOWEST_RATING >= 5 else "P"
        if self.BRIDGE_CONDITION != expected:
            raise ValueError("BRIDGE_CONDITION disagrees with LOWEST_RATING")
        for year in (self.YEAR_BUILT_027, self.YEAR_RECONSTRUCTED_106):
            if year is not None and year > self.inventory_year:
                raise ValueError("Construction or reconstruction year exceeds inventory_year")
        return self


class Prediction(BaseModel):
    structure_id: str
    inventory_year: int
    model: Literal["logistic"]
    ranking_score: Annotated[float, Field(ge=0, le=1)]
    calibrated_probability_unvalidated: Annotated[float, Field(ge=0, le=1)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load only the existing model artifact supplied with this project.
    app.state.bundle = joblib.load(MODEL_PATH)
    app.state.prediction_metrics = {"requests": 0, "client_errors": 0, "server_errors": 0, "duration_ms_sum": 0.0}
    app.state.release = os.getenv("BRIDGE_RELEASE") or os.getenv("RENDER_GIT_COMMIT") or "local"
    yield


app = FastAPI(title="Colorado Bridge Deterioration API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def observe_predictions(request: Request, call_next):
    if request.method != "POST" or request.url.path != "/predict":
        return await call_next(request)
    started = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        metrics = request.app.state.prediction_metrics
        metrics["requests"] += 1
        metrics["client_errors"] += 400 <= status < 500
        metrics["server_errors"] += status >= 500
        metrics["duration_ms_sum"] += (perf_counter() - started) * 1000


@app.get("/version")
def version(request: Request):
    return {"release": request.app.state.release}


@app.get("/metrics")
async def metrics(request: Request):
    snapshot = dict(request.app.state.prediction_metrics)
    count = snapshot["requests"]
    return {
        "release": request.app.state.release,
        "prediction_requests": count,
        "client_errors": snapshot["client_errors"],
        "server_errors": snapshot["server_errors"],
        "mean_handler_ms": round(snapshot["duration_ms_sum"] / count, 3) if count else None,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model": "logistic"}


@app.post("/predict", response_model=Prediction)
def predict(record: BridgeRecord, request: Request):
    bundle = request.app.state.bundle
    raw = pd.DataFrame([record.model_dump(exclude={"inventory_year"})])
    features = prepare_frame(raw, record.inventory_year)
    scores = bundle["model"].predict_proba(features[bundle["numeric"] + bundle["categorical"]])[:, 1]
    calibrated = bundle["calibrator"].predict_proba(logit(scores))[0, 1]
    return Prediction(
        structure_id=record.STRUCTURE_NUMBER_008,
        inventory_year=record.inventory_year,
        model="logistic",
        ranking_score=float(scores[0]),
        calibrated_probability_unvalidated=float(calibrated),
    )
