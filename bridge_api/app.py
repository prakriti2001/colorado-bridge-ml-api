"""Serve the saved logistic model using the original feature transformations."""
from contextlib import asynccontextmanager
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
    yield


app = FastAPI(title="Colorado Bridge Deterioration API", version="1.0.0", lifespan=lifespan)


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
