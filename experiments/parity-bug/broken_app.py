"""НАМЕРЕННО НЕВЕРНЫЙ учебный сервис. Только демонстрация на S01.

Та же сохраненная модель и предобработка, но ручной адаптер HTTP→признаки
ошибочно меняет A и B перед передачей в Pipeline. В нормальном сервисе
такого переключателя нет; эта версия запускается отдельным образом.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import time
import os
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from pydantic import Field
from service.inference import load_runtime
from service.schema import PredictionRequest, PredictionResponse
from service.app import log_prediction, validation_error, PROJECT_ROOT


class LegacyPredictionRequest(PredictionRequest):
    """Исторический эксперимент S01 не принимает явный null."""
    distance_km: float = Field(strict=True, ge=0, le=200)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.runtime = load_runtime(Path(os.environ.get("ML_DEMO_ARTIFACT_DIR", str(PROJECT_ROOT / "artifacts"))))
    app.state.release_id = os.environ.get("ML_DEMO_RELEASE_ID", "local-s01-broken")
    app.state.code_version = "s01-broken+" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]
    yield


app = FastAPI(title="Taxi ML Demo S01 - INTENTIONALLY BROKEN", lifespan=lifespan)
app.add_exception_handler(RequestValidationError, validation_error)


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model_version": request.app.state.runtime.info["model_version"],
            "WARNING": "INTENTIONALLY_BROKEN_DO_NOT_DEPLOY"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(payload: LegacyPredictionRequest, request: Request) -> PredictionResponse:
    runtime = request.app.state.runtime
    request_id = payload.request_id or str(uuid4())
    raw_features = payload.model_dump(exclude={"request_id"})
    features = dict(raw_features)
    # Намеренный дефект обработки: ручная перестановка двух категорий.
    features["aggregator"] = {"A": "B", "B": "A", "C": "C"}[features["aggregator"]]
    started = time.perf_counter()
    prediction = runtime.predict(features)
    inference_ms = (time.perf_counter() - started) * 1000
    raw_body_sha256 = hashlib.sha256(await request.body()).hexdigest()
    broken_info = {**runtime.info, "code_version": request.app.state.code_version}
    log_prediction(request_id=request_id, release_id=request.app.state.release_id,
                   info=broken_info, status_code=200, input_features=raw_features, model_features=features,
                   raw_body_sha256=raw_body_sha256, prediction=prediction,
                   inference_ms=inference_ms, latency_ms=(time.perf_counter()-started)*1000,
                   reason="INTENTIONALLY_BROKEN_ADAPTER")
    return PredictionResponse(request_id=request_id, eta_min=prediction,
                              model_version=runtime.info["model_version"],
                              code_version=broken_info["code_version"],
                              data_version=runtime.info["data_version"], fallback_used=False)
