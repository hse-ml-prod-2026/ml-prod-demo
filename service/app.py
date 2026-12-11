"""HTTP-сервис S03: отказ, основной прогноз или явный запасной ответ."""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from service.inference import CODE_STAGE, load_runtime
from service.schema import PredictionRequest, PredictionResponse

logger = logging.getLogger("ml_prod_demo")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}\Z")



def _new_id() -> str:
    return str(uuid4())


def _validation_input(body: dict) -> dict:
    """Диагностическое подмножество отклонённого входа без произвольных строк/объектов."""
    result = {}
    for key in ("distance_km", "hour", "pickup_area", "aggregator"):
        if key not in body:
            continue  # Отличаем отсутствующий ключ от явного null.
        value = body[key]
        if value is None:
            result[key] = None
        elif key in ("distance_km", "hour") and type(value) in (int, float) and -1e9 <= value <= 1e9:
            result[key] = value
        elif key == "pickup_area" and isinstance(value, str) and value in ("north", "center", "south"):
            result[key] = value
        elif key == "aggregator" and isinstance(value, str) and value in ("A", "B", "C"):
            result[key] = value
        else:
            result[key] = "<invalid>"  # Не сохраняем неизвестные строки, объекты, NaN/Infinity.
    return result


def log_prediction(*, request_id: str, release_id: str, info: dict, status_code: int,
                   input_features: dict | None = None, model_features: dict | None = None,
                   raw_body_sha256: str | None = None, prediction: float | None = None,
                   inference_ms: float | None = None, reason: str | None = None,
                   latency_ms: float | None = None, fallback_used: bool = False) -> None:
    prepared = json.dumps(model_features, ensure_ascii=False, sort_keys=True, separators=(",", ":")) if model_features is not None else None
    entry = {
        "log_schema_version": 1,
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "event_time": None,  # В текущем состоянии нет проигрывателя условных дней.
        "request_id": request_id,
        "release_id": release_id,
        "model_version": info.get("model_version"),
        "code_version": info.get("code_version"),
        "data_version": info.get("data_version"),
        "http_status": status_code,
        "input": input_features,
        "request_body_sha256": raw_body_sha256,
        "model_input_sha256": hashlib.sha256(prepared.encode("utf-8")).hexdigest() if prepared is not None else None,
        "eta_min": prediction,
        "inference_ms": round(inference_ms, 3) if inference_ms is not None else None,
        "latency_ms": round(latency_ms, 3) if latency_ms is not None else None,
        "fallback_used": fallback_used,
        "fallback_version": info["fallback_version"] if fallback_used else None,
        "reason": reason,
    }
    logger.info(json.dumps(entry, ensure_ascii=False, sort_keys=True, allow_nan=False))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.runtime = load_runtime(Path(os.environ.get("ML_DEMO_ARTIFACT_DIR",
        str(PROJECT_ROOT / "artifacts"))))
    app.state.release_id = os.environ.get("ML_DEMO_RELEASE_ID", f"local-{CODE_STAGE}")
    app.state.code_version = app.state.runtime.info["code_version"]
    yield


app = FastAPI(title="Taxi ML Demo S03", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model_version": request.app.state.runtime.info["model_version"]}


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    body = exc.body if isinstance(exc.body, dict) else {}
    supplied = body.get("request_id") if isinstance(body, dict) else None
    request_id = supplied if isinstance(supplied, str) and REQUEST_ID_PATTERN.fullmatch(supplied) else _new_id()
    error_fields = [{"loc": list(e.get("loc", ())), "type": e.get("type", "validation_error"),
                     "message": e.get("msg", "Invalid request")} for e in exc.errors()]
    raw = await request.body()
    error_info = {**request.app.state.runtime.info,
                  "code_version": request.app.state.code_version}
    log_prediction(request_id=request_id, release_id=request.app.state.release_id,
                   info=error_info, status_code=422,
                   raw_body_sha256=hashlib.sha256(raw).hexdigest(), reason="validation_error",
                   input_features=_validation_input(body))
    return JSONResponse(status_code=422, content={"request_id": request_id, "detail": error_fields})


@app.post("/predict", response_model=PredictionResponse)
async def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    runtime = request.app.state.runtime
    request_id = payload.request_id or _new_id()
    features = payload.model_dump(exclude={"request_id"})
    started = time.perf_counter()
    # Схема уже проверена целиком. Явный null — единственный запасной случай S03.
    # Проверяем именно None: числовой 0 пока передаётся основной модели.
    if payload.distance_km is None:
        prediction = runtime.fallback.predict(payload.pickup_area)
        fallback_used = True
        reason = "missing_distance"
        model_features = None
        inference_ms = None
    else:
        prediction = runtime.predict(features)
        fallback_used = False
        reason = None
        model_features = features
        inference_ms = (time.perf_counter() - started) * 1000
    raw = await request.body()
    log_prediction(request_id=request_id, release_id=request.app.state.release_id,
                   info=runtime.info, status_code=200, input_features=features, model_features=model_features,
                   raw_body_sha256=hashlib.sha256(raw).hexdigest(), prediction=prediction,
                   inference_ms=inference_ms, latency_ms=(time.perf_counter()-started)*1000,
                   reason=reason, fallback_used=fallback_used)
    return PredictionResponse(request_id=request_id, eta_min=prediction,
                              model_version=runtime.info["model_version"],
                              code_version=runtime.info["code_version"],
                              data_version=runtime.info["data_version"], fallback_used=fallback_used)
