"""Локальные регрессии S03: контракт, маршруты, журнал и комплект выпуска.

Требуются артефакты после python -m data.generate и python -m training.train.
TestClient проверяет ASGI-приложение внутри процесса, не Docker и не сеть.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import io
import json
import logging
from pathlib import Path
import shutil
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from service.app import app, logger
from service.fallback import AreaFallback
from service.inference import Runtime, load_runtime
from service.schema import PredictionRequest
from training.candidates import BAD_VERSION, build_no_distance_pipeline, save_candidate
from training.train import FEATURES, build_pipeline

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
BASE = {"distance_km": 12.4, "hour": 9, "pickup_area": "center", "aggregator": "B"}
RESPONSE_FIELDS = {"request_id", "eta_min", "model_version", "code_version", "data_version", "fallback_used"}


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def release_info():
    return json.loads((ARTIFACTS / "build-info.json").read_text(encoding="utf-8"))


@pytest.fixture
def train_means():
    # Независимый от service.fallback и training.baseline расчёт ожиданий.
    # Пропускаем все записи других частей до чтения признаков и меток.
    sums = defaultdict(int)
    counts = defaultdict(int)
    with (ROOT / "data/generated/historical.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["dataset_split"] != "train":
                continue
            area = row["pickup_area"]
            sums[area] += round(float(row["actual_duration_min"]) * 1000)
            counts[area] += 1
    assert sum(counts.values()) == 21600
    return {area: sums[area] / (1000 * counts[area]) for area in counts}


def assert_success(response, request_id, release_info, *, fallback, expected=None):
    assert response.status_code == 200
    body = response.json()
    assert set(body) == RESPONSE_FIELDS
    assert body["request_id"] == request_id
    assert body["fallback_used"] is fallback
    for key in ("model_version", "code_version", "data_version"):
        assert body[key] == release_info[key]
    assert type(body["eta_min"]) in (int, float) and np.isfinite(body["eta_min"])
    if expected is not None:
        assert body["eta_min"] == expected


def assert_rejected(response, request_id, field):
    assert response.status_code == 422
    body = response.json()
    assert set(body) == {"request_id", "detail"}
    assert body["request_id"] == request_id
    assert any(e["loc"] == ["body", field] for e in body["detail"])


def test_schema_required_nullable():
    schema = PredictionRequest.model_json_schema()
    assert set(schema["required"]) == set(FEATURES)
    assert {s["type"] for s in schema["properties"]["distance_km"]["anyOf"]} == {"number", "null"}
    assert "default" not in schema["properties"]["distance_km"]


@pytest.mark.parametrize("field", FEATURES)
def test_missing_required_field(client, field):
    payload = {key: value for key, value in BASE.items() if key != field}
    with patch.object(Runtime, "predict", side_effect=AssertionError("model called")), \
         patch.object(AreaFallback, "predict", side_effect=AssertionError("fallback called")):
        assert_rejected(client.post("/predict", json={**payload, "request_id": "missing"}), "missing", field)


@pytest.mark.parametrize("field,value", [
    ("distance_km", "12.4"), ("distance_km", True), ("distance_km", []),
    ("distance_km", -0.01), ("distance_km", 200.01), ("distance_km", 400),
    ("hour", "9"), ("hour", True), ("hour", 9.0), ("hour", -1), ("hour", 24),
    ("hour", None), ("pickup_area", "west"), ("pickup_area", None),
    ("aggregator", "D"), ("aggregator", None), ("unexpected", "ignored?"),
])
def test_hard_errors_do_not_call_either_estimator(client, field, value):
    with patch.object(Runtime, "predict", side_effect=AssertionError("model called")), \
         patch.object(AreaFallback, "predict", side_effect=AssertionError("fallback called")):
        response = client.post("/predict", json={**BASE, field: value, "request_id": "hard"})
    assert_rejected(response, "hard", field)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_nonfinite_or_overflow_is_rejected(client, value):
    raw = json.dumps({**BASE, "distance_km": "NUMBER", "request_id": "nonfinite"}).replace('"NUMBER"', value)
    response = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert "eta_min" not in response.json()


@pytest.mark.parametrize("area", ["north", "center", "south"])
def test_explicit_null_uses_train_mean_without_calling_model(client, area, train_means, release_info):
    with patch.object(Runtime, "predict", side_effect=AssertionError("model called")):
        response = client.post("/predict", json={**BASE, "pickup_area": area,
                              "distance_km": None, "request_id": "fallback"})
    assert_success(response, "fallback", release_info, fallback=True, expected=round(train_means[area], 1))


@pytest.mark.parametrize("distance,hour", [(0, 0), (0.0, 23), (12.4, 9), (200, 23)])
def test_normal_and_boundary_values_do_not_call_fallback(client, distance, hour, release_info):
    with patch.object(AreaFallback, "predict", side_effect=AssertionError("fallback called")):
        response = client.post("/predict", json={**BASE, "distance_km": distance,
                              "hour": hour, "request_id": "normal"})
    assert_success(response, "normal", release_info, fallback=False)


@pytest.mark.parametrize("field,value", [("hour", 24), ("aggregator", "D"), ("pickup_area", None)])
def test_null_does_not_bypass_other_validation(client, field, value):
    with patch.object(Runtime, "predict", side_effect=AssertionError("model called")), \
         patch.object(AreaFallback, "predict", side_effect=AssertionError("fallback called")):
        response = client.post("/predict", json={**BASE, "distance_km": None, field: value, "request_id": "mixed"})
    assert_rejected(response, "mixed", field)


def test_log_matches_three_routes_and_does_not_echo_arbitrary_values(client, release_info):
    captured = io.StringIO()
    handler = logging.StreamHandler(captured)
    logger.addHandler(handler)
    try:
        cases = [
            ({**BASE, "request_id": "log-normal"}, 200),
            ({**BASE, "request_id": "log-fallback", "distance_km": None}, 200),
            ({**BASE, "request_id": "log-invalid", "distance_km": {"token": "not-for-log"}}, 422),
            ({k: v for k, v in {**BASE, "request_id": "log-missing"}.items() if k != "distance_km"}, 422),
        ]
        replies = []
        hashes = []
        for payload, expected_status in cases:
            raw = json.dumps(payload).encode("utf-8")
            response = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
            assert response.status_code == expected_status
            replies.append(response.json())
            hashes.append(hashlib.sha256(raw).hexdigest())
    finally:
        logger.removeHandler(handler)
    lines = captured.getvalue().splitlines()
    assert len(lines) == 4
    assert "not-for-log" not in captured.getvalue()
    normal, fallback, rejected, missing = records = [json.loads(line) for line in lines]
    for i, record in enumerate(records):
        assert record["request_id"] == replies[i]["request_id"]
        assert record["request_body_sha256"] == hashes[i]
        assert record["http_status"] == cases[i][1]
        assert record["log_schema_version"] == 1
        for key in ("model_version", "code_version", "data_version"):
            assert record[key] == release_info[key]
        assert record["eta_min"] == replies[i].get("eta_min")
    assert normal["reason"] is None and normal["fallback_used"] is False
    assert normal["fallback_version"] is None and normal["inference_ms"] >= 0
    assert normal["model_input_sha256"]
    assert fallback["reason"] == "missing_distance" and fallback["fallback_used"] is True
    assert fallback["fallback_version"] == release_info["fallback_version"]
    assert fallback["input"]["distance_km"] is None
    assert fallback["latency_ms"] >= 0
    for record in (fallback, rejected, missing):
        assert record["model_input_sha256"] is None and record["inference_ms"] is None
    for record in (rejected, missing):
        assert record["reason"] == "validation_error" and record["fallback_used"] is False
        assert record["fallback_version"] is None and record["eta_min"] is None
    assert rejected["input"]["distance_km"] == "<invalid>"
    assert "distance_km" not in missing["input"]


@pytest.mark.parametrize("problem", ["missing", "changed_bytes", "malformed", "data_version", "train_rows",
                                    "baseline_version", "training_source_sha256", "missing_area", "nan", "bool", "negative"])
def test_invalid_fallback_artifact_blocks_runtime(tmp_path, problem):
    for name in ("model.joblib", "build-info.json", "baseline.json"):
        shutil.copy2(ARTIFACTS / name, tmp_path / name)
    path = tmp_path / "baseline.json"
    meta_path = tmp_path / "build-info.json"
    if problem == "missing":
        path.unlink()
    elif problem == "changed_bytes":
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        info = json.loads(path.read_text(encoding="utf-8"))
        if problem == "malformed":
            raw = b"not json"
        else:
            if problem in ("data_version", "baseline_version", "training_source_sha256"):
                info[problem] = "different"
            elif problem == "train_rows":
                info[problem] += 1
            elif problem == "missing_area":
                del info["means_min"]["north"]
            else:
                info["means_min"]["north"] = {"nan": float("nan"), "bool": True, "negative": -1}[problem]
            raw = json.dumps(info).encode("utf-8")
        path.write_bytes(raw)
        # Даже при согласованном новом хеше проверяем содержание и происхождение.
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["fallback_artifact_sha256"] = hashlib.sha256(raw).hexdigest()
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with patch("service.inference.joblib.load", side_effect=AssertionError("deserialized before validation")):
        with pytest.raises(RuntimeError, match="baseline|Baseline|запасного"):
            load_runtime(tmp_path)


@pytest.mark.parametrize("name,builder", [("v1", build_pipeline), (BAD_VERSION, build_no_distance_pipeline)])
def test_candidate_and_preflight_use_their_own_training_part(tmp_path, name, builder):
    # Малый синтетический fixture: отличающийся от основного выпуска train.
    x = pd.DataFrame([{**BASE, "pickup_area": area, "aggregator": agg, "distance_km": i + 1.0}
                      for i, area in enumerate(("north", "center", "south"))
                      for agg in ("A", "B", "C")], columns=FEATURES)
    y = np.array([10, 11, 12, 20, 21, 22, 30, 31, 32], dtype=float)
    manifest = {"dataset_version": "test-own-train", "data_file_sha256": "fixture"}
    info = save_candidate(tmp_path, builder(), x, y, manifest, name, ROOT / "training/candidates.py")
    runtime = load_runtime(tmp_path)
    assert info["train_rows"] == 9
    assert runtime.fallback.predict("center") == 21.0
    assert runtime.info["model_version"] == name
    assert runtime.info["data_version"] == "test-own-train"


def test_historical_broken_adapter_keeps_null_rejection():
    from tests.test_s01 import _load_broken
    with TestClient(_load_broken()) as client:
        assert_rejected(client.post("/predict", json={**BASE, "distance_km": None, "request_id": "legacy"}),
                        "legacy", "distance_km")
