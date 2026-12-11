"""S03: семь читаемых HTTP-тестов контракта. Запускаются явно, не входят в tests/.

Сначала запустите штатный сервис S03 (см. README в этой папке).
Эти тесты не обучают модели, не читают holdout и не выпускают Git-тег.
"""
from pathlib import Path
import hashlib
import json
import os
from urllib.parse import urlsplit

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
VALID_REQUEST = {
    "distance_km": 12.4, "hour": 9,
    "pickup_area": "center", "aggregator": "B",
}


def test_wrong_type(client):
    response = client.post("/predict", json={**VALID_REQUEST,
                           "distance_km": "12.4", "request_id": "s03-demo-type"})
    assert_rejected(response, "s03-demo-type", "distance_km", "float_type")


def test_missing_field(client):
    payload = {key: value for key, value in VALID_REQUEST.items() if key != "distance_km"}
    response = client.post("/predict", json={**payload, "request_id": "s03-demo-missing"})
    assert_rejected(response, "s03-demo-missing", "distance_km", "missing")


def test_out_of_range(client):
    response = client.post("/predict", json={**VALID_REQUEST,
                           "distance_km": 400, "request_id": "s03-demo-range"})
    assert_rejected(response, "s03-demo-range", "distance_km", "less_than_equal")


def test_null_distance(client, release):
    response = client.post("/predict", json={**VALID_REQUEST,
                           "distance_km": None, "request_id": "s03-demo-null"})
    # Ожидание получено из сохранённой оценки по району, не из HTTP-ответа.
    expected = round(release["means_min"]["center"], 1)
    body = assert_success(response, "s03-demo-null", release)
    assert body["fallback_used"] is True
    assert body["eta_min"] == expected


def test_unknown_aggregator(client):
    response = client.post("/predict", json={**VALID_REQUEST,
                           "aggregator": "D", "request_id": "s03-demo-category"})
    assert_rejected(response, "s03-demo-category", "aggregator", "literal_error")


def test_normal_distance(client, release):
    response = client.post("/predict", json={**VALID_REQUEST, "request_id": "s03-demo-normal"})
    body = assert_success(response, "s03-demo-normal", release)
    assert body["fallback_used"] is False
    assert body["eta_min"] == 31.0  # Округление утверждённого golden gold-008.


def test_zero_distance(client, release):
    response = client.post("/predict", json={**VALID_REQUEST,
                           "distance_km": 0, "request_id": "s03-demo-zero"})
    body = assert_success(response, "s03-demo-zero", release)
    assert body["fallback_used"] is False  # Ноль пока разрешён: это НЕ None.
    assert body["eta_min"] == 4.7  # Контрольный прогноз неизменной v1 S02.


# --- Общие проверки и подготовка клиента. Разбираем только по необходимости. ---
def assert_rejected(response, request_id, field, error_type):
    body = response.json()
    print(f"\n{request_id}: HTTP {response.status_code}; {body}")
    assert response.status_code == 422
    assert set(body) == {"request_id", "detail"}  # В ответе нет прогноза.
    assert body["request_id"] == request_id
    assert any(e["loc"] == ["body", field] and e["type"] == error_type for e in body["detail"])


def assert_success(response, request_id, release):
    body = response.json()
    print(f"\n{request_id}: HTTP {response.status_code}; {body}")
    assert response.status_code == 200
    assert set(body) == {"request_id", "eta_min", "model_version", "code_version", "data_version", "fallback_used"}
    assert body["request_id"] == request_id
    assert type(body["eta_min"]) in (int, float)
    assert all(body[k] == release[k] for k in ("model_version", "code_version", "data_version"))
    return body


@pytest.fixture(scope="session")
def release():
    # Проверяем локальные метаданные именно штатной сборки, не отчёт преподавателя.
    folder = ROOT / "artifacts"
    info = json.loads((folder / "build-info.json").read_text(encoding="utf-8"))
    raw = (folder / "baseline.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == info["fallback_artifact_sha256"]
    baseline = json.loads(raw)
    assert info["model_version"] == "v1" and info["code_version"].startswith("s03+")
    assert baseline["baseline_version"] == info["fallback_version"] == "area-mean-v1"
    assert baseline["data_version"] == info["data_version"]
    return {**info, "means_min": baseline["means_min"]}


@pytest.fixture(scope="session")
def client(release):
    url = os.environ.get("S03_URL", "http://127.0.0.1:8000")
    parsed = urlsplit(url)
    assert (parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost")
            and parsed.port and parsed.username is None and parsed.password is None
            and parsed.path in ("", "/") and not parsed.query and not parsed.fragment), "Нужен локальный HTTP-сервис"
    with httpx.Client(base_url=url, timeout=5, trust_env=False) as session:
        health = session.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_version": release["model_version"]}
        yield session
