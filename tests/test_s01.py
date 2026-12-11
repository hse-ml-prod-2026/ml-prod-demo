"""Быстрые локальные проверки. Доказательство именно Docker/HTTP – parity_http.py."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from data.generate import load_config
from service.app import app as good_app
from service.inference import load_runtime

ROOT = Path(__file__).resolve().parents[1]


def _load_broken():
    spec = importlib.util.spec_from_file_location("educational_broken_app", ROOT / "experiments" / "parity-bug" / "broken_app.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.app


def _samples():
    return [json.loads(line) for line in (ROOT/"golden/inputs.jsonl").read_text().splitlines()]


def _expected():
    return {d["request_id"]:d["eta_min"] for d in [json.loads(line) for line in
        (ROOT/"golden/expected.jsonl").read_text().splitlines()]}


def test_only_historical_generator_visible():
    cfg = load_config(ROOT / "data/config.yaml")
    assert list(cfg["scenarios"]) == ["historical"]
    with (ROOT/"data/generated/historical.csv").open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 36000
    assert Counter(row["dataset_split"] for row in rows) == {"train":21600,"holdout":7200,"reserve":7200}


def test_data_and_model_integrity():
    manifest = json.loads((ROOT/"data/generated/manifest.json").read_text())
    assert hashlib.sha256((ROOT/"data/generated/historical.csv").read_bytes()).hexdigest() == manifest["data_file_sha256"]
    runtime = load_runtime(ROOT/"artifacts")
    assert runtime.info["train_rows"] == 21600
    assert runtime.info["model_version"] == "v1"
    assert runtime.info["data_version"] == manifest["dataset_version"]


def test_golden_covers_contract():
    samples = _samples()
    assert len(samples) == 20
    assert Counter(s["aggregator"] for s in samples) == {"A":7,"B":7,"C":6}
    assert {s["pickup_area"] for s in samples} == {"north","center","south"}
    assert {s["hour"] for s in samples} >= {0,23}
    assert {s["distance_km"] for s in samples} >= {0,200}


def test_good_http_asgi_20_from_20():
    expected = _expected()
    with TestClient(good_app) as client:
        assert client.get("/health").json()["status"] == "ok"
        for row in _samples():
            reply = client.post("/predict", json=row)
            assert reply.status_code == 200
            body = reply.json()
            assert abs(body["eta_min"] - expected[row["request_id"]]) < 0.050000001
            assert body["request_id"] == row["request_id"]
            assert body["fallback_used"] is False


def test_broken_http_asgi_six_from_twenty():
    expected = _expected()
    matches=[]
    with TestClient(_load_broken()) as client:
        for row in _samples():
            resp=client.post("/predict",json=row)
            assert resp.status_code==200
            matches.append(abs(resp.json()["eta_min"]-expected[row["request_id"]]) <= 0.050000001)
    assert sum(matches) == 6
    assert [row["aggregator"] for row,ok in zip(_samples(),matches) if ok] == ["C"]*6


def test_request_id_and_basic_validation():
    with TestClient(good_app) as client:
        payload={"distance_km":0,"hour":23,"pickup_area":"center","aggregator":"A"}
        good = client.post("/predict",json=payload)
        assert good.status_code==200 and good.json()["fallback_used"] is False
        assert good.json()["request_id"]
        bad = client.post("/predict",json={**payload,"aggregator":"D","request_id":"wrong-agg"})
        assert bad.status_code==422 and bad.json()["request_id"]=="wrong-agg"
        # S03 разрешает явный null, но по-прежнему требует ключ distance_km.
        missing = {key: value for key, value in payload.items() if key != "distance_km"}
        assert client.post("/predict", json=missing).status_code == 422
        assert client.post("/predict",json={**payload,"hour":24}).status_code==422
        assert client.post("/predict",json={**payload,"hour":"9"}).status_code==422
        assert client.post("/predict",json={**payload,"hour":True}).status_code==422
        assert client.post("/predict",json={**payload,"distance_km":True}).status_code==422


def test_model_cannot_be_loaded_after_artifact_tamper(tmp_path):
    from service.inference import load_runtime
    model=(ROOT/"artifacts/model.joblib").read_bytes()
    info=(ROOT/"artifacts/build-info.json").read_bytes()
    (tmp_path/"model.joblib").write_bytes(model[:-1]+bytes([model[-1]^1]))
    (tmp_path/"build-info.json").write_bytes(info)
    with pytest.raises(RuntimeError,match="SHA-256"):
        load_runtime(tmp_path)


def test_golden_checksums_are_frozen():
    info = json.loads((ROOT/"artifacts/build-info.json").read_text())
    for path, key in ((ROOT/"golden/inputs.jsonl","golden_inputs_sha256"),
                      (ROOT/"golden/expected.jsonl","golden_expected_sha256")):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info[key]


def test_http_client_detects_modified_golden(tmp_path):
    """Проверка фикстуры до HTTP, независимо от состояния сервера."""
    from tests.parity_http import parity_check
    fake=tmp_path/"golden.jsonl"
    fake.write_bytes((ROOT/"golden/expected.jsonl").read_bytes()+b"\n")
    with pytest.raises(ValueError,match="утвержденному SHA-256"):
        parity_check("http://127.0.0.1:1", ROOT/"golden/inputs.jsonl", fake,
                     ROOT/"artifacts/build-info.json")


def test_train_does_not_overwrite_expected_by_default(tmp_path):
    from training.train import train
    expected = tmp_path/"golden.jsonl"
    expected.write_text('{"request_id":"gold-001","eta_min":999.0}\n',encoding="utf-8")
    with pytest.raises(ValueError,match="Длина эталонного набора"):
        train(historical=ROOT/"data/generated/historical.csv",
              manifest_path=ROOT/"data/generated/manifest.json",
              artifact_dir=tmp_path/"artifacts", golden_inputs=ROOT/"golden/inputs.jsonl",
              golden_expected=expected)
    assert expected.read_text() == '{"request_id":"gold-001","eta_min":999.0}\n'


def test_source_modified_after_build_cannot_start(tmp_path):
    from service.inference import load_runtime
    source = tmp_path / "service"
    source.mkdir()
    for p in (ROOT/"service").glob("*.py"):
        (source/p.name).write_bytes(p.read_bytes())
    (source/"app.py").write_bytes((source/"app.py").read_bytes()+b"\n# modification\n")
    with pytest.raises(RuntimeError,match="Изменен код"):
        load_runtime(ROOT/"artifacts", source_root=tmp_path)


def test_generator_byte_reproducibility(tmp_path):
    from data.generate import load_config, generate_rows, CSV_FIELDS
    cfg = load_config(ROOT/"data/config.yaml")
    out=tmp_path/"historical.csv"
    with out.open("w", encoding="utf-8", newline="") as fp:
        writer=csv.DictWriter(fp, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(generate_rows(cfg))
    assert hashlib.sha256(out.read_bytes()).hexdigest() == hashlib.sha256(
        (ROOT/"data/generated/historical.csv").read_bytes()).hexdigest()


def test_golden_approval_is_independent_of_build_info(tmp_path):
    """Переписанные вместе golden-файл и build-info не отменяют отдельный утвержденный хеш."""
    from tests.parity_http import parity_check
    original = ROOT / "golden/expected.jsonl"
    new_path = tmp_path / "expected.jsonl"
    rows = [json.loads(x) for x in original.read_text(encoding="utf-8").splitlines()]
    rows[0]["eta_min"] += 1.0
    new_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    meta = json.loads((ROOT/"artifacts/build-info.json").read_text(encoding="utf-8"))
    meta["golden_expected_sha256"] = hashlib.sha256(new_path.read_bytes()).hexdigest()
    fake_info = tmp_path / "build-info.json"
    fake_info.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="утвержденному SHA-256"):
        parity_check("http://127.0.0.1:1", ROOT/"golden/inputs.jsonl", new_path, fake_info)


def test_runtime_rejects_incompatible_sklearn_before_unpickling(tmp_path):
    from service.inference import load_runtime
    meta = json.loads((ROOT/"artifacts/build-info.json").read_text(encoding="utf-8"))
    meta["runtime_packages"]["scikit-learn"] = "0.0.1"
    (tmp_path/"build-info.json").write_text(json.dumps(meta), encoding="utf-8")
    (tmp_path/"model.joblib").write_bytes((ROOT/"artifacts/model.joblib").read_bytes())
    with pytest.raises(RuntimeError, match="scikit-learn"):
        load_runtime(tmp_path)


def test_http_log_stdout_and_validation_consistency():
    import io
    import logging
    from service.app import logger
    captured = io.StringIO()
    handler = logging.StreamHandler(captured)
    logger.addHandler(handler)
    try:
        with TestClient(good_app) as client:
            valid = {"request_id": "audit-log-01", "distance_km": 12.4,
                     "hour": 9, "pickup_area": "center", "aggregator": "B"}
            assert client.post("/predict", json=valid).status_code == 200
            invalid = {**valid, "aggregator": "D", "request_id": "audit-error-01"}
            reply = client.post("/predict", json=invalid)
            assert reply.status_code == 422
            assert reply.json()["request_id"] == "audit-error-01"
            assert client.post("/predict", json={**valid, "request_id": "a\nb"}).status_code == 422
    finally:
        logger.removeHandler(handler)
    records = [json.loads(line) for line in captured.getvalue().splitlines()]
    assert len(records) >= 3
    assert any(r["request_id"] == "audit-log-01" and r["http_status"] == 200 for r in records)
    assert any(r["request_id"] == "audit-error-01" and r["http_status"] == 422 for r in records)
    assert all("observed_at" in r and "request_body_sha256" in r for r in records)


def test_broken_app_reuses_validation_error_handler():
    with TestClient(_load_broken()) as client:
        invalid = {"request_id": "audit-broken", "distance_km": 3.1,
                   "hour": 24, "pickup_area": "center", "aggregator": "B"}
        resp = client.post("/predict", json=invalid)
        assert resp.status_code == 422
        assert resp.json()["request_id"] == "audit-broken"
        assert isinstance(resp.json()["detail"], list)


def test_runtime_path_independent_of_current_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with TestClient(good_app) as client:
        assert client.get("/health").status_code == 200


def test_golden_is_raw_prediction_not_rounded():
    expected = _expected()
    assert any(value != round(value, 1) for value in expected.values())
    from tests.parity_http import check_approved_files
    check_approved_files(ROOT/"golden/inputs.jsonl", ROOT/"golden/expected.jsonl")
