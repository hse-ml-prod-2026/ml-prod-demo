"""Регрессии HTTP-клиента: ложный успех запрещён даже при совпавших числах."""
import json
from pathlib import Path

import httpx
import pytest

from tests.parity_http import expected_versions, main, parity_check, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "golden/inputs.jsonl"
EXPECTED = ROOT / "golden/expected.jsonl"
INFO = ROOT / "artifacts/build-info.json"


def run_mock(*, change=lambda p: p, health_change=lambda p: p, variant="good", status=200):
    versions = expected_versions(INFO, variant)
    golden = {r["request_id"]: r["eta_min"] for r in read_jsonl(EXPECTED)}
    def handler(request):
        if request.url.path == "/health":
            body = {"status": "ok", "model_version": versions["model_version"]}
            if variant == "broken":
                body["WARNING"] = "INTENTIONALLY_BROKEN_DO_NOT_DEPLOY"
            return httpx.Response(200, json=health_change(body))
        rid = json.loads(request.content)["request_id"]
        body = change({"request_id": rid, "eta_min": round(golden[rid], 1),
                       "fallback_used": False, **versions})
        # json.dumps намеренно позволяет воспроизвести невалидные NaN/Infinity.
        return httpx.Response(status, content=json.dumps(body), headers={"Content-Type": "application/json"})
    return parity_check("http://test", INPUTS, EXPECTED, INFO, variant=variant,
                        transport=httpx.MockTransport(handler))


def test_valid_responses():
    assert run_mock()["passed"] == 20


@pytest.mark.parametrize("change", [
    lambda p: {k: v for k, v in p.items() if not k.endswith("_version")},
    lambda p: {**p, "model_version": "wrong"},
    lambda p: {**p, "code_version": "wrong"},
    lambda p: {**p, "data_version": "wrong"},
    lambda p: {**p, "model_version": []},
    lambda p: {**p, "eta_min": "NaN"},
    lambda p: {**p, "eta_min": float("nan")},
    lambda p: {**p, "eta_min": float("inf")},
    lambda p: {**p, "eta_min": str(p["eta_min"])},
    lambda p: {**p, "eta_min": True},
    lambda p: {k: v for k, v in p.items() if k != "eta_min"},
    lambda p: {**p, "fallback_used": 0},
    lambda p: {**p, "request_id": "wrong"},
    lambda p: [p],
])
def test_invalid_contract(change):
    result = run_mock(change=change)
    assert result["passed"] == 0
    assert all(f["kind"] == "contract" for f in result["failures"])


@pytest.mark.parametrize("health_change", [lambda p: {**p, "status": "failed"},
                                           lambda p: {**p, "model_version": "wrong"},
                                           lambda p: {"status": "ok"}])
def test_bad_health(health_change):
    with pytest.raises(ValueError, match="не готов"):
        run_mock(health_change=health_change)


def test_prediction_mismatch_distinguished_from_contract():
    result = run_mock(change=lambda p: {**p, "eta_min": p["eta_min"] + 10})
    assert result["passed"] == 0
    assert all(f["kind"] == "prediction" for f in result["failures"])


def test_http_error_is_not_success():
    assert run_mock(status=422)["passed"] == 0


def test_broken_variant_expected_code_not_bypassed():
    assert run_mock(variant="broken")["passed"] == 20
    assert run_mock(variant="broken", change=lambda p: {**p, "code_version": expected_versions(INFO, "good")["code_version"]})["passed"] == 0


@pytest.mark.parametrize("kind,code", [(None, 0), ("prediction", 1), ("contract", 2)])
def test_cli_never_passes_mismatch(monkeypatch, kind, code):
    import tests.parity_http as parity
    monkeypatch.setattr("sys.argv", ["parity_http", "--variant", "broken"])
    monkeypatch.setattr(parity, "parity_check", lambda *a, **kw: {
        "passed": 20 if kind is None else 19, "total": 20, "failed": int(kind is not None),
        "versions": [], "failures": [] if kind is None else [{"request_id": "r", "kind": kind, "message": "bad"}]})
    assert main() == code
