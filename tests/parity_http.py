"""Независимая HTTP-проверка S01: эталон не вычисляется из кода сервиса."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import httpx

APPROVED_EXPECTED_SHA256 = "4cb0d5a37c12ab888500674e374322026b24e572df52ad359ccaede4feedb45a"
APPROVED_INPUTS_SHA256 = "27af8ccd2be44f6b785f4cf2876cef0eec77febd30fa2c53b4d9467bf930b801"
ROOT = Path(__file__).resolve().parents[1]
VERSION_FIELDS = ("model_version", "code_version", "data_version")
RESPONSE_FIELDS = set(VERSION_FIELDS) | {"request_id", "eta_min", "fallback_used"}


def check_approved_files(inputs_path: Path, expected_path: Path) -> None:
    if hashlib.sha256(inputs_path.read_bytes()).hexdigest() != APPROVED_INPUTS_SHA256:
        raise ValueError("Входной golden-файл не соответствует независимо утвержденному SHA-256")
    if hashlib.sha256(expected_path.read_bytes()).hexdigest() != APPROVED_EXPECTED_SHA256:
        raise ValueError("Ожидаемые golden-ответы не соответствуют независимо утвержденному SHA-256")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def expected_versions(build_info_path: Path, variant: str) -> dict[str, str]:
    info = json.loads(build_info_path.read_text(encoding="utf-8"))
    versions = {key: info[key] for key in VERSION_FIELDS}
    if not all(isinstance(v, str) and v.strip() for v in versions.values()):
        raise ValueError("Некорректные версии в локальном build-info.json")
    if variant == "broken":
        source = ROOT / "experiments/parity-bug/broken_app.py"
        versions["code_version"] = "s01-broken+" + hashlib.sha256(source.read_bytes()).hexdigest()[:8]
    elif variant != "good":
        raise ValueError("Неизвестный вариант сборки")
    return versions


def parity_check(base_url: str, inputs_path: Path, expected_path: Path,
                 build_info_path: Path = ROOT / "artifacts/build-info.json", timeout: float = 8.0,
                 *, variant: str = "good", transport: httpx.BaseTransport | None = None) -> dict:
    check_approved_files(inputs_path, expected_path)
    info = json.loads(build_info_path.read_text(encoding="utf-8"))
    versions_expected = expected_versions(build_info_path, variant)
    for path, key in ((inputs_path, "golden_inputs_sha256"), (expected_path, "golden_expected_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != info[key]:
            raise ValueError(f"Контрольная сумма {path} отличается от зафиксированной в build-info.json")
    samples = read_jsonl(inputs_path)
    expected = read_jsonl(expected_path)
    expected_by_id = {row["request_id"]: row for row in expected}
    if (len(samples) != 20 or len(expected) != 20 or len(expected_by_id) != 20
            or {row["request_id"] for row in samples} != set(expected_by_id)):
        raise ValueError("Эталон обязан содержать 20 уникальных пар вход/ответ")
    failures = []
    versions = set()
    with httpx.Client(base_url=base_url, timeout=timeout, transport=transport, trust_env=False) as client:
        health = client.get("/health")
        if health.status_code != 200:
            raise ValueError(f"Сервис не готов: /health HTTP {health.status_code}")
        status = health.json()
        if (not isinstance(status, dict) or status.get("status") != "ok"
                or status.get("model_version") != versions_expected["model_version"]):
            raise ValueError("Сервис не готов: неверный ответ /health или версия модели")
        if (status.get("WARNING") == "INTENTIONALLY_BROKEN_DO_NOT_DEPLOY") != (variant == "broken"):
            raise ValueError("/health не соответствует выбранному варианту сервиса")
        for row in samples:
            request_id = row["request_id"]
            def fail(kind: str, message: str) -> None:
                failures.append({"request_id": request_id, "kind": kind, "message": message})
            try:
                reply = client.post("/predict", json=row)
                if reply.status_code != 200:
                    fail("contract", f"HTTP {reply.status_code}")
                    continue
                payload = reply.json()
            except (httpx.HTTPError, ValueError) as exc:
                fail("contract", f"Некорректный HTTP/JSON: {exc}")
                continue
            if not isinstance(payload, dict) or set(payload) != RESPONSE_FIELDS:
                fail("contract", "неверный набор полей ответа")
                continue
            if any(not isinstance(payload[k], str) or not payload[k].strip() for k in VERSION_FIELDS):
                fail("contract", "версии должны быть непустыми строками")
                continue
            versions.add(tuple(payload[k] for k in VERSION_FIELDS))
            if any(payload[k] != versions_expected[k] for k in VERSION_FIELDS):
                fail("contract", "версии не соответствуют ожидаемой сборке")
                continue
            if payload["request_id"] != request_id or payload["fallback_used"] is not False:
                fail("contract", "неверный request_id или fallback_used")
                continue
            actual = payload["eta_min"]
            if type(actual) not in (int, float):
                fail("contract", "eta_min должен быть конечным JSON-числом")
                continue
            try:
                finite = math.isfinite(actual)
            except OverflowError:
                finite = False
            if not finite:
                fail("contract", "eta_min должен быть конечным JSON-числом")
                continue
            golden = expected_by_id[request_id]["eta_min"]
            if abs(actual - golden) > 0.050000001:
                fail("prediction", f"эталон {golden:.6f}, HTTP {actual:.1f}")
    return {"total": len(samples), "passed": len(samples) - len(failures), "failed": len(failures),
            "failures": failures, "versions": sorted(versions), "variant": variant}


def main() -> int:
    cli = argparse.ArgumentParser(description="HTTP-тест совпадения S01")
    cli.add_argument("--url", default="http://127.0.0.1:8000")
    cli.add_argument("--inputs", type=Path, default=ROOT / "golden/inputs.jsonl")
    cli.add_argument("--expected", type=Path, default=ROOT / "golden/expected.jsonl")
    cli.add_argument("--build-info", type=Path, default=ROOT / "artifacts/build-info.json",
                     help="Доверенная локальная запись сборки (обязательна; по умолчанию artifacts/build-info.json)")
    cli.add_argument("--variant", choices=("good", "broken"), default="good",
                     help="Проверять код отдельного учебного дефектного адаптера; расхождения всё равно означают отказ")
    args = cli.parse_args()
    try:
        result = parity_check(args.url, args.inputs, args.expected, args.build_info, variant=args.variant)
    except (OSError, ValueError, KeyError, TypeError, httpx.HTTPError) as exc:
        print(f"Проверка не выполнена: {exc}")
        return 2
    print(f"HTTP {args.url}: совпало {result['passed']}/{result['total']}, разошлось {result['failed']}")
    print(f"Версии ответов: {result['versions']}")
    for item in result["failures"][:5]:
        print(f"  {item['request_id']}: {item['message']}")
    if any(item["kind"] == "contract" for item in result["failures"]):
        return 2
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
