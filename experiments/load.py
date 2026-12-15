"""S04: воспроизводимый открытый поток HTTP-запросов к штатному сервису S03."""
from __future__ import annotations

import argparse
import asyncio
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
HOLDOUT_ROWS = 7200
VERSION_FIELDS = ("model_version", "code_version", "data_version")
RESPONSE_FIELDS = set(VERSION_FIELDS) | {"request_id", "eta_min", "fallback_used"}
BUDGET_MS = 300
TIMEOUT_S = 2.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def local_url(url: str) -> str:
    p = urlsplit(url)
    if (p.scheme != "http" or p.hostname not in ("127.0.0.1", "localhost")
            or not p.port or p.username is not None or p.password is not None
            or p.path not in ("", "/") or p.query or p.fragment):
        raise ValueError("Нужен локальный HTTP-сервис с явным портом")
    return url.rstrip("/")


def load_profile(path: Path) -> list[dict]:
    """Только четыре признака holdout; цель и признаки reserve не используются."""
    profile = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["dataset_split"] != "holdout":
                continue
            if not 55 <= int(row["day_index"]) <= 72:
                raise ValueError("День записи holdout вне диапазона 55–72")
            distance, hour = float(row["distance_km"]), int(row["hour"])
            if (not 0 <= distance <= 200 or not 0 <= hour <= 23
                    or row["pickup_area"] not in ("north", "center", "south")
                    or row["aggregator"] not in ("A", "B", "C")):
                raise ValueError("Некорректный признак holdout")
            profile.append({"distance_km": distance, "hour": hour,
                            "pickup_area": row["pickup_area"], "aggregator": row["aggregator"]})
    if len(profile) != HOLDOUT_ROWS:
        raise ValueError(f"Ожидалось {HOLDOUT_ROWS} строк holdout, найдено {len(profile)}")
    random.Random(SEED).shuffle(profile)
    # Ровно 5% полного профиля — искусственно заданный поток явных null.
    # Остальные признаки, включая числовые нули, не изменяем.
    for i in range(19, len(profile), 20):
        profile[i]["distance_km"] = None
    return profile


def check_source(history: Path, manifest: Path, build_info: Path) -> tuple[dict, str]:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    info = json.loads(build_info.read_text(encoding="utf-8"))
    history_sha = sha256(history)
    if history_sha != data["data_file_sha256"] or history_sha != info["training_data_sha256"]:
        raise ValueError("CSV не соответствует manifest и build-info")
    if data["dataset_version"] != info["data_version"]:
        raise ValueError("Версии данных расходятся")
    versions = {key: info[key] for key in VERSION_FIELDS}
    if (not all(isinstance(v, str) and v.strip() for v in versions.values())
            or versions["model_version"] != "v1" or not versions["code_version"].startswith("s03+")):
        raise ValueError("Нужна штатная сборка v1 с кодом S03")
    return versions, history_sha


def percentile(values: list[float], q: float) -> float | None:
    """Метод ближайшего ранга: элемент с номером ceil(q*n), начиная с 1."""
    return sorted(values)[math.ceil(q * len(values)) - 1] if values else None


def check_response(response: httpx.Response, payload: dict, versions: dict) -> str:
    if response.status_code != 200:
        return "http_error"
    try:
        body = response.json()
        if (not isinstance(body, dict) or set(body) != RESPONSE_FIELDS
                or body["request_id"] != payload["request_id"]
                or body["fallback_used"] is not (payload["distance_km"] is None)
                or any(body[k] != versions[k] for k in VERSION_FIELDS)
                or type(body["eta_min"]) not in (int, float)
                or not math.isfinite(body["eta_min"])):
            return "invalid_response"
    except (ValueError, OverflowError):
        return "invalid_response"
    return "ok"


async def send_one(client: httpx.AsyncClient, payload: dict, versions: dict,
                   origin: float, offset: float, duration: float, max_lag: float) -> dict:
    loop = asyncio.get_running_loop()
    started = loop.time() - origin
    lag = max(0.0, started - offset)
    row = {"request_id": payload["request_id"], "scheduled_s": offset,
           "start_s": None, "end_s": None, "lag_ms": lag * 1000,
           "latency_ms": None, "http_status": None,
           "expected_fallback": payload["distance_km"] is None}
    # Запоздавшие слоты не догоняем пачкой: это изменило бы профиль прихода.
    if lag > max_lag or started >= duration:
        return {**row, "outcome": "skipped"}
    row["start_s"] = started
    try:
        # Внешний дедлайн ограничивает всю операцию, а не каждый этап HTTP отдельно.
        async with asyncio.timeout(TIMEOUT_S):
            response = await client.post("/predict", json=payload)
        row["http_status"] = response.status_code
        outcome = check_response(response, payload, versions)
    except httpx.PoolTimeout:
        outcome = "pool_timeout"  # Ограничение самого генератора.
    except (TimeoutError, httpx.TimeoutException):
        outcome = "timeout"
    except httpx.HTTPError:
        outcome = "network_error"
    ended = loop.time() - origin
    return {**row, "end_s": ended, "latency_ms": (ended - started) * 1000,
            "outcome": outcome}


async def run_phase(client: httpx.AsyncClient, profile: list[dict], versions: dict,
                    rate: int, duration: int, prefix: str) -> dict:
    """Каждый слот назначается по часам, независимо от предыдущего ответа."""
    loop = asyncio.get_running_loop()
    origin = loop.time()
    started_at = utc_now()
    tasks = []
    max_lag = min(0.100, 1 / rate)
    for i in range(rate * duration):
        offset = i / rate
        await asyncio.sleep(max(0, origin + offset - loop.time()))
        payload = {**profile[i], "request_id": f"{prefix}-{i:05d}"}
        tasks.append(asyncio.create_task(send_one(client, payload, versions, origin,
                                                   offset, duration, max_lag)))
    # Окно фиксировано. Поздние ответы не теряются, но не попадают в throughput окна.
    await asyncio.sleep(max(0, origin + duration - loop.time()))
    rows = await asyncio.gather(*tasks)
    finished_at = utc_now()
    return {"started_at_utc": started_at, "finished_at_utc": finished_at,
            "window_s": duration, "max_lag_ms": max_lag * 1000,
            "max_drain_s": max(0.0, loop.time() - origin - duration),
            "profile_sha256": digest(profile[:rate * duration]),
            "summary": summarize(rows, duration, rate), "requests": rows}


def summarize(rows: list[dict], duration: int, rate: int) -> dict:
    outcomes = {key: 0 for key in ("ok", "http_error", "invalid_response", "timeout",
                                   "network_error", "pool_timeout", "skipped")}
    for row in rows:
        outcomes[row["outcome"]] += 1
    sent = [r for r in rows if r["start_s"] is not None]
    ok = [r for r in sent if r["outcome"] == "ok"]
    lags = [r["lag_ms"] for r in sent]
    latencies = [r["latency_ms"] for r in ok]
    p95_lag = percentile(lags, .95)
    p95 = percentile(latencies, .95)
    before_end = sum(r["end_s"] <= duration for r in sent)
    ok_before_end = sum(r["end_s"] <= duration for r in ok)
    errors = len(sent) - len(ok)
    # Допуск качества генератора фиксируем заранее для учебного измерения.
    lag_limit_ms = min(10, 500 / rate)
    valid = (len(rows) == rate * duration and len(sent) == len(rows)
             and outcomes["pool_timeout"] == 0 and p95_lag is not None and p95_lag <= lag_limit_ms)
    if not valid:
        verdict = "INVALID_GENERATOR"
    elif errors or p95 is None or p95 > BUDGET_MS:
        verdict = "FAIL"
    else:
        verdict = "PASS"
    return {"scheduled": len(rows), "started": len(sent), "ok": len(ok),
            "errors": errors, "unsent": outcomes["skipped"], "outcomes": outcomes,
            "error_pct_started": 100 * errors / len(sent) if sent else None,
            "actual_start_rps": len(sent) / duration,
            "completed_in_window": before_end, "success_in_window": ok_before_end,
            "success_rps_in_window": ok_before_end / duration,
            "pending_at_window_end": len(sent) - before_end,
            "scheduled_fallback": sum(r["expected_fallback"] for r in rows),
            "successful_fallback": sum(r["expected_fallback"] for r in ok),
            "p50_ms": percentile(latencies, .50), "p95_ms": p95,
            "p99_ms": percentile(latencies, .99), "start_lag_p95_ms": p95_lag,
            "start_lag_limit_ms": lag_limit_ms, "generator_valid": valid,
            "verdict": verdict}


async def run(url: str, profile: list[dict], versions: dict, rate: int,
              warmup: int, seconds: int) -> dict:
    run_id = uuid4().hex
    if not 1 <= rate <= 120 or min(warmup, seconds) < 1:
        raise ValueError("Нужны целые rate=1..120, warmup>0, seconds>0")
    if rate * (warmup + seconds) > len(profile):
        raise ValueError("Прогрев и измерение должны помещаться в профиль без повторов")
    # Размер пула больше ожидаемого 2-секундного числа запросов даже при 120 RPS.
    async with httpx.AsyncClient(base_url=local_url(url), trust_env=False,
                                 timeout=TIMEOUT_S,
                                 limits=httpx.Limits(max_connections=256,
                                                     max_keepalive_connections=128)) as client:
        health = await client.get("/health")
        if health.status_code != 200 or health.json() != {"status": "ok", "model_version": versions["model_version"]}:
            raise ValueError("Неверный /health штатной сборки")
        warm = await run_phase(client, profile[-rate * warmup:], versions,
                               rate, warmup, f"s04-{run_id}-w")
        measured = await run_phase(client, profile, versions,
                                   rate, seconds, f"s04-{run_id}-m")
    return {"schema_version": 1, "run_id": run_id, "url": url, "target_rps": rate,
            "versions": versions, "seed": SEED, "profile_sha256": digest(profile),
            "profile_rows": len(profile), "budget_p95_ms": BUDGET_MS,
            "timeout_s": TIMEOUT_S, "warmup": warm, "measurement": measured}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--rate", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--history", type=Path, default=ROOT / "data/generated/historical.csv")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/generated/manifest.json")
    parser.add_argument("--build-info", type=Path, default=ROOT / "artifacts/build-info.json")
    parser.add_argument("--output", type=Path, required=True, help="Новый JSON, существующий не перезаписывается")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Файл отчёта уже существует")
        versions, history_sha = check_source(args.history, args.manifest, args.build_info)
        profile = load_profile(args.history)
        result = asyncio.run(run(args.url, profile, versions, args.rate, args.warmup, args.seconds))
        result["history_sha256"] = history_sha
        result["build_info_sha256"] = sha256(args.build_info)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as fp:
            json.dump(result, fp, ensure_ascii=False, indent=2, allow_nan=False)
            fp.write("\n")
    except (OSError, ValueError, KeyError, TypeError, httpx.HTTPError) as exc:
        print(f"Прогон не выполнен: {exc}")
        return 2
    summary = result["measurement"]["summary"]
    print(json.dumps({"target_rps": args.rate, **summary}, ensure_ascii=False, indent=2))
    # FAIL — измеренный результат, а не ошибка запуска. Оркестратор продолжает серию.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
