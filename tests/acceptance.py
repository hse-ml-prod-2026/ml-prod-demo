"""S02: единая приёмка по меткам и поведенческим HTTP-проверкам.

Обычный pytest и --preflight не открывают holdout. --holdout требует
чистый Git-коммит, в котором зафиксированы условия и контрольные примеры.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import hashlib
from importlib.metadata import version
from itertools import islice
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import httpx
import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from data.generate import generate_rows, load_config
from service.inference import load_runtime
from service.schema import PredictionRequest
from training.baseline import (AREAS, BASELINE_PATH, BASELINE_VERSION, HISTORICAL,
                               MANIFEST, ROOT, fit_baseline, load_baseline,
                               predict_baseline, read_training)
from training.candidates import BAD_VERSION, build_no_distance_pipeline, save_candidate
from training.train import FEATURES, TARGET, build_pipeline, sha256_file

POLICY = ROOT / "docs/acceptance.yaml"
CASES = ROOT / "docs/acceptance-cases.json"
HOLDOUT_FREEZE = ROOT / "artifacts/acceptance/holdout-freeze.json"
PASS, FAIL, UNKNOWN = "PASS", "FAIL", "NOT_CONFIRMED"
RESPONSE_FIELDS = {"request_id", "eta_min", "model_version", "code_version", "data_version", "fallback_used"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def millis(values) -> np.ndarray:
    """Тысячные доли минуты; 5.000 и 5.001 различаются точно."""
    x = np.asarray(values, dtype=float)
    require(x.ndim == 1 and bool(np.isfinite(x).all()) and bool((np.abs(x) < 1e8).all()),
            "Ожидался одномерный вектор конечных чисел")
    scaled = x * 1000
    rounded = np.rint(scaled)
    require(bool(np.allclose(scaled, rounded, atol=1e-6, rtol=0)),
            "Точность значений превышает три десятичных знака")
    return rounded.astype(np.int64)


def round_response(values) -> np.ndarray:
    """Ровно то же округление, что в service.inference.Runtime.predict."""
    x = np.asarray(values, dtype=float)
    require(x.ndim == 1 and bool(np.isfinite(x).all()), "Некорректные прогнозы")
    return np.asarray([round(float(v), 1) for v in x])


def absolute_errors(actual, predicted) -> np.ndarray:
    a, p = millis(actual), millis(predicted)
    require(a.shape == p.shape, "Число прогнозов не совпадает с числом меток")
    return np.abs(a - p)


def metrics(errors: np.ndarray, boundary: int) -> dict:
    n = len(errors)
    k = int((errors > boundary).sum())  # строго больше, не >=
    return {"n": n, "large_errors": k, "e5_percent": 100 * k / n if n else None,
            "mae_min": float(errors.mean() / 1000) if n else None}


def load_policy(path: Path = POLICY) -> dict:
    p = yaml.safe_load(path.read_text(encoding="utf-8"))
    require(p["schema_version"] == 1 and p["baseline"] == BASELINE_VERSION
            and p["metric"] == {"name": "E5", "absolute_error_gt_min": 5,
                                "prediction_decimals": 1, "target_decimals": 3},
            "Неизвестная версия условий или метрики")
    s, b = p["slices"], p["behavior"]
    limits = s["required_max_e5_percent"]
    require(set(limits) == {"short", "long", "south/long"}, "Неожиданный набор обязательных срезов")
    require(all(type(v) is int and 0 <= v <= 100 for v in
                [p["max_e5_percent"], p["min_improvement_pp"], *limits.values()]),
            "Пороги должны быть целыми процентами / п.п. в диапазоне 0–100")
    require(type(s["min_count"]) is int and s["min_count"] > 0
            and 0 < s["long_trip_min_km"] <= 200, "Некорректные параметры срезов")
    require(b["dir"] == "nondecreasing" and b["cases"] == "docs/acceptance-cases.json"
            and 0 <= b["inv_tolerance_min"] < 1 and b["mft_max_error_min"] > 0,
            "Некорректные поведенческие условия")
    millis([b["inv_tolerance_min"], b["mft_max_error_min"]])
    return p


def load_cases(path: Path = CASES) -> dict:
    c = json.loads(path.read_text(encoding="utf-8"))
    require(c["schema_version"] == 1 and len(c["inv"]) == 2
            and len(c["dir"]) >= 3 and len(c["mft"]) >= 3, "Недостаточно поведенческих примеров")
    requests = c["inv"] + c["dir"] + [case["input"] for case in c["mft"]]
    for r in requests:
        require(set(r) == set(FEATURES + ["request_id"]) and bool(r["request_id"]),
                "Некорректный контрольный запрос")
        PredictionRequest.model_validate(r)
    require(len({r["request_id"] for r in requests}) == len(requests), "Повтор ID контрольного запроса")
    require(all(c["inv"][0][key] == c["inv"][1][key] for key in FEATURES),
            "INV должен менять только request_id")
    require(all(len({r[key] for r in c["dir"]}) == 1 for key in FEATURES if key != "distance_km")
            and all(a["distance_km"] < b["distance_km"] for a, b in zip(c["dir"], c["dir"][1:])),
            "DIR должен увеличивать только расстояние")
    require(all(type(case["expected_min"]) in (int, float) and case["expected_min"] > 0
                for case in c["mft"]), "Некорректная метка MFT")
    millis([case["expected_min"] for case in c["mft"]])
    return c


def slice_masks(x: pd.DataFrame, cutoff: float):
    """Обязательные и диагностические срезы; даже пустые группы остаются в отчёте."""
    short = x.distance_km.to_numpy() < cutoff
    long = ~short
    yield "all", np.ones(len(x), dtype=bool)
    yield "short", short
    yield "long", long
    for area in AREAS:
        mask = x.pickup_area.to_numpy() == area
        yield area, mask
        yield f"{area}/short", mask & short
        yield f"{area}/long", mask & long
    for agg in ("A", "B", "C"):
        yield f"aggregator/{agg}", x.aggregator.to_numpy() == agg
    for hour in range(24):
        yield f"hour/{hour}", x.hour.to_numpy() == hour


def threshold_check(check_id: str, result: dict, limit: int, min_count: int) -> dict:
    n, k = result["n"], result["large_errors"]
    if n < min_count:
        status, reason = UNKNOWN, f"n={n} < {min_count}"
    else:
        # Сравниваем целые числа, а не округлённые проценты в отчёте.
        status = PASS if 100 * k <= limit * n else FAIL
        reason = f"E5={100 * k / n:.4f}%; предел {limit}%"
    return {"id": check_id, "status": status, "reason": reason}


def statistical_checks(x: pd.DataFrame, actual, baseline, candidate, p: dict):
    require(len(x) == len(actual), "Размер выборки и меток различается")
    boundary = int(p["metric"]["absolute_error_gt_min"] * 1000)
    be = absolute_errors(actual, round_response(baseline))
    ce = absolute_errors(actual, round_response(candidate))
    rows = []
    by_name = {}
    for name, mask in slice_masks(x, p["slices"]["long_trip_min_km"]):
        row = {"slice": name, "baseline": metrics(be[mask], boundary),
               "candidate": metrics(ce[mask], boundary)}
        rows.append(row)
        by_name[name] = row
    overall = by_name["all"]
    n, kb, kc = len(x), overall["baseline"]["large_errors"], overall["candidate"]["large_errors"]
    checks = [threshold_check("overall", overall["candidate"], p["max_e5_percent"], 1)]
    gain = Fraction(100 * (kb - kc), n) if n else None
    limit = p["min_improvement_pp"]
    checks.append({"id": "baseline_gain", "status": UNKNOWN if gain is None else PASS if gain >= limit else FAIL,
                   "reason": "Нет данных" if gain is None else f"Выигрыш {float(gain):.4f} п.п.; минимум {limit} п.п."})
    for name, max_percent in p["slices"]["required_max_e5_percent"].items():
        check = threshold_check(f"slice/{name}", by_name[name]["candidate"], max_percent, p["slices"]["min_count"])
        checks.append(check)
        by_name[name]["requirement"] = {"max_e5_percent": max_percent, "min_count": p["slices"]["min_count"], **check}
    return rows, checks


@contextmanager
def local_client(artifact_dir: Path):
    """HTTP через ASGI внутри процесса. Не выдаём его за сеть/Docker."""
    key = "ML_DEMO_ARTIFACT_DIR"
    old = os.environ.get(key)
    os.environ[key] = str(artifact_dir.resolve())
    try:
        from service.app import app
        with TestClient(app) as client:
            yield client
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def predict_http(client, request: dict, runtime) -> float:
    response = client.post("/predict", json=request)
    require(response.status_code == 200, f"HTTP {response.status_code} для {request['request_id']}")
    body = response.json()
    require(set(body) == RESPONSE_FIELDS and body["request_id"] == request["request_id"]
            and body["fallback_used"] is False, "Нарушение контракта поведенческого теста")
    for key in ("model_version", "code_version", "data_version"):
        require(body[key] == runtime.info[key], f"HTTP-версия {key} не соответствует кандидату")
    value = body["eta_min"]
    require(type(value) in (int, float) and np.isfinite(value) and round(value, 1) == value,
            "Некорректный числовой HTTP-прогноз")
    return float(value)


def behavior_checks(client, runtime, p: dict, cases: dict) -> list[dict]:
    health = client.get("/health")
    require(health.status_code == 200 and health.json().get("status") == "ok"
            and health.json().get("model_version") == runtime.info["model_version"], "Кандидат не готов")
    b = p["behavior"]
    inv = [predict_http(client, r, runtime) for r in cases["inv"]]
    tol = int(millis([b["inv_tolerance_min"]])[0])
    inv_delta = int(absolute_errors(inv[:1], inv[1:])[0])
    direction = [predict_http(client, r, runtime) for r in cases["dir"]]
    mft = [predict_http(client, case["input"], runtime) for case in cases["mft"]]
    expected = [case["expected_min"] for case in cases["mft"]]
    errors = absolute_errors(expected, mft)
    bound = int(millis([b["mft_max_error_min"]])[0])
    checks = [
        {"id": "INV", "status": PASS if inv_delta <= tol else FAIL,
         "reason": f"Разница {inv_delta / 1000:.3f} мин; допуск {tol / 1000:.3f}",
         "inputs": cases["inv"], "predictions_min": inv},
        {"id": "DIR", "status": PASS if (np.diff(millis(direction)) >= 0).all() else FAIL,
         "reason": "Неубывание прогноза при увеличении расстояния (константа допустима)",
         "inputs": cases["dir"], "predictions_min": direction},
        {"id": "MFT", "status": PASS if (errors <= bound).all() else FAIL,
         "reason": f"{int((errors <= bound).sum())}/{len(errors)} в пределах {bound / 1000:g} мин",
         "inputs": [case["input"] for case in cases["mft"]], "expected_min": expected,
         "predictions_min": mft, "absolute_errors_min": (errors / 1000).tolist()},
    ]
    # Отдельно проверяем связь HTTP с локальным артефактом на этих же входах.
    # Сначала вычисляем собственно поведенческие тесты, чтобы несовпадение
    # не скрыло, например, нарушенную инвариантность. Это не golden-тест S01.
    mismatches = []
    for check in checks:
        for request, prediction in zip(check["inputs"], check["predictions_min"]):
            offline = runtime.predict(request)
            if millis([prediction])[0] != millis([offline])[0]:
                mismatches.append({"request_id": request["request_id"], "http_min": prediction,
                                   "artifact_min": offline})
    if mismatches:
        checks.append({"id": "http_artifact_consistency", "status": UNKNOWN,
                       "reason": "HTTP-ответы не соответствуют локальному артефакту",
                       "mismatches": mismatches})
    return checks


def decision(checks: list[dict]) -> tuple[str, int]:
    require(bool(checks) and all(c["status"] in (PASS, FAIL, UNKNOWN) for c in checks), "Некорректный набор проверок")
    if any(c["status"] == FAIL for c in checks):
        return "REJECTED", 1
    if any(c["status"] == UNKNOWN for c in checks):
        return "NOT_CONFIRMED", 2
    return "ACCEPTED", 0


def evaluate(x, y, means, artifact_dir: Path, candidate: str, p: dict, cases: dict,
             manifest: dict, train_rows: int, url: str | None = None) -> dict:
    runtime = load_runtime(artifact_dir)
    require(runtime.info["model_version"] == candidate and runtime.info["train_rows"] == train_rows
            and runtime.info["data_version"] == manifest["dataset_version"]
            and runtime.info["training_data_sha256"] == manifest["data_file_sha256"],
            "Артефакт кандидата не соответствует обучающей части или снимку")
    rows, checks = statistical_checks(x, y, predict_baseline(means, x), runtime.model.predict(x[FEATURES]), p)
    # При технической ошибке не заявляем полноценную приёмку; сохраняем её причину.
    try:
        if url:
            with httpx.Client(base_url=url, timeout=5, trust_env=False) as client:
                checks += behavior_checks(client, runtime, p, cases)
        else:
            with local_client(artifact_dir) as client:
                checks += behavior_checks(client, runtime, p, cases)
    except Exception as exc:
        checks.append({"id": "behavior_execution", "status": UNKNOWN,
                       "reason": f"{type(exc).__name__}: {exc}"})
        outcome, code = "NOT_CONFIRMED", 2
    else:
        # При несовпадении HTTP с артефактом весь прогон технически недостоверен;
        # фактические результаты отдельных тестов остаются в отчёте.
        if any(c["id"] == "http_artifact_consistency" for c in checks):
            outcome, code = "NOT_CONFIRMED", 2
        else:
            outcome, code = decision(checks)
    return {"candidate": candidate, "model_info": runtime.info,
            "build_info_sha256": sha256_file(artifact_dir / "build-info.json"),
            "baseline_means_min": means, "slices": rows, "checks": checks,
            "behavior_transport": "network_http" if url else "asgi_testclient",
            "decision": outcome, "exit_code": code}


def frozen_commit() -> str:
    """Запускать независимую оценку только из зафиксированного чистого дерева.

    Git фиксирует содержание, но не доказывает, что никто ранее не смотрел holdout.
    """
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)
    require(not git("status", "--porcelain", "--untracked-files=all").strip(),
            "Сначала зафиксируйте условия и код в чистом локальном Git-коммите")
    for path in (POLICY, CASES):
        require(git("show", "HEAD:" + path.relative_to(ROOT).as_posix()) == path.read_bytes(),
                f"Условия не зафиксированы: {path.name}")
    return git("rev-parse", "HEAD").decode().strip()


def read_holdout(path: Path, config: dict) -> tuple[pd.DataFrame, np.ndarray]:
    records, ids, request_ids = [], set(), set()
    epoch = datetime.fromisoformat(config["clock"]["synthetic_epoch_utc"])
    # Ретроспективный срез после поступления всех меток 72-го дня (до 72 часов).
    cutoff = epoch + timedelta(days=72, hours=config["clock"]["label_delay_hours_max"])
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["dataset_split"] != "holdout":
                continue  # Не разбираем признаки и метки train/reserve.
            day = int(r["day_index"])
            event = datetime.fromisoformat(r["event_time"])
            available = datetime.fromisoformat(r["label_available_at"])
            require(55 <= day <= 72 and epoch + timedelta(days=day-1) <= event < epoch + timedelta(days=day)
                    and event <= available <= cutoff, "Неверная временная граница holdout или меток")
            require(r["trip_id"] and r["trip_id"] not in ids, "Повтор trip_id в holdout")
            ids.add(r["trip_id"])
            require(r["request_id"] and r["request_id"] not in request_ids, "Повтор request_id в holdout")
            request_ids.add(r["request_id"])
            item = {"distance_km": float(r["distance_km"]), "hour": int(r["hour"]),
                    "pickup_area": r["pickup_area"], "aggregator": r["aggregator"]}
            PredictionRequest.model_validate(item)
            records.append({**item, TARGET: float(r[TARGET]), "day_index": day})
    frame = pd.DataFrame(records)
    require(len(frame) == 7200 and frame.day_index.value_counts().to_dict() == {d: 400 for d in range(55,73)},
            "Ожидалось 7200 поездок, 400 в каждый день 55–72")
    y = frame[TARGET].to_numpy()
    require(bool((y > 0).all()), "Некорректные фактические длительности")
    millis(y)
    return frame[FEATURES], y


def preflight(candidate: str, p: dict, cases: dict) -> dict:
    config = load_config(ROOT / "data/config.yaml")
    # islice не запрашивает у генератора ни одной строки начиная с дня 55.
    rows = list(islice(generate_rows(config), 54 * 400))
    frame = pd.DataFrame(rows)
    require(len(frame) == 21600 and set(frame.dataset_split) == {"train"}
            and set(frame.day_index) == set(range(1,55)), "Ошибка train-only preflight")
    frame[TARGET] = frame[TARGET].astype(float)
    frame["distance_km"] = frame.distance_km.astype(float)
    fit = frame.loc[frame.day_index <= 42]
    val = frame.loc[frame.day_index >= 43]
    require(len(fit) == 16800 and len(val) == 4800, "Ошибка внутреннего разбиения")
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    manifest = {"dataset_version": "preflight-train-only-" + digest[:16], "data_file_sha256": digest}
    x, y = fit[FEATURES], fit[TARGET].to_numpy()
    model = build_pipeline() if candidate == "v1" else build_no_distance_pipeline()
    require(candidate in ("v1", BAD_VERSION), "Preflight предусмотрен только для v1 и учебного кандидата")
    source = ROOT / ("training/train.py" if candidate == "v1" else "training/candidates.py")
    with TemporaryDirectory(prefix="s02-preflight-") as tmp:
        directory = Path(tmp)
        save_candidate(directory, model, x, y, manifest, candidate, source)
        result = evaluate(val[FEATURES], val[TARGET].to_numpy(), fit_baseline(x, y), directory,
                          candidate, p, cases, manifest, len(fit))
    return {**result, "mode": "internal_validation", "fit_days": [1,42], "evaluation_days": [43,54],
            "holdout_opened": False, "train_only_rows_sha256": digest}


def freeze_holdout_policy(path: Path, commit: str, data_sha256: str) -> dict:
    """Локальная запись перед чтением holdout. Не заменяет Git и аудит процесса."""
    identity = {"policy_sha256": sha256_file(POLICY), "cases_sha256": sha256_file(CASES),
                "data_sha256": data_sha256}
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as f:
            record = {**identity, "first_git_commit": commit,
                      "fixed_at_utc": datetime.now(timezone.utc).isoformat()}
            json.dump(record, f, ensure_ascii=False, indent=2)
            f.write("\n")
    except FileExistsError:
        record = json.loads(path.read_text(encoding="utf-8"))
        require(all(record.get(k) == v for k, v in identity.items()),
                "Условия, примеры или снимок изменены после фиксации holdout; не продолжать прогон")
        require(bool(record.get("first_git_commit")), "Неполная запись фиксации holdout")
    return record


def independent(candidate: str, p: dict, cases: dict, url: str | None) -> dict:
    commit = frozen_commit()  # До открытия выборки.
    lock_sha = sha256_file(ROOT / "uv.lock")
    # Обучающую часть можно читать; остальные строки используются только для
    # контроля разбиения и хеша всего снимка, метки holdout/reserve не извлекаются.
    x_train, y_train, manifest = read_training(HISTORICAL, MANIFEST)
    config = load_config(ROOT / "data/config.yaml")
    baseline = load_baseline(BASELINE_PATH, manifest)
    expected_means = fit_baseline(x_train, y_train)
    require(all(abs(baseline["means_min"][a] - expected_means[a]) <= 1e-9 for a in AREAS),
            "Средние baseline не совпадают с train")
    directory = ROOT / "artifacts" if candidate == "v1" else ROOT / "artifacts/candidates" / candidate
    # Проверяем происхождение до открытия holdout; evaluate повторит проверку.
    runtime = load_runtime(directory)
    require(runtime.info["model_version"] == candidate and runtime.info["train_rows"] == 21600
            and runtime.info["data_version"] == manifest["dataset_version"]
            and runtime.info["training_data_sha256"] == manifest["data_file_sha256"], "Несогласованный кандидат")
    if candidate in ("v1", BAD_VERSION):
        recipe = ROOT / ("training/train.py" if candidate == "v1" else "training/candidates.py")
        require(runtime.info.get("training_source_sha256") == sha256_file(recipe),
                "Артефакт кандидата не соответствует рецепту обучения")
    frozen = freeze_holdout_policy(HOLDOUT_FREEZE, commit, manifest["data_file_sha256"])
    x, y = read_holdout(HISTORICAL, config)
    result = evaluate(x, y, baseline["means_min"], directory, candidate, p, cases, manifest, 21600, url)
    return {**result, "mode": "holdout", "holdout_opened": True, "fit_days": [1,54],
            "evaluation_days": [55,72], "git_commit": commit, "holdout_freeze": frozen,
            "data_sha256": manifest["data_file_sha256"], "baseline_sha256": sha256_file(BASELINE_PATH),
            "uv_lock_sha256": lock_sha}


def print_report(report: dict) -> None:
    print(f"\n{report.get('mode', 'unknown')} / {report['candidate']}")
    if "slices" in report:
        print(f"{'Срез':<16} {'n':>5} {'Baseline E5':>12} {'E5':>9} {'MAE':>8}")
        for r in report["slices"]:
            b, c = r["baseline"], r["candidate"]
            if c["n"]:
                print(f"{r['slice']:<16} {c['n']:5d} {b['e5_percent']:11.2f}% {c['e5_percent']:8.2f}% {c['mae_min']:8.3f}")
            else:
                print(f"{r['slice']:<16}     0           —         —        —")
    for c in report["checks"]:
        print(f"{c['status']:>13} {c['id']}: {c['reason']}")
        if "predictions_min" in c:
            print(f"              Прогнозы: {c['predictions_min']}")
    print(f"Решение: {report['decision']}; код {report['exit_code']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, help="v1 или отдельный кандидат в artifacts/candidates/")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="Только дни 1–54; временные модели")
    mode.add_argument("--holdout", action="store_true", help="Явное открытие независимой выборки после фиксации условий")
    parser.add_argument("--url", help="Сетевой HTTP-сервис кандидата (только --holdout); иначе ASGI")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.candidate):
        parser.error("Некорректное имя кандидата")
    if args.url and (not args.holdout or not args.url.startswith(("http://127.0.0.1:", "http://localhost:"))):
        parser.error("--url допускается только для локального HTTP-сервиса в режиме --holdout")
    label = "holdout" if args.holdout else "preflight"
    report_path = ROOT / "artifacts/acceptance" / f"{label}-{args.candidate}.json"
    try:
        p, cases = load_policy(), load_cases()
        report = independent(args.candidate, p, cases, args.url) if args.holdout else preflight(args.candidate, p, cases)
    except Exception as exc:
        report = {"mode": label, "candidate": args.candidate, "decision": "NOT_CONFIRMED", "exit_code": 2,
                  "holdout_opened": None if args.holdout else False,
                  "checks": [{"id": "execution", "status": UNKNOWN, "reason": f"{type(exc).__name__}: {exc}"}]}
    report.update({"recorded_at_utc": datetime.now(timezone.utc).isoformat(), "policy_sha256": sha256_file(POLICY) if POLICY.is_file() else None,
                   "cases_sha256": sha256_file(CASES) if CASES.is_file() else None,
                   "environment": {"python": sys.version.split()[0], **{pkg: version(pkg) for pkg in
                                   ("numpy", "pandas", "scikit-learn", "scipy", "fastapi", "httpx")}}})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_report(report)
    print(f"Протокол: {report_path.relative_to(ROOT)}")
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
