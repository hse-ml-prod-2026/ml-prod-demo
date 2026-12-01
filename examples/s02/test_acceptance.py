"""S02: восемь учебных тестов на уже испытанном стенде.

Запускать явно из корня ml-prod-demo через pytest (см. docs/acceptance.md).
В обычный набор tests/ не входит. Это учебные проверки, не протокол выпуска.
Условия и артефакты не меняет; перед чтением holdout проверяет фиксацию условий.
"""
from pathlib import Path
import os
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from data.generate import load_config
from service.inference import load_runtime
from tests.acceptance import (
    absolute_errors, freeze_holdout_policy, frozen_commit, load_cases, load_policy,
    HOLDOUT_FREEZE, predict_http, read_holdout, round_response, slice_masks,
)
from training.baseline import HISTORICAL, read_training
from training.train import FEATURES, sha256_file


# 1. Общая метрика: сколько ошибок больше пяти минут?
def count_large_errors(actual, predictions, limit_min):
    errors = absolute_errors(actual, predictions)  # тысячные доли минуты
    return int((errors > limit_min * 1000).sum())


def test_e5(quality, stand):
    x, actual, predictions = quality
    n = len(x)
    k = count_large_errors(actual, predictions, 5)
    limit = stand.policy["max_e5_percent"]
    print(f"\nE5: {k}/{n} = {100 * k / n:.2f}%; предел {limit}%")
    assert 100 * k <= limit * n, "S02 condition: E5"


# 2. Baseline: среднее по району, рассчитанное только на train.
def test_baseline_gain(quality, stand):
    x, actual, predictions = quality
    train, train_y = stand.train, stand.train_y
    means = train.assign(duration=train_y).groupby("pickup_area")["duration"].mean()
    for area in means.index:
        print(f"{area}: {means[area]:.3f} мин")
    baseline = round_response(x["pickup_area"].map(means))
    kb = count_large_errors(actual, baseline, 5)
    kc = count_large_errors(actual, predictions, 5)
    n = len(x)
    gain = 100 * (kb - kc) / n
    minimum = stand.policy["min_improvement_pp"]
    print(f"baseline: {kb}/{n} = {100 * kb / n:.2f}%")
    print(f"кандидат: {kc}/{n} = {100 * kc / n:.2f}%")
    print(f"выигрыш: {gain:.2f} п.п.; минимум {minimum} п.п.")
    assert 100 * (kb - kc) >= minimum * n, "S02 condition: baseline_gain"


# 3. Срезы: меняем только множество объектов, а не метрику.
def check_slice(quality, stand, name, mask):
    _, actual, predictions = quality
    n = int(mask.sum())
    k = count_large_errors(actual[mask], predictions[mask], 5)
    rule = stand.policy["slices"]
    limit = rule["required_max_e5_percent"][name]
    # В учебном файле недостаток данных останавливает тест. Полная приёмка
    # отдельно различает неподтверждённое условие и нарушение порога.
    assert n >= rule["min_count"], f"Недостаточно данных: {n}"
    print(f"\n{name}: {k}/{n} = {100 * k / n:.2f}%; предел {limit}%")
    assert 100 * k <= limit * n, f"S02 condition: {name}"


def test_slice_short(quality, stand):
    x, _, _ = quality
    short = x.distance_km.to_numpy() < stand.policy["slices"]["long_trip_min_km"]
    check_slice(quality, stand, "short", short)


def test_slice_long(quality, stand):
    x, _, _ = quality
    long = x.distance_km.to_numpy() >= stand.policy["slices"]["long_trip_min_km"]
    check_slice(quality, stand, "long", long)


def test_slice_south_long(quality, stand):
    x, _, _ = quality
    long = x.distance_km.to_numpy() >= stand.policy["slices"]["long_trip_min_km"]
    south_long = (x.pickup_area.to_numpy() == "south") & long
    check_slice(quality, stand, "south/long", south_long)
    show_diagnostics(quality, stand, ~south_long)


# 4. Поведенческие тесты: ожидаемое свойство -> реальные HTTP-ответы -> assert.
def test_inv(predict, stand):
    a, b = [predict(request) for request in stand.cases["inv"]]
    tolerance = stand.policy["behavior"]["inv_tolerance_min"]
    print(f"\nINV: {a:.1f} -> {b:.1f} мин; допуск {tolerance} мин")
    assert absolute_errors([a], [b])[0] <= tolerance * 1000, "S02 condition: INV"


def test_dir(predict, stand):
    predictions = [predict(request) for request in stand.cases["dir"]]
    print("\nDIR:", predictions)
    assert np.all(np.diff(predictions) >= 0), "S02 condition: DIR"


def test_mft(predict, stand):
    cases = stand.cases["mft"]
    expected = [case["expected_min"] for case in cases]
    predictions = [predict(case["input"]) for case in cases]
    errors = absolute_errors(expected, predictions) / 1000
    limit = stand.policy["behavior"]["mft_max_error_min"]
    print("\nMFT: ожидаем", expected, "; получили", predictions)
    print("Ошибки:", errors.tolist(), "; предел", limit, "мин")
    assert np.all(errors <= limit), "S02 condition: MFT"


# --- Вспомогательные функции. В эфире подробно не разбираем. ---
def show_diagnostics(quality, stand, other):
    x, actual, predictions = quality
    print("Диагностика (не дополнительные условия): срез / n / E5")
    for name, mask in slice_masks(x, stand.policy["slices"]["long_trip_min_km"]):
        if name.startswith(("north", "center", "south", "aggregator/")) or name in ("hour/1", "hour/22"):
            n = int(mask.sum())
            k = count_large_errors(actual[mask], predictions[mask], 5)
            print(f"{name}: {n} / {100 * k / n:.2f}%" if n else f"{name}: нет данных")
    n = int(other.sum())
    k = count_large_errors(actual[other], predictions[other], 5)
    print(f"Остальные поездки: {k}/{n} = {100 * k / n:.2f}%" if n else "Остальные: нет данных")


# --- Подготовка данных и HTTP. В эфире подробно не разбираем. ---
# Студенту не нужны локальные протоколы преподавателя или его Docker-образы.
@pytest.fixture(scope="session")
def stand():
    candidate = os.environ.get("S02_CANDIDATE", "v1")
    directories = {"v1": ("artifacts", 8000, "training/train.py"),
                   "v1-no-distance": ("artifacts/candidates/v1-no-distance", 8002,
                                      "training/candidates.py")}
    directory, port, recipe = directories[candidate]
    commit = frozen_commit()
    policy, cases = load_policy(), load_cases()
    train, train_y, manifest = read_training()
    runtime = load_runtime(Path(directory))
    assert runtime.info["model_version"] == candidate
    assert runtime.info["train_rows"] == len(train_y) == 21600
    assert runtime.info["data_version"] == manifest["dataset_version"]
    assert runtime.info["training_data_sha256"] == manifest["data_file_sha256"]
    assert runtime.info["training_source_sha256"] == sha256_file(Path(recipe))
    url = os.environ.get("S02_URL", f"http://127.0.0.1:{port}")
    assert url.startswith(("http://127.0.0.1:", "http://localhost:")), "Нужен локальный HTTP-сервис"
    return SimpleNamespace(policy=policy, cases=cases, runtime=runtime,
                           train=train, train_y=train_y, manifest=manifest,
                           commit=commit, url=url)


@pytest.fixture(scope="session")
def quality(stand):
    # Условия фиксируем до чтения holdout. Повтор проверяет прежние хеши.
    # В репетиции используем существующую запись; в чистом клоне создаётся своя.
    freeze_holdout_policy(HOLDOUT_FREEZE, stand.commit, stand.manifest["data_file_sha256"])
    x, actual = read_holdout(HISTORICAL, load_config(Path("data/config.yaml")))
    predictions = round_response(stand.runtime.model.predict(x[FEATURES]))
    return x, actual, predictions


@pytest.fixture(scope="session")
def predict(stand):
    with httpx.Client(base_url=stand.url, timeout=5, trust_env=False) as client:
        health = client.get("/health")
        health.raise_for_status()
        assert health.json()["status"] == "ok"
        assert health.json()["model_version"] == stand.runtime.info["model_version"]

        def request_prediction(request):
            value = predict_http(client, request, stand.runtime)
            assert value == stand.runtime.predict(request), "HTTP не соответствует артефакту"
            return value

        yield request_prediction
