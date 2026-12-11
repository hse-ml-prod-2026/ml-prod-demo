"""Доверенный конвейер обучения v1 и явная фиксация независимого golden set.

Резерв и holdout НЕ участвуют в обучении; golden set создается только этим
скриптом, не из HTTP-сервиса. Запускать только на доверенном наборе данных.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from service.inference import CODE_STAGE

FEATURES = ["distance_km", "hour", "pickup_area", "aggregator"]
TARGET = "actual_duration_min"
MODEL_VERSION = "v1"
PREP_VERSION = "pipeline-v1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_train_only(csv_file: Path) -> tuple[pd.DataFrame, np.ndarray, dict[str, int]]:
    features: list[dict[str, Any]] = []
    targets: list[float] = []
    counts = {"train": 0, "holdout": 0, "reserve": 0}
    with csv_file.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            split = row["dataset_split"]
            if split not in counts:
                raise ValueError(f"Неизвестное разбиение: {split}")
            counts[split] += 1
            if split != "train":
                # Поля цели других частей никогда не считываем и не анализируем.
                continue
            features.append({"distance_km": float(row["distance_km"]),
                             "hour": int(row["hour"]),
                             "pickup_area": row["pickup_area"],
                             "aggregator": row["aggregator"]})
            targets.append(float(row[TARGET]))
    if counts != {"train": 21600, "holdout": 7200, "reserve": 7200}:
        raise ValueError(f"Неожиданное разбиение: {counts}")
    return pd.DataFrame(features, columns=FEATURES), np.asarray(targets, dtype=float), counts


def build_pipeline() -> Pipeline:
    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), ["distance_km", "hour"]),
        ("categories", OneHotEncoder(handle_unknown="error", sparse_output=False),
         ["pickup_area", "aggregator"]),
    ])
    return Pipeline([("preprocessing", preprocessing), ("regression", Ridge(alpha=35.0))])


def _golden_inputs(path: Path) -> tuple[list[str], pd.DataFrame]:
    ids: list[str] = []
    records = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            item = json.loads(line)
            if set(item) != set(FEATURES + ["request_id"]):
                raise ValueError("Неверные поля эталонного запроса")
            ids.append(item["request_id"])
            records.append({name: item[name] for name in FEATURES})
    if len(ids) != 20 or len(set(ids)) != 20:
        raise ValueError("Эталон содержит ровно 20 уникальных запросов")
    if {str(x["aggregator"]) for x in records} != {"A", "B", "C"}:
        raise ValueError("Контрольный набор не покрывает все агрегаторы")
    return ids, pd.DataFrame(records, columns=FEATURES)


def expected_from_pipeline(pipeline: Pipeline, input_path: Path) -> list[dict[str, Any]]:
    ids, frame = _golden_inputs(input_path)
    predictions = pipeline.predict(frame)
    return [{"request_id": request_id, "eta_min": round(float(value), 6)}
            for request_id, value in zip(ids, predictions)]


def freeze_expected(pipeline: Pipeline, input_path: Path, output_path: Path) -> None:
    """Только осознанное утверждение эталона, запрещено в автоматическом тесте."""
    rows = expected_from_pipeline(pipeline, input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                  for row in rows), encoding="utf-8")


def check_frozen_expected(pipeline: Pipeline, input_path: Path, expected_path: Path) -> None:
    if not expected_path.is_file():
        raise ValueError("Эталон еще не утвержден. Используйте --freeze-golden отдельно и осознанно")
    expected = [json.loads(line) for line in expected_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    observed = expected_from_pipeline(pipeline, input_path)
    if len(expected) != len(observed):
        raise ValueError("Длина эталонного набора не совпадает")
    for a, b in zip(expected, observed):
        if a["request_id"] != b["request_id"] or abs(float(a["eta_min"]) - float(b["eta_min"])) > 0.050000001:
            raise ValueError("Новое обучение отличается от сохраненного эталона: не перезаписывайте его автоматически")


def _source_digest(root: Path) -> str:
    """Суммарная подпись исполняемого исходного кода (не образа)."""
    h = hashlib.sha256()
    for file in sorted((root / "service").glob("*.py")):
        h.update(file.name.encode("utf-8") + b"\x00" + file.read_bytes() + b"\x00")
    return h.hexdigest()


def train(*, historical: Path, manifest_path: Path, artifact_dir: Path,
          golden_inputs: Path, golden_expected: Path, freeze_golden: bool = False) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256_file(historical) != manifest["data_file_sha256"]:
        raise ValueError("Данные не соответствуют зафиксированному manifest.json")
    x, y, counts = _read_train_only(historical)
    pipeline = build_pipeline().fit(x, y)
    if freeze_golden:
        freeze_expected(pipeline, golden_inputs, golden_expected)
    else:
        check_frozen_expected(pipeline, golden_inputs, golden_expected)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    root = Path(__file__).resolve().parents[1]
    # Локальный импорт: training.baseline использует функции этого модуля.
    from training.release import package_fallback
    fallback_info = package_fallback(artifact_dir, x, y, manifest)
    serving_sha = _source_digest(root)
    # Новая версия обслуживающего кода; рецепт обучения v1 не меняется.
    info = {
        **fallback_info,
        "model_version": MODEL_VERSION,
        "code_version": f"{CODE_STAGE}+{serving_sha[:8]}",
        "prep_version": PREP_VERSION,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_full_version": sys.version.split()[0],
        "runtime_packages": {pkg: version(pkg) for pkg in
                             ("scikit-learn", "numpy", "pandas", "joblib", "scipy")},
        "data_version": manifest["dataset_version"],
        "training_data_sha256": manifest["data_file_sha256"],
        "model_artifact_sha256": sha256_file(model_path),
        "serving_source_sha256": serving_sha,
        "training_source_sha256": sha256_file(Path(__file__)),
        "golden_inputs_sha256": sha256_file(golden_inputs),
        "golden_expected_sha256": sha256_file(golden_expected),
        "train_rows": len(y),
        "splits": counts,
        "algorithm": "Ridge(alpha=35.0) + ColumnTransformer(StandardScaler, OneHotEncoder)",
        "note": "Синтетическая учебная версия; код сервиса должен соответствовать подписи источника.",
    }
    (artifact_dir / "build-info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Обучено: {len(y)} строк; MAE на train={float(np.abs(pipeline.predict(x)-y).mean()):.3f} мин (НЕ приемка)")
    print(f"Создано: {model_path}; code_version={info['code_version']}; data_version={info['data_version']}")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение v1 и упаковка артефактов текущего состояния")
    parser.add_argument("--historical", type=Path, default=Path("data/generated/historical.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/generated/manifest.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--inputs", type=Path, default=Path("golden/inputs.jsonl"))
    parser.add_argument("--expected", type=Path, default=Path("golden/expected.jsonl"))
    parser.add_argument("--freeze-golden", action="store_true", help="Явно создать/перезаписать независимый эталон")
    args = parser.parse_args()
    train(historical=args.historical, manifest_path=args.manifest, artifact_dir=args.artifacts,
          golden_inputs=args.inputs, golden_expected=args.expected, freeze_golden=args.freeze_golden)


if __name__ == "__main__":
    main()
