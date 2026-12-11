"""Загрузка доверенного комплекта: сохранённая Pipeline и запасной оценщик."""
from __future__ import annotations

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from dataclasses import dataclass
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from service.fallback import AreaFallback, load_fallback

CODE_STAGE = "s03"
FEATURES = ("distance_km", "hour", "pickup_area", "aggregator")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serving_source_digest(root: Path) -> str:
    h = hashlib.sha256()
    for file in sorted((root / "service").glob("*.py")):
        h.update(file.name.encode("utf-8") + b"\x00" + file.read_bytes() + b"\x00")
    return h.hexdigest()


@dataclass(frozen=True)
class Runtime:
    model: Pipeline
    info: dict[str, Any]
    fallback: AreaFallback

    def predict(self, features: dict[str, Any]) -> float:
        if features["distance_km"] is None:
            raise ValueError("Явный null должен обрабатываться запасным маршрутом")
        frame = pd.DataFrame([{key: features[key] for key in FEATURES}], columns=list(FEATURES))
        return round(float(self.model.predict(frame)[0]), 1)


def load_runtime(artifact_dir: Path, source_root: Path | None = None) -> Runtime:
    info_path = artifact_dir / "build-info.json"
    model_path = artifact_dir / "model.joblib"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if sha256_file(model_path) != info["model_artifact_sha256"]:
        raise RuntimeError("Несовпадение SHA-256 модельного артефакта: сервис не запускается")
    root = source_root or Path(__file__).resolve().parents[1]
    if serving_source_digest(root) != info["serving_source_sha256"]:
        raise RuntimeError("Изменен код сервиса после сборки build-info.json: необходима новая сборка")
    # Отклоняем несовпадающую среду ДО десериализации.
    if info.get("python_version") != f"{sys.version_info.major}.{sys.version_info.minor}":
        raise RuntimeError("Версия Python не соответствует сведениям о сборке")
    expected_packages = info.get("runtime_packages") or {}
    for name in ("scikit-learn", "numpy", "pandas", "joblib", "scipy"):
        if expected_packages.get(name) != version(name):
            raise RuntimeError(f"Версия зависимости {name} не соответствует сохраненному окружению")
    if info.get("code_version") != f"{CODE_STAGE}+{info['serving_source_sha256'][:8]}":
        raise RuntimeError("code_version не связан с контрольной суммой исходников")
    # joblib/pickle разрешено загружать только из доверенного локального пути.
    # Совпадение хеша с локальным build-info.json не доказывает подлинность.

    fallback = load_fallback(artifact_dir, info)
    model = joblib.load(model_path)
    if not isinstance(model, Pipeline):
        raise RuntimeError("Ожидалась сохраненная Pipeline")
    if list(model.feature_names_in_) != list(FEATURES):
        raise RuntimeError("Порядок полей конвейера отличается от контракта")
    return Runtime(model=model, info=info, fallback=fallback)
