"""Запасная оценка по району: сохранённый baseline S02, без обучения при запросе."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


FALLBACK_VERSION = "area-mean-v1"
AREAS = {"north", "center", "south"}


@dataclass(frozen=True)
class AreaFallback:
    means_min: Mapping[str, float]
    version: str = FALLBACK_VERSION

    def predict(self, pickup_area: str) -> float:
        return round(self.means_min[pickup_area], 1)


def load_fallback(artifact_dir: Path, build_info: dict) -> AreaFallback:
    """Проверяем комплект выпуска до готовности сервиса, без доступа к train."""
    path = artifact_dir / "baseline.json"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise RuntimeError("Запасной артефакт baseline.json недоступен") from exc
    if hashlib.sha256(raw).hexdigest() != build_info.get("fallback_artifact_sha256"):
        raise RuntimeError("Несовпадение SHA-256 запасного артефакта baseline.json")
    try:
        info = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise RuntimeError("Некорректный JSON запасного артефакта") from exc
    if not isinstance(info, dict):
        raise RuntimeError("Некорректный формат запасного артефакта")

    # Baseline должен быть получен из той же обучающей части, что и модель.
    # Проверка хеша обнаруживает несогласованность доверенного комплекта,
    # но не удостоверяет подлинность самого build-info.json.
    identity = {
        "baseline_version": build_info.get("fallback_version"),
        "data_version": build_info.get("data_version"),
        "training_data_sha256": build_info.get("training_data_sha256"),
        "training_source_sha256": build_info.get("fallback_training_source_sha256"),
        "train_rows": build_info.get("train_rows"),
    }
    if (identity["baseline_version"] != FALLBACK_VERSION
            or any(not isinstance(identity[key], str) or not identity[key]
                   for key in ("data_version", "training_data_sha256", "training_source_sha256"))
            or type(identity["train_rows"]) is not int or identity["train_rows"] <= 0
            or type(info.get("train_rows")) is not int
            or any(info.get(key) != value for key, value in identity.items())):
        raise RuntimeError("Baseline не соответствует версии, рецепту или обучающей части выпуска")

    means = info.get("means_min")
    if not isinstance(means, dict) or set(means) != AREAS:
        raise RuntimeError("Baseline должен содержать средние по всем трём районам")
    try:
        valid = all(type(value) in (int, float) and math.isfinite(value) and value > 0
                    for value in means.values())
    except OverflowError:
        valid = False
    if not valid:
        raise RuntimeError("Baseline содержит некорректные средние длительности")
    return AreaFallback(means_min=MappingProxyType({area: float(value) for area, value in means.items()}))
