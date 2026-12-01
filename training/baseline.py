"""Простая базовая модель S02: средняя длительность по району (только train)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from training.train import _read_train_only, sha256_file

ROOT = Path(__file__).resolve().parents[1]
AREAS = ("north", "center", "south")
BASELINE_VERSION = "area-mean-v1"
BASELINE_PATH = ROOT / "artifacts/baseline.json"
HISTORICAL = ROOT / "data/generated/historical.csv"
MANIFEST = ROOT / "data/generated/manifest.json"
EXPECTED_SPLITS = {"train_last_day": 54, "holdout_last_day": 72, "reserve_last_day": 90}


def checked_manifest(historical: Path, manifest_path: Path) -> dict:
    """Проверяем происхождение снимка. Хеширование файла не анализирует резерв."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("rows") != 36000 or manifest.get("split") != EXPECTED_SPLITS
            or manifest.get("synthetic") is not True
            or not isinstance(manifest.get("dataset_version"), str)
            or not manifest["dataset_version"]):
        raise ValueError("Неожиданный manifest исторического снимка S01")
    if sha256_file(historical) != manifest["data_file_sha256"]:
        raise ValueError("Исторические данные не соответствуют manifest.json")
    return manifest


def read_training(historical: Path = HISTORICAL, manifest_path: Path = MANIFEST):
    manifest = checked_manifest(historical, manifest_path)
    x, y, _ = _read_train_only(historical)
    return x, y, manifest


def fit_baseline(x: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    labels = np.asarray(y, dtype=float)
    if (len(x) != len(labels) or labels.ndim != 1 or not len(labels)
            or not np.isfinite(labels).all() or np.any(labels <= 0)):
        raise ValueError("Некорректные обучающие метки baseline")
    if set(x["pickup_area"]) != set(AREAS):
        raise ValueError("В train должны быть все три района и только они")
    frame = pd.DataFrame({"area": x["pickup_area"].to_numpy(), "y": labels})
    return {area: float(frame.loc[frame.area == area, "y"].mean()) for area in AREAS}


def predict_baseline(means: dict[str, float], x: pd.DataFrame) -> np.ndarray:
    if (set(means) != set(AREAS) or any(type(v) not in (int, float)
            or not np.isfinite(v) or v <= 0 for v in means.values())):
        raise ValueError("Некорректный артефакт baseline")
    mapped = x["pickup_area"].map(means)
    if mapped.isna().any():
        raise ValueError("Неизвестный район при прогнозировании baseline")
    return mapped.to_numpy(dtype=float)


def save_baseline(path: Path, x: pd.DataFrame, y: np.ndarray, manifest: dict) -> dict:
    info = {
        "baseline_version": BASELINE_VERSION,
        "data_version": manifest["dataset_version"],
        "training_data_sha256": manifest["data_file_sha256"],
        "training_source_sha256": sha256_file(Path(__file__)),
        "train_rows": len(y),
        "means_min": fit_baseline(x, y),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")
    return info


def load_baseline(path: Path, manifest: dict, train_rows: int = 21600) -> dict:
    info = json.loads(path.read_text(encoding="utf-8"))
    if (info.get("baseline_version") != BASELINE_VERSION
            or info.get("data_version") != manifest["dataset_version"]
            or info.get("training_data_sha256") != manifest["data_file_sha256"]
            or info.get("training_source_sha256") != sha256_file(Path(__file__))
            or info.get("train_rows") != train_rows):
        raise ValueError("Baseline не соответствует снимку, рецепту или обучающей части")
    predict_baseline(info["means_min"], pd.DataFrame({"pickup_area": list(AREAS)}))
    return info


def main() -> None:
    x, y, manifest = read_training()
    info = save_baseline(BASELINE_PATH, x, y, manifest)
    print(f"Baseline {info['baseline_version']}; train={len(y)}")
    for area, value in info["means_min"].items():
        print(f"{area}: {value:.3f} мин")
    print(f"Сохранено: {BASELINE_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
