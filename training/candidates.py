"""Изолированный учебный кандидат S02. Не заменяет v1 и не является v2."""
from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from training.baseline import ROOT, read_training
from training.train import FEATURES, sha256_file
from service.inference import CODE_STAGE, serving_source_digest
from training.release import package_fallback

BAD_VERSION = "v1-no-distance"
BAD_DIR = ROOT / "artifacts/candidates" / BAD_VERSION


def build_no_distance_pipeline() -> Pipeline:
    # Входной контракт по-прежнему включает distance_km; трансформер его отбрасывает.
    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), ["hour"]),
        ("categories", OneHotEncoder(handle_unknown="error", sparse_output=False),
         ["pickup_area", "aggregator"]),
    ])
    return Pipeline([("preprocessing", preprocessing), ("regression", Ridge(alpha=35.0))])


def save_candidate(artifact_dir: Path, pipeline: Pipeline, x: pd.DataFrame,
                   y: np.ndarray, manifest: dict, model_version: str,
                   training_source: Path) -> dict:
    """Для отдельного кандидата и временных preflight-моделей; штатную v1 не пишем."""
    if artifact_dir.resolve() == (ROOT / "artifacts").resolve():
        raise ValueError("Запрещена запись в каталог штатной v1")
    model = pipeline.fit(x[FEATURES], y)
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("Кандидат должен сохранять внешний контракт S01")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.joblib"
    joblib.dump(model, model_path, compress=3)
    serving_sha = serving_source_digest(ROOT)
    info = {
        **package_fallback(artifact_dir, x, y, manifest),
        "model_version": model_version,
        "code_version": f"{CODE_STAGE}+{serving_sha[:8]}",  # текущий код обслуживания
        "prep_version": "pipeline-no-distance-v1" if model_version == BAD_VERSION else "pipeline-v1",
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_full_version": sys.version.split()[0],
        "runtime_packages": {pkg: version(pkg) for pkg in
                             ("scikit-learn", "numpy", "pandas", "joblib", "scipy")},
        "data_version": manifest["dataset_version"],
        "training_data_sha256": manifest["data_file_sha256"],
        "model_artifact_sha256": sha256_file(model_path),
        "serving_source_sha256": serving_sha,
        "training_source_sha256": sha256_file(training_source),
        "train_rows": len(y),
        "algorithm": "Ridge(alpha=35.0) + ColumnTransformer",
        "note": "Учебный дефект: расстояние исключено" if model_version == BAD_VERSION else "Временная preflight-модель",
    }
    (artifact_dir / "build-info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    return info


def main() -> None:
    x, y, manifest = read_training()
    info = save_candidate(BAD_DIR, build_no_distance_pipeline(), x, y, manifest,
                          BAD_VERSION, Path(__file__))
    print(f"Учебный кандидат {info['model_version']}; train={len(y)}; расстояние исключено")
    print(f"Сохранено: {BAD_DIR.relative_to(ROOT)}; штатная v1 не менялась")


if __name__ == "__main__":
    main()
