"""Упаковка существующего baseline S02 в комплект исполняемых артефактов."""
from __future__ import annotations

from pathlib import Path

from training.baseline import save_baseline
from training.train import sha256_file


def package_fallback(artifact_dir: Path, x, y, manifest: dict) -> dict:
    """Используем тот же train, что и основной оценщик; рецепт S02 не меняем."""
    path = artifact_dir / "baseline.json"
    baseline = save_baseline(path, x, y, manifest)
    return {
        "fallback_version": baseline["baseline_version"],
        "fallback_artifact_sha256": sha256_file(path),
        "fallback_training_source_sha256": baseline["training_source_sha256"],
    }
