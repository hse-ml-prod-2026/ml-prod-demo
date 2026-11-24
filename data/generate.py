"""Детерминированная генерация только исторических поездок для S01.

Реализация построена из проверенного прототипа генератора; будущие
эксплуатационные сценарии и метки для S08–S10 в публичный S01 не входят.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterator

import yaml

GENERATOR_API_VERSION = "s01-historical-1"
FEATURES = ("distance_km", "hour", "pickup_area", "aggregator")
CSV_FIELDS = (
    "trip_id", "request_id", "day_index", "event_time", *FEATURES,
    "actual_duration_min", "label_available_at", "dataset_split",
)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Поддерживается только schema_version=1")
    historical = config["scenarios"]["historical"]
    split = config["split"]
    if (historical["first_day"], historical["last_day"]) != (1, 90):
        raise ValueError("S01 ожидает исторические дни 1–90")
    if [split[k] for k in ("train_last_day", "holdout_last_day", "reserve_last_day")] != [54,72,90]:
        raise ValueError("S01 ожидает train/holdout/reserve = 54/18/18 дней")
    pop = config["population"]
    if tuple(pop["aggregators"]) != ("A", "B", "C") or tuple(pop["areas"]) != ("north", "center", "south"):
        raise ValueError("Непредусмотренные категории")
    for key in ("aggregators", "areas"):
        if abs(sum(pop[key].values()) - 1) > 1e-9 or min(pop[key].values()) <= 0:
            raise ValueError(f"{key}: доли должны суммироваться в единицу")
    if not 0 <= pop["background_zero_fraction"] < 0.2:
        raise ValueError("Некорректная доля нулевых расстояний")
    if not 0 < pop["ordinary_distance_min_km"] < pop["ordinary_distance_max_km"] <= 200:
        raise ValueError("Некорректные расстояния")
    if not 0 < pop["southern_long_trip_fraction"] <= 1:
        raise ValueError("Некорректная доля поездок в south")
    if not 0 < config["clock"]["label_delay_hours_min"] <= config["clock"]["label_delay_hours_max"]:
        raise ValueError("Некорректная задержка меток")
    origin = datetime.fromisoformat(config["clock"]["synthetic_epoch_utc"].replace("Z", "+00:00"))
    if origin.utcoffset() != timedelta(0):
        raise ValueError("Синтетическая точка отсчёта должна быть в UTC")
    return config


def _allocated_categories(weights: dict[str, float], size: int) -> list[str]:
    raw = [(key, float(val) * size) for key, val in weights.items()]
    counts = {key: int(value) for key, value in raw}
    remainder = size - sum(counts.values())
    for key, _ in sorted(raw, key=lambda item: (-(item[1] - int(item[1])), item[0]))[:remainder]:
        counts[key] += 1
    return [key for key in weights for _ in range(counts[key])]


def _hour(rng: random.Random) -> int:
    weights = [1.2] * 24
    for h in (7, 8, 9, 17, 18, 19):
        weights[h] = 3.5
    for h in (0, 1, 2, 3, 4):
        weights[h] = 0.45
    return rng.choices(range(24), weights=weights, k=1)[0]


def _distance(rng: random.Random, area: str, pop: dict[str, Any]) -> float:
    if area == "south" and rng.random() < pop["southern_long_trip_fraction"]:
        return rng.uniform(pop["southern_long_trip_min_km"], pop["southern_long_trip_max_km"])
    return min(pop["ordinary_distance_max_km"], max(pop["ordinary_distance_min_km"], rng.gammavariate(2.4, 4.0)))


def _duration(rng: random.Random, distance: float, hour: int, area: str, aggregator: str, pop: dict[str, Any]) -> float:
    rush = 4.0 if hour in (7, 8, 9, 17, 18, 19) else 0.0
    area_offset = {"north": 1.6, "center": 2.5, "south": 0.7}[area]
    agg_offset = {"A": 0.0, "B": 0.8, "C": -0.45}[aggregator]
    southern_long = area == "south" and distance >= 19
    nonlinear = (
        pop["southern_long_penalty_min"] +
        pop["southern_long_penalty_per_km"] * (min(distance, pop["southern_long_trip_max_km"]) - 19)
        if southern_long else 0.0
    )
    noise_std = pop["duration_noise_std_min"] + (pop["southern_long_extra_noise_std_min"] if southern_long else 0.0)
    value = 3.3 + 1.68 * distance + rush + area_offset + agg_offset + nonlinear + rng.gauss(0, noise_std)
    return max(1.0, value)


def generate_rows(config: dict[str, Any]) -> Iterator[dict[str, Any]]:
    pop = config["population"]
    origin = datetime.fromisoformat(config["clock"]["synthetic_epoch_utc"].replace("Z", "+00:00"))
    count = pop["trips_per_day"]
    for day in range(1, 91):
        rng = random.Random(int(config["seed"]) + day * 131071)
        aggregators = _allocated_categories(pop["aggregators"], count)
        areas = _allocated_categories(pop["areas"], count)
        rng.shuffle(aggregators)
        rng.shuffle(areas)
        background_zero_ids: set[int] = set()
        for aggregator in pop["aggregators"]:
            indices = [idx for idx, val in enumerate(aggregators) if val == aggregator]
            background_zero_ids.update(rng.sample(indices, round(len(indices) * pop["background_zero_fraction"])))
        daily = []
        for idx, (aggregator, area) in enumerate(zip(aggregators, areas)):
            hour = _hour(rng)
            minute, second = rng.randrange(60), rng.randrange(60)
            event = origin + timedelta(days=day-1, hours=hour, minutes=minute, seconds=second)
            true_distance = _distance(rng, area, pop)
            target = _duration(rng, true_distance, hour, area, aggregator, pop)
            distance_km = 0.0 if idx in background_zero_ids else true_distance
            available = event + timedelta(hours=rng.randint(
                config["clock"]["label_delay_hours_min"], config["clock"]["label_delay_hours_max"]))
            split = "train" if day <= 54 else "holdout" if day <= 72 else "reserve"
            daily.append({
                "trip_id": f"trip-{day:03d}-{idx:04d}",
                "request_id": f"req-{day:03d}-{idx:04d}",
                "day_index": day,
                "event_time": event.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                "distance_km": f"{distance_km:.3f}",
                "hour": hour,
                "pickup_area": area,
                "aggregator": aggregator,
                "actual_duration_min": f"{target:.3f}",
                "label_available_at": available.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                "dataset_split": split,
            })
        yield from sorted(daily, key=lambda row: (row["event_time"], row["request_id"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Исторический генератор S01 (без будущих сценариев)")
    parser.add_argument("--config", type=Path, default=Path("data/config.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/generated"))
    args = parser.parse_args()
    config = load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    data_file = args.output / "historical.csv"
    with data_file.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in generate_rows(config):
            writer.writerow(row)
    code_sha = _sha(Path(__file__).read_bytes())
    config_sha = _sha(_canonical(config))
    version = _sha(_canonical({"api": GENERATOR_API_VERSION, "code": code_sha,
                               "config": config_sha, "seed": config["seed"], "split": config["split"]}))[:16]
    info = {
        "dataset_version": f"demo-{config['generator_version']}-{version}",
        "generator_api_version": GENERATOR_API_VERSION,
        "generator_code_sha256": code_sha,
        "config_sha256": config_sha,
        "data_file_sha256": _sha(data_file.read_bytes()),
        "rows": 90 * config["population"]["trips_per_day"],
        "split": config["split"],
        "seed": config["seed"],
        "synthetic": True,
    }
    (args.output / "manifest.json").write_text(json.dumps(info, ensure_ascii=False,
        indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Готово: {info['rows']} строк; data_version={info['dataset_version']}")


if __name__ == "__main__":
    main()
