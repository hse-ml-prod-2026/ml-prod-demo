"""S02: регрессионные проверки механизма. НИКОГДА не открывают реальный holdout."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from data.generate import CSV_FIELDS, load_config
from service.inference import load_runtime
from tests import acceptance as a
from training.baseline import fit_baseline, load_baseline, predict_baseline, save_baseline
from training.candidates import BAD_VERSION, build_no_distance_pipeline, save_candidate
from training.train import FEATURES, build_pipeline


@pytest.mark.parametrize("actual,prediction,expected", [
    (12.3, 7.3, 5000), (12.301, 7.3, 5001), (12.299, 7.3, 4999),
    (2.3, 7.3, 5000), (2.299, 7.3, 5001), (7.3, 7.3, 0),
])
def test_strict_five_minute_boundary(actual, prediction, expected):
    error = a.absolute_errors([actual], [prediction])
    assert error.tolist() == [expected]
    assert a.metrics(error, 5000)["large_errors"] == int(expected > 5000)


@pytest.mark.parametrize("values", [[np.nan], [np.inf], [[1.0]], [1.0001], [1e10]])
def test_millis_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        a.millis(values)


def test_prediction_rounding_matches_service():
    values = [1.25, 1.35, 4.45, -0.15]
    assert a.round_response(values).tolist() == [round(v, 1) for v in values]
    with pytest.raises(ValueError):
        a.absolute_errors([1, 2], [1])


@pytest.mark.parametrize("n,k,limit,minimum,status", [
    (100, 35, 35, 100, a.PASS), (100, 36, 35, 100, a.FAIL),
    (99, 0, 35, 100, a.UNKNOWN), (0, 0, 35, 100, a.UNKNOWN),
    (10000, 3501, 35, 100, a.FAIL),
])
def test_exact_threshold(n, k, limit, minimum, status):
    assert a.threshold_check("demo", {"n": n, "large_errors": k}, limit, minimum)["status"] == status


@pytest.mark.parametrize("statuses,expected", [
    ([a.PASS, a.PASS], ("ACCEPTED", 0)),
    ([a.PASS, a.UNKNOWN], ("NOT_CONFIRMED", 2)),
    ([a.PASS, a.FAIL], ("REJECTED", 1)),
    ([a.UNKNOWN, a.FAIL], ("REJECTED", 1)),
])
def test_decision_policy(statuses, expected):
    assert a.decision([{"status": s} for s in statuses]) == expected


def frame():
    return pd.DataFrame([
        {"distance_km": d, "hour": 10, "pickup_area": area, "aggregator": "A"}
        for area in ("north", "center", "south") for d in (2.0, 19.0, 25.0)
    ], columns=FEATURES)


def test_slice_masks_include_boundary_and_empty_groups():
    x = frame()
    masks = dict(a.slice_masks(x, 19))
    assert masks["short"].sum() == 3
    assert masks["long"].sum() == 6
    assert masks["south/long"].sum() == 2
    assert masks["hour/0"].sum() == 0
    assert np.all(masks["short"] ^ masks["long"])
    assert len(masks) == 39  # all + 2 lengths + 3 areas + 6 intersections + 3 aggregators + 24 hours


def test_stats_gain_exact_twenty_percentage_points():
    x = pd.concat([frame()] * 100, ignore_index=True)
    y = np.full(len(x), 10.0)
    b, c = y.copy(), y.copy()
    b[:450], c[:270] = 20.0, 20.0
    rows, checks = a.statistical_checks(x, y, b, c, a.load_policy())
    by_id = {c["id"]: c for c in checks}
    assert by_id["baseline_gain"]["status"] == a.PASS  # 50% − 30% = 20 п.п.
    assert rows[0]["baseline"]["large_errors"] == 450
    assert rows[0]["candidate"]["large_errors"] == 270
    c[270] = 20.0
    _, checks = a.statistical_checks(x, y, b, c, a.load_policy())
    assert next(c for c in checks if c["id"] == "baseline_gain")["status"] == a.FAIL


def test_stats_insufficient_slice_is_not_pass():
    x = frame()
    y = np.full(len(x), 10.0)
    rows, checks = a.statistical_checks(x, y, np.full(len(x), 30.0), y, a.load_policy())
    assert [c["status"] for c in checks] == [a.PASS, a.PASS, a.UNKNOWN, a.UNKNOWN, a.UNKNOWN]
    assert a.decision(checks) == ("NOT_CONFIRMED", 2)
    assert next(r for r in rows if r["slice"] == "hour/0")["candidate"]["e5_percent"] is None


def test_baseline_means_train_only_and_metadata(tmp_path):
    x, y = frame(), np.arange(1, 10, dtype=float)
    assert fit_baseline(x, y) == {"north": 2.0, "center": 5.0, "south": 8.0}
    manifest = {"dataset_version": "fixture", "data_file_sha256": "fixture"}
    path = tmp_path / "baseline.json"
    info = save_baseline(path, x, y, manifest)
    assert load_baseline(path, manifest, train_rows=9) == info
    assert predict_baseline(info["means_min"], x).tolist() == [2.] * 3 + [5.] * 3 + [8.] * 3
    with pytest.raises(ValueError):
        load_baseline(path, {**manifest, "dataset_version": "other"}, train_rows=9)
    with pytest.raises(ValueError):
        predict_baseline(info["means_min"], pd.DataFrame({"pickup_area": ["unknown"]}))
    with pytest.raises(ValueError):
        fit_baseline(x.iloc[:3], y[:3])


def test_cases_are_independent_and_directional():
    p, cases = a.load_policy(), a.load_cases()
    assert p["slices"]["long_trip_min_km"] == 19
    assert [c["expected_min"] for c in cases["mft"]] == [9.16, 10.84, 12.52]
    assert [c["distance_km"] for c in cases["dir"]] == [2, 5, 10, 15]


def test_invalid_inv_fixture_fails(tmp_path):
    cases = a.load_cases()
    cases["inv"][1]["distance_km"] = 14.0
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(cases), encoding="utf-8")
    with pytest.raises(ValueError, match="INV"):
        a.load_cases(path)


@pytest.fixture(scope="module")
def preliminary_results():
    # Uses generator ONLY through day 54, fits only on days 1–42.
    p, cases = a.load_policy(), a.load_cases()
    return {name: a.preflight(name, p, cases) for name in ("v1", BAD_VERSION)}


def test_preflight_v1_passes(preliminary_results):
    result = preliminary_results["v1"]
    assert result["holdout_opened"] is False
    assert result["mode"] == "internal_validation"
    assert result["model_info"]["train_rows"] == 16800
    assert result["slices"][0]["candidate"]["n"] == 4800
    assert result["decision"] == "ACCEPTED" and result["exit_code"] == 0
    assert len(result["checks"]) == 8 and all(c["status"] == a.PASS for c in result["checks"])
    assert result["behavior_transport"] == "asgi_testclient"


def test_preflight_defective_candidate_rejected(preliminary_results):
    result = preliminary_results[BAD_VERSION]
    assert result["holdout_opened"] is False
    assert result["decision"] == "REJECTED" and result["exit_code"] == 1
    checks = {c["id"]: c for c in result["checks"]}
    assert checks["overall"]["status"] == a.FAIL and checks["baseline_gain"]["status"] == a.FAIL
    assert checks["INV"]["status"] == a.PASS and checks["DIR"]["status"] == a.PASS
    assert len(set(checks["DIR"]["predictions_min"])) == 1
    assert checks["MFT"]["status"] == a.FAIL
    assert result["model_info"]["model_version"] == BAD_VERSION
    assert result["train_only_rows_sha256"] == preliminary_results["v1"]["train_only_rows_sha256"]


def test_defective_pipeline_uses_same_external_fields_but_drops_distance():
    x, y = frame(), np.arange(1, 10, dtype=float)
    model = build_no_distance_pipeline().fit(x, y)
    assert list(model.feature_names_in_) == FEATURES
    assert not any("distance_km" in v for v in model.named_steps["preprocessing"].get_feature_names_out())
    assert model.predict(x.iloc[:3]).tolist().count(model.predict(x.iloc[:3])[0]) == 3


def test_candidate_refuses_to_overwrite_v1():
    with pytest.raises(ValueError, match="штатной v1"):
        save_candidate(a.ROOT / "artifacts", build_pipeline(), frame(), np.arange(1,10), {}, "v1", a.ROOT / "training/train.py")


def test_http_mismatch_is_not_valid_model_evidence(tmp_path):
    x = pd.concat([frame().assign(aggregator=agg) for agg in ("A", "B", "C")], ignore_index=True)
    y = np.arange(1, len(x) + 1, dtype=float)
    manifest = {"dataset_version": "fixture", "data_file_sha256": "fixture"}
    save_candidate(tmp_path, build_pipeline(), x, y, manifest, "v1", a.ROOT / "training/train.py")
    runtime = load_runtime(tmp_path)

    class Response:
        status_code = 200
        def __init__(self, body): self.body = body
        def json(self): return self.body

    class Client:
        def get(self, path): return Response({"status": "ok", "model_version": "v1"})
        def post(self, path, json):
            value = runtime.predict(json) + (1.0 if json["request_id"] == "s02-inv-02" else 0)
            return Response({"request_id": json["request_id"], "eta_min": round(value, 1),
                             "fallback_used": False, **{k: runtime.info[k] for k in ("model_version", "code_version", "data_version")}})

    checks = {c["id"]: c for c in a.behavior_checks(Client(), runtime, a.load_policy(), a.load_cases())}
    assert checks["INV"]["status"] == a.FAIL
    assert checks["http_artifact_consistency"]["status"] == a.UNKNOWN


def test_holdout_requires_frozen_commit_before_data_access(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Запрещённый доступ к данным")
    def blocked():
        raise ValueError("Критерии не зафиксированы")
    monkeypatch.setattr(a, "frozen_commit", blocked)
    monkeypatch.setattr(a, "read_training", forbidden)
    monkeypatch.setattr(a, "read_holdout", forbidden)
    with pytest.raises(ValueError, match="не зафиксированы"):
        a.independent("v1", a.load_policy(), a.load_cases(), None)


def test_clean_git_policy_guard(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    policy, cases = docs / "acceptance.yaml", docs / "acceptance-cases.json"
    policy.write_bytes(a.POLICY.read_bytes())
    cases.write_bytes(a.CASES.read_bytes())
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, stderr=subprocess.STDOUT)
    git("init", "-q")
    git("add", "docs")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "fixture policy")
    monkeypatch.setattr(a, "ROOT", tmp_path)
    monkeypatch.setattr(a, "POLICY", policy)
    monkeypatch.setattr(a, "CASES", cases)
    assert a.frozen_commit() == git("rev-parse", "HEAD").decode().strip()
    policy.write_text("uncommitted edit", encoding="utf-8")
    with pytest.raises(ValueError, match="Git-коммите"):
        a.frozen_commit()


def test_holdout_reader_on_fabricated_fixture_only(tmp_path):
    # Fabricated rows, NOT generator output and NOT the real holdout.
    config = load_config(a.ROOT / "data/config.yaml")
    epoch = datetime.fromisoformat(config["clock"]["synthetic_epoch_utc"])
    path = tmp_path / "fictional.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        # Other splits deliberately contain invalid features/labels; they must not be parsed.
        writer.writerow({"dataset_split": "train", "actual_duration_min": "DO NOT PARSE"})
        for day in range(55, 73):
            event = epoch + timedelta(days=day-1, hours=10)
            for i in range(400):
                writer.writerow({"trip_id": f"fixture-{day}-{i}", "request_id": f"fixture-{day}-{i}",
                                 "day_index": day, "event_time": event.isoformat(), "distance_km": "3.000",
                                 "hour": 10, "pickup_area": "center", "aggregator": "A",
                                 "actual_duration_min": "10.000", "label_available_at": (event + timedelta(hours=24)).isoformat(),
                                 "dataset_split": "holdout"})
        writer.writerow({"dataset_split": "reserve", "actual_duration_min": "DO NOT PARSE"})
    x, y = a.read_holdout(path, config)
    assert len(x) == len(y) == 7200 and set(y) == {10.0}


def test_holdout_policy_freeze_is_not_silently_overwritten(tmp_path, monkeypatch):
    policy, cases = tmp_path / "policy.yaml", tmp_path / "cases.json"
    policy.write_bytes(a.POLICY.read_bytes())
    cases.write_bytes(a.CASES.read_bytes())
    monkeypatch.setattr(a, "POLICY", policy)
    monkeypatch.setattr(a, "CASES", cases)
    path = tmp_path / "holdout-freeze.json"
    first = a.freeze_holdout_policy(path, "first-commit", "snapshot")
    assert a.freeze_holdout_policy(path, "next-commit", "snapshot") == first
    assert first["first_git_commit"] == "first-commit"
    policy.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="изменены"):
        a.freeze_holdout_policy(path, "new-commit", "snapshot")
    assert json.loads(path.read_text()) == first


def test_training_reader_ignores_labels_of_other_splits(tmp_path):
    # Техническая фикстура: 21 600 train + по 7 200 заведомо нечисловых меток.
    # Это НЕ исходный синтетический снимок и не результат его приёмки.
    from training.baseline import EXPECTED_SPLITS, read_training
    from training.train import sha256_file
    path, manifest_path = tmp_path / "fixture.csv", tmp_path / "manifest.json"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for i in range(21600):
            area = ("north", "center", "south")[i % 3]
            writer.writerow({"dataset_split": "train", "distance_km": "3.0", "hour": 10,
                             "pickup_area": area, "aggregator": "A", "actual_duration_min": str(10 + i % 3)})
        for split in ("holdout", "reserve"):
            for _ in range(7200):
                writer.writerow({"dataset_split": split, "actual_duration_min": "DO NOT PARSE"})
    manifest_path.write_text(json.dumps({"rows": 36000, "split": EXPECTED_SPLITS,
                                        "synthetic": True, "dataset_version": "fixture",
                                        "data_file_sha256": sha256_file(path)}))
    x, y, manifest = read_training(path, manifest_path)
    assert len(y) == 21600 and fit_baseline(x, y) == {"north": 10., "center": 11., "south": 12.}
    assert manifest["dataset_version"] == "fixture"
    with path.open("a", encoding="utf-8") as f:
        f.write("tampered\n")
    with pytest.raises(ValueError, match="не соответствуют"):
        read_training(path, manifest_path)
