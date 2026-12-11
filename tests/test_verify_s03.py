"""Проверки оркестратора S03 без Docker и без открытия holdout."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def v():
    spec = importlib.util.spec_from_file_location("verify_s03_tested", ROOT / "scripts/verify-s03.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def xml_report(path, tests):
    suite = ET.Element("testsuite")
    for module, name, problem in tests:
        case = ET.SubElement(suite, "testcase", classname=module, name=name)
        if problem:
            ET.SubElement(case, problem)
    ET.ElementTree(suite).write(path, encoding="utf-8")
    return path


def test_exact_teaching_set(v, tmp_path):
    tests = [("teaching", name, None) for name in sorted(v.S03_TESTS)]
    path = xml_report(tmp_path / "ok.xml", tests)
    assert v.verify_teaching_xml(path)["passed"] == 7
    with pytest.raises(RuntimeError):
        v.verify_teaching_xml(xml_report(path, tests[:-1]))
    with pytest.raises(RuntimeError):
        v.verify_teaching_xml(xml_report(path, tests[:-1] + [("teaching", tests[0][1], None)]))


@pytest.mark.parametrize("problem", ["failure", "error", "skipped"])
def test_teaching_xml_cannot_pass_unexecuted_test(v, tmp_path, problem):
    tests = [("teaching", name, problem if i == 0 else None) for i, name in enumerate(sorted(v.S03_TESTS))]
    with pytest.raises(RuntimeError):
        v.verify_teaching_xml(xml_report(tmp_path / "bad.xml", tests))


def test_regression_requires_all_suites(v, tmp_path):
    groups = {"test_s01": 18, "test_parity_http": 24, "test_acceptance": 37,
              "test_verify_s02": 23, "test_s03": 51, "test_verify_s03": 1}
    tests = [("tests." + g, f"test_{n}", None) for g, count in groups.items() for n in range(count)]
    path = tmp_path / "regression.xml"
    assert v.verify_regression_xml(xml_report(path, tests))["passed"] == 154
    with pytest.raises(RuntimeError):
        v.verify_regression_xml(xml_report(path, tests[:-1]))
    with pytest.raises(RuntimeError):
        v.verify_regression_xml(xml_report(path, tests[:-1] + [("tests.test_verify_s03", "test_0", "skipped")]))


def test_release_validation_requires_original_freeze(v, monkeypatch, tmp_path):
    freeze = tmp_path / "holdout-freeze.json"
    monkeypatch.setattr(v, "FREEZE", freeze)
    monkeypatch.setattr(v, "run", lambda *a, **k: "")
    with pytest.raises(RuntimeError, match="исходная"):
        v.verify_freeze("head")
    record = {"first_git_commit": v.FIRST_HOLDOUT, "fixed_at_utc": "2026-12-01T17:17:39.501950+00:00",
              "policy_sha256": v.FIXED["docs/acceptance.yaml"], "cases_sha256": v.FIXED["docs/acceptance-cases.json"],
              "data_sha256": v.REPRODUCED["data/generated/historical.csv"]}
    freeze.write_text(json.dumps(record))
    assert v.verify_freeze("head")[1] == record
    freeze.write_text(json.dumps({**record, "first_git_commit": "new"}))
    with pytest.raises(RuntimeError, match="S02"):
        v.verify_freeze("head")


def test_cases_are_fixed_before_network(v):
    cases = v.cases()
    assert len({c["id"] for c in cases}) == len(cases) == 10
    assert [c["status"] for c in cases[:5]] == [422, 422, 422, 200, 422]
    assert [c["eta"] for c in cases[5:9]] == [31.0, 4.7, 23.4, 38.5]
    assert cases[6]["fallback"] is False and cases[3]["fallback"] is True
    assert "distance_km" not in cases[1]["payload"]


def correct_reply(v, case):
    info = {"model_version": "v1", "code_version": "s03+example", "data_version": "data",
            "fallback_version": "area-mean-v1"}
    if case["status"] == 422:
        body = {"request_id": case["id"], "detail": [{"loc": ["body", case["field"]], "type": case["error_type"]}]}
    else:
        body = {"request_id": case["id"], "eta_min": case["eta"], "fallback_used": case["fallback"],
                **{k: info[k] for k in v.VERSIONS}}
    return info, body


@pytest.mark.parametrize("index", range(10))
def test_reply_requires_matching_semantics(v, index):
    case = v.cases()[index]
    info, body = correct_reply(v, case)
    v.check_reply(case, case["status"], body, info)
    with pytest.raises(RuntimeError):
        v.check_reply(case, 500, body, info)
    with pytest.raises(RuntimeError):
        v.check_reply(case, case["status"], {**body, "request_id": "other"}, info)
    if case["status"] == 200:
        with pytest.raises(RuntimeError):
            v.check_reply(case, 200, {**body, "fallback_used": not case["fallback"]}, info)
        with pytest.raises(RuntimeError):
            v.check_reply(case, 200, {**body, "eta_min": case["eta"] + 1}, info)
    else:
        with pytest.raises(RuntimeError):
            v.check_reply(case, 422, {**body, "eta_min": 3.0}, info)
        with pytest.raises(RuntimeError):
            v.check_reply(case, 422, {**body, "detail": []}, info)


def test_log_checks_fallback_provenance(v):
    case = v.cases()[3]
    info, body = correct_reply(v, case)
    raw = json.dumps(case["payload"]).encode()
    record = {**body, "http_status": 200, "log_schema_version": 1, "reason": "missing_distance",
              "fallback_version": info["fallback_version"], "release_id": "attempt", "event_time": None,
              "observed_at": "2026-12-08T10:00:00+00:00", "latency_ms": 1.0,
              "input": {k: val for k, val in case["payload"].items() if k != "request_id"},
              "request_body_sha256": hashlib.sha256(raw).hexdigest(), "model_input_sha256": None, "inference_ms": None}
    v.check_log(case, raw, body, record, info, "attempt")
    for k, wrong in {"fallback_used": False, "model_input_sha256": "hash", "inference_ms": 1.0,
                     "reason": None, "request_body_sha256": "bad", "fallback_version": "wrong"}.items():
        with pytest.raises(RuntimeError):
            v.check_log(case, raw, body, {**record, k: wrong}, info, "attempt")


def test_container_args_are_loopback_and_readonly(v, tmp_path):
    args = v.container_args("s03-one", "attempt", folder=tmp_path)
    assert "127.0.0.1::8000" in args
    assert f"type=bind,source={tmp_path.resolve()},target=/app/artifacts,readonly" in args
    assert "ml-prod-s03-attempt=attempt" in args
    assert "-p" not in v.container_args("s03-negative", "attempt", network=False)


def test_cleanup_scoped_to_attempt(v, monkeypatch, tmp_path):
    called = []
    remaining = ["id-one"]
    def run(*args, **kwargs):
        called.append(args)
        if args[:2] == ("docker", "ps"):
            assert args[-1] == "label=ml-prod-s03-attempt=attempt"
            return "\n".join(remaining)
        if args[:2] == ("docker", "inspect"):
            return "/s03-one"
        if args[:2] == ("docker", "logs"):
            return "evidence"
        if args[:2] == ("docker", "rm"):
            assert args[-1] == "id-one"
            remaining.clear()
            return ""
        raise AssertionError(args)
    monkeypatch.setattr(v, "run", run)
    assert v.cleanup("attempt", tmp_path) == []
    assert (tmp_path / "container-s03-one.log").read_text().strip() == "evidence"
    assert len([a for a in called if a[:2] == ("docker", "rm")]) == 1


@pytest.mark.parametrize("outcome", ["success", "error", "cleanup_error", "incomplete"])
def test_release_only_after_complete_and_cleanup(v, monkeypatch, tmp_path, outcome):
    monkeypatch.setattr(v, "ROOT", tmp_path)
    monkeypatch.setattr(v, "OUT", tmp_path / "release")
    monkeypatch.setattr(sys, "argv", ["verify-s03.py", "--holdout"])
    v.OUT.mkdir()
    (v.OUT / "release.json").write_text('{"old": true}')
    def execute(record, evidence):
        record["containers_started"] = True
        if outcome == "error":
            raise RuntimeError("simulated failure")
        record["stage"] = "incomplete" if outcome == "incomplete" else "complete"
        (evidence / "proof.txt").write_text("mock")
    monkeypatch.setattr(v, "execute", execute)
    monkeypatch.setattr(v, "cleanup", lambda *a: ["cleanup failure"] if outcome == "cleanup_error" else [])
    if outcome == "success":
        v.main()
        assert v.read_json(v.OUT / "release.json")["status"] == "PASS"
    else:
        with pytest.raises(RuntimeError):
            v.main()
        assert not (v.OUT / "release.json").exists()
    record = v.read_json(v.OUT / "latest-attempt.json")
    assert record["status"] == ("PASS" if outcome == "success" else "FAIL")
    assert record["manual_rehearsal"] == "NOT_TESTED" and record["published"] is False
    assert not (v.OUT / "active.lock").exists()
    assert (tmp_path / record["run_dir"] / "attempt.json").is_file()


def test_parallel_attempt_does_not_replace_existing_record(v, monkeypatch, tmp_path):
    monkeypatch.setattr(v, "ROOT", tmp_path)
    monkeypatch.setattr(v, "OUT", tmp_path / "release")
    monkeypatch.setattr(sys, "argv", ["verify-s03.py", "--holdout"])
    v.OUT.mkdir()
    (v.OUT / "active.lock").write_text("already running")
    (v.OUT / "latest-attempt.json").write_text("previous")
    with pytest.raises(FileExistsError):
        v.main()
    assert (v.OUT / "latest-attempt.json").read_text() == "previous"


@pytest.mark.parametrize("fail_before_holdout", [False, True])
def test_execute_orders_holdout_after_all_technical_checks(v, tmp_path, monkeypatch, fail_before_holdout):
    """Проверяем реальную последовательность execute; транспорт/процессы заменены fixture."""
    from types import SimpleNamespace
    root = tmp_path
    art = root / "artifacts"
    out = art / "s03-release"
    bad = art / "candidates" / v.BAD
    evidence = out / "runs" / "test-run"
    evidence.mkdir(parents=True)
    bad.mkdir(parents=True)
    freeze = art / "acceptance" / "holdout-freeze.json"
    freeze.parent.mkdir()
    frozen = {"first_git_commit": v.FIRST_HOLDOUT}
    freeze.write_text(json.dumps(frozen))
    manifest = root / "data/generated/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{}')
    for folder in (art, bad):
        for name in v.ARTIFACT_NAMES:
            (folder / name).write_text('{}')
    for key, value in {"ROOT": root, "ART": art, "OUT": out, "BAD_DIR": bad, "FREEZE": freeze}.items():
        monkeypatch.setattr(v, key, value)
    monkeypatch.setattr(v.sys, "prefix", str(root / ".venv"))
    monkeypatch.setattr(v.platform, "machine", lambda: "x86_64")
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(k, "1")
    monkeypatch.delenv("ML_DEMO_ARTIFACT_DIR", raising=False)
    calls = []
    hashes = {n: v.digest(art / n) for n in v.ARTIFACT_NAMES}
    h1 = SimpleNamespace(verify_audit=lambda: {"uv": "uv 0.13.9", "python": sys.version.split()[0]},
                         check=lambda url, variant: {"passed": 20 if variant == "good" else 6})
    h2 = SimpleNamespace(verify_trace=lambda name, url, info, log: {"model_input_sha256": name, "eta_min": 1 if name.endswith("broken") else 2},
                         verify_comparison=lambda *args: calls.append("comparison"))
    monkeypatch.setattr(v, "load_helper", lambda name: h1 if name == "verify-s01" else h2)
    monkeypatch.setattr(v, "clean_commit", lambda: "c"*40)
    monkeypatch.setattr(v, "verify_freeze", lambda commit: (v.digest(freeze), frozen))
    monkeypatch.setattr(v, "check_release_artifacts", lambda: hashes)
    def run(*args, **kwargs):
        if args == ("uv", "--version"):
            return "uv 0.13.9"
        if args[:2] == ("docker", "version"):
            return "29.9.3"
        if args[:2] == ("docker", "build"):
            calls.append("build")
        if "pytest" in args:
            calls.append("teaching-s03" if "examples/s03/test_input_validation.py" in args else "pytest")
        return ""
    monkeypatch.setattr(v, "run", run)
    monkeypatch.setattr(v, "verify_regression_xml", lambda path: {"passed": 178})
    monkeypatch.setattr(v, "inspect_image", lambda tag: {"image_id": tag})
    monkeypatch.setattr(v, "start_container", lambda name, *args, **kw: {"name": name, "url": name, "artifact_sha256": hashes})
    monkeypatch.setattr(v, "http_contract", lambda *a: calls.append("http") or {"passed": 10})
    monkeypatch.setattr(v, "check_extra_http", lambda *a: {"candidate_null": "PASS"})
    monkeypatch.setattr(v, "verify_teaching_xml", lambda path: {"passed": 7})
    def negative(*args):
        calls.append("negative-" + args[-1])
        if fail_before_holdout:
            raise RuntimeError("negative failed")
        return {"exit_code": 3}
    monkeypatch.setattr(v, "negative_startup", negative)
    def acceptance(candidate, mode, evidence, label, commit, helper, url=None):
        calls.append(label)
        if mode == "preflight":
            return {"train_only_rows_sha256": "train"}
        return {"holdout_freeze": frozen, "build_info_sha256": hashes["build-info.json"],
                "model_info": {"model_artifact_sha256": hashes["model.joblib"], "fallback_artifact_sha256": hashes["baseline.json"]}}
    monkeypatch.setattr(v, "acceptance_run", acceptance)
    monkeypatch.setattr(v, "teaching_run", lambda *a: calls.append("teaching-s02") or {"passed": 8})
    record = {"containers_started": False}
    if fail_before_holdout:
        with pytest.raises(RuntimeError, match="negative failed"):
            v.execute(record, evidence)
        assert not any(c.startswith("holdout-") for c in calls)
    else:
        v.execute(record, evidence)
        assert record["stage"] == "complete"
        assert calls.index("preflight-v1") < calls.index("pytest") < calls.index("build") < calls.index("http") < calls.index("teaching-s03") < calls.index("negative-tampered") < calls.index("holdout-v1-first") < calls.index("holdout-no-distance") < calls.index("holdout-v1-repeat") < calls.index("teaching-s02")
        assert (evidence / "v1/baseline.json").is_file()
