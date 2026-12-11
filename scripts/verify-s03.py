"""S03: технические испытания чистого локального коммита, без публикации.

Запуск: uv run --locked python scripts/verify-s03.py --holdout
Не применять для показа на семинаре. Исторические verify-s01/02 не запускаются.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import time
from uuid import uuid4
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ART = ROOT / "artifacts"
OUT = ART / "s03-release"
BASE = "715a98057bcbcc96d3d972ae533bce4c03459c4a"
S01 = "b001f6b276f6a1805909db5d8d637c6d5253a3c6"
FIRST_HOLDOUT = "3a18cb1bc1b3f5e99a9050dc4ec859f186153290"
BAD = "v1-no-distance"
BAD_DIR = ART / "candidates" / BAD
FREEZE = ART / "acceptance/holdout-freeze.json"
ARTIFACT_NAMES = ("model.joblib", "baseline.json", "build-info.json")
FIXED = {
    "uv.lock": "c30dbe2a019176d5d9ef240d95e78f6d0a49b61a4978df89d2d580675b71a8c9",
    "docs/acceptance.yaml": "1e4a6963407330c0ed4928547c4612726f8ab526e4402cf7016c35b4434e1239",
    "docs/acceptance-cases.json": "faa24e95906aea5afbb199de8e11374e5080317183eaee460fda154736ab11e5",
    "golden/inputs.jsonl": "27af8ccd2be44f6b785f4cf2876cef0eec77febd30fa2c53b4d9467bf930b801",
    "golden/expected.jsonl": "4cb0d5a37c12ab888500674e374322026b24e572df52ad359ccaede4feedb45a",
}
# Из опубликованного experiments/reports/s02-validation.md, а не текущего HTTP.
REPRODUCED = {
    "data/generated/historical.csv": "1bc0db363f798a1e42e098c2a55e4420600dc61f074d8ae2a1fbf222aad2e848",
    "artifacts/model.joblib": "dbf037b6ed7105c260b5af3d475660831677c5a60e21303af82cf9a270c4d462",
    "artifacts/baseline.json": "1bcf6ca5e2115029506f2c317a0da8c4706b6a13de0435572fb9dd4ddda47ce9",
    f"artifacts/candidates/{BAD}/model.joblib": "82bce9edbdfb8a34c1c1e3ec4936cba3f08a916a7fc1b90d6254b45cf726ba17",
    f"artifacts/candidates/{BAD}/baseline.json": "1bcf6ca5e2115029506f2c317a0da8c4706b6a13de0435572fb9dd4ddda47ce9",
}
ALLOWED = {
    ".dockerignore", "Dockerfile", "docs/api-contract.md", "experiments/parity-bug/Dockerfile",
    "experiments/parity-bug/broken_app.py", "service/app.py", "service/fallback.py",
    "service/inference.py", "service/schema.py", "tests/test_s01.py", "tests/test_s03.py",
    "training/candidates.py", "training/release.py", "training/train.py",
    "examples/s03/test_input_validation.py", "examples/s03/README.md", "scripts/verify-s03.py",
    "tests/test_verify_s03.py", "README.md", "docs/architecture.md", "docs/acceptance.md",
    "experiments/reports/s03-validation.md",
}
REQUIRED = ALLOWED - {"README.md", "docs/architecture.md", "docs/acceptance.md", "experiments/reports/s03-validation.md"}
S03_TESTS = {"test_wrong_type", "test_missing_field", "test_out_of_range", "test_null_distance",
             "test_unknown_aggregator", "test_normal_distance", "test_zero_distance"}
SUCCESS_FIELDS = {"request_id", "eta_min", "model_version", "code_version", "data_version", "fallback_used"}
VERSIONS = ("model_version", "code_version", "data_version")
BASE_REQUEST = {"distance_km": 12.4, "hour": 9, "pickup_area": "center", "aggregator": "B"}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    # Атомарная замена указателя на состояние попытки.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(*args, expected=0, log=None, env=None, timeout=600):
    """Каждая команда сохраняет фактический вывод, в том числе при отказе."""
    args = tuple(map(str, args))
    if log is not None:
        print(f"  $ {shlex.join(args)}", flush=True)
    try:
        p = subprocess.run(args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        if log is not None:
            output = getattr(exc, "stdout", "") or ""
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            log.write_text(f"$ {' '.join(args)}\n{output}\n{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise
    if log is not None:
        log.write_text(f"$ {shlex.join(args)}\n{p.stdout}\nexit={p.returncode}\n", encoding="utf-8")
        print(f"  Код {p.returncode} (ожидался {expected}); журнал: {log.name}", flush=True)
    require(p.returncode == expected, f"Команда {args}: код {p.returncode}, ожидается {expected}; {log or p.stdout[-1000:]}")
    return p.stdout.strip()


def check_hashes(values):
    for path, sha in values.items():
        require(digest(ROOT / path) == sha, f"Не совпала SHA-256: {path}")


def clean_commit():
    require(run("git", "status", "--porcelain", "--untracked-files=all") == "", "Сначала чистый локальный коммит S03")
    for tag, commit in (("s01", S01), ("s02", BASE)):
        require(run("git", "rev-parse", f"{tag}^{{commit}}") == commit, f"Неверная историческая ссылка {tag}")
    run("git", "merge-base", "--is-ancestor", BASE, "HEAD")
    changed = set(run("git", "diff", "--name-only", "--no-renames", BASE, "HEAD").splitlines())
    require(REQUIRED <= changed <= ALLOWED, f"Не согласован комплект: отсутствуют {sorted(REQUIRED-changed)}, лишние {sorted(changed-ALLOWED)}")
    require(all((ROOT / path).is_file() for path in changed), "Удаление файлов не предусмотрено")
    check_hashes(FIXED)
    return run("git", "rev-parse", "HEAD")


def verify_freeze(commit):
    require(FREEZE.is_file(), "Нужна исходная holdout-freeze.json из успешного S02; не создавайте новую")
    frozen = read_json(FREEZE)
    expected = {"first_git_commit": FIRST_HOLDOUT, "policy_sha256": FIXED["docs/acceptance.yaml"],
                "cases_sha256": FIXED["docs/acceptance-cases.json"], "data_sha256": REPRODUCED["data/generated/historical.csv"]}
    require(all(frozen.get(k) == v for k, v in expected.items())
            and datetime.fromisoformat(frozen["fixed_at_utc"]) == datetime(2026, 12, 1, 17, 17, 39, 501950, tzinfo=timezone.utc),
            "Запись фиксации не соответствует исходному S02")
    run("git", "merge-base", "--is-ancestor", FIRST_HOLDOUT, commit)
    return digest(FREEZE), frozen


def load_helper(filename):
    """Импортируем только проверенные функции прежних сценариев, не их main()."""
    spec = importlib.util.spec_from_file_location(filename.replace("-", "_"), ROOT / "scripts" / (filename + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_regression_xml(path):
    cases = ET.parse(path).getroot().findall(".//testcase")
    groups = {name: 0 for name in ("test_s01", "test_parity_http", "test_acceptance", "test_verify_s02", "test_s03", "test_verify_s03")}
    names = set()
    for case in cases:
        ident = (case.get("classname"), case.get("name"))
        require(ident not in names and all(case.find(k) is None for k in ("failure", "error", "skipped")),
                f"Непройденный или повторный тест: {ident}")
        names.add(ident)
        group = (ident[0] or "").split(".")[-1]
        if group in groups:
            groups[group] += 1
    require(groups["test_s01"] + groups["test_parity_http"] == 42 and groups["test_acceptance"] == 37
            and groups["test_verify_s02"] == 23 and groups["test_s03"] >= 51 and groups["test_verify_s03"] > 0,
            f"Не все регрессионные группы выполнены: {groups}")
    return {"passed": len(cases), "groups": groups}


def verify_teaching_xml(path):
    cases = ET.parse(path).getroot().findall(".//testcase")
    require(len(cases) == len(S03_TESTS) and {c.get("name") for c in cases} == S03_TESTS,
            "Учебный пример обязан выполнить ровно семь тестов")
    require(all(c.find(k) is None for c in cases for k in ("failure", "error", "skipped")), "Учебный тест не пройден")
    return {"passed": len(cases), "tests": sorted(S03_TESTS)}


def check_release_artifacts():
    check_hashes(REPRODUCED)
    from service.inference import load_runtime
    good, bad = load_runtime(ART), load_runtime(BAD_DIR)
    manifest = read_json(ROOT / "data/generated/manifest.json")
    for runtime, folder, version, recipe in ((good, ART, "v1", "training/train.py"),
                                             (bad, BAD_DIR, BAD, "training/candidates.py")):
        info = runtime.info
        require(info["model_version"] == version and info["train_rows"] == 21600
                and info["data_version"] == manifest["dataset_version"]
                and info["training_data_sha256"] == REPRODUCED["data/generated/historical.csv"]
                and info["training_source_sha256"] == digest(ROOT / recipe)
                and info["fallback_training_source_sha256"] == digest(ROOT / "training/baseline.py")
                and info["fallback_artifact_sha256"] == digest(folder / "baseline.json"), "Не согласованы артефакты")
    require(good.info["code_version"] == bad.info["code_version"] and good.info["code_version"].startswith("s03+"), "Неверная версия кода")
    return {str((folder / name).relative_to(ROOT)): digest(folder / name)
            for folder in (ART, BAD_DIR) for name in ARTIFACT_NAMES}


def inspect_image(tag):
    info = json.loads(run("docker", "image", "inspect", tag))[0]
    require(info["Os"] == "linux" and info["Architecture"] == "amd64" and info["Config"]["User"] == "10001:10001", "Неверная платформа/UID образа")
    return {"tag": tag, "image_id": info["Id"], "repo_digests": info.get("RepoDigests") or []}


def container_args(name, attempt, *, folder=None, network=True):
    args = ["docker", "run", "-d", "--name", name, "--label", f"ml-prod-s03-attempt={attempt}",
            "--platform", "linux/amd64", "--memory", "2g", "--cpus", "2", "-e", f"ML_DEMO_RELEASE_ID={name}"]
    if network:
        args += ["-p", "127.0.0.1::8000"]
    if folder is not None:
        args += ["--mount", f"type=bind,source={folder.resolve()},target=/app/artifacts,readonly"]
    return args


def start_container(name, attempt, image_id, directory, *, mounted=False):
    import httpx
    run(*container_args(name, attempt, folder=directory if mounted else None), image_id)
    cfg = json.loads(run("docker", "inspect", name))[0]
    require(cfg["Image"] == image_id and cfg["Config"]["Labels"]["ml-prod-s03-attempt"] == attempt, "Неверный контейнер")
    require(cfg["HostConfig"]["Memory"] == 2*1024**3 and cfg["HostConfig"]["NanoCpus"] == 2_000_000_000, "Не подтверждены CPU/память")
    require(run("docker", "exec", name, "python", "-c", "import os; print(os.getuid())") == "10001", "Не подтверждён UID")
    if mounted:
        mounts = [m for m in cfg["Mounts"] if m["Destination"] == "/app/artifacts"]
        require(len(mounts) == 1 and mounts[0]["Type"] == "bind" and mounts[0]["RW"] is False, "Кандидат не read-only")
    ports = cfg["NetworkSettings"]["Ports"]["8000/tcp"]
    require(len(ports) == 1 and ports[0]["HostIp"] == "127.0.0.1", "Порт должен быть loopback")
    url = "http://127.0.0.1:" + ports[0]["HostPort"]
    with httpx.Client(timeout=1, trust_env=False) as client:
        for _ in range(60):
            try:
                res = client.get(url + "/health")
                if res.status_code == 200 and res.json().get("status") == "ok":
                    break
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"Контейнер не готов: {name}")
    code = ("import hashlib,json,pathlib; p=pathlib.Path('/app/artifacts'); "
            f"print(json.dumps({{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in {ARTIFACT_NAMES!r}}}))")
    actual = json.loads(run("docker", "exec", name, "python", "-c", code))
    require(actual == {n: digest(directory / n) for n in ARTIFACT_NAMES}, "Внутри контейнера другой комплект артефактов")
    return {"name": name, "image_id": image_id, "url": url, "uid": 10001, "cpus": 2,
            "memory_bytes": 2*1024**3, "mount_readonly": mounted, "artifact_sha256": actual}


def cases():
    # Числа фиксированы до сетевой проверки. 31.0 — golden-008, 4.7 — прогноз
    # неизменной v1 S02 на том же входе с нулём; средние — из baseline S02.
    def make(key, payload, status, *, field=None, error_type=None, fallback=False, eta=None):
        return {"id": "s03-check-" + key, "payload": {**payload, "request_id": "s03-check-" + key},
                "status": status, "field": field, "error_type": error_type, "fallback": fallback, "eta": eta}
    return [
        make("type", {**BASE_REQUEST, "distance_km": "12.4"}, 422, field="distance_km", error_type="float_type"),
        make("missing", {k: v for k, v in BASE_REQUEST.items() if k != "distance_km"}, 422, field="distance_km", error_type="missing"),
        make("range", {**BASE_REQUEST, "distance_km": 400}, 422, field="distance_km", error_type="less_than_equal"),
        make("null", {**BASE_REQUEST, "distance_km": None}, 200, fallback=True, eta=24.2),
        make("category", {**BASE_REQUEST, "aggregator": "D"}, 422, field="aggregator", error_type="literal_error"),
        make("normal", BASE_REQUEST, 200, eta=31.0),
        make("zero", {**BASE_REQUEST, "distance_km": 0}, 200, eta=4.7),
        make("null-north", {**BASE_REQUEST, "distance_km": None, "pickup_area": "north"}, 200, fallback=True, eta=23.4),
        make("null-south", {**BASE_REQUEST, "distance_km": None, "pickup_area": "south"}, 200, fallback=True, eta=38.5),
        make("mixed", {**BASE_REQUEST, "distance_km": None, "hour": 24}, 422, field="hour", error_type="less_than_equal"),
    ]


def check_reply(case, status, body, info):
    require(status == case["status"] and isinstance(body, dict) and body.get("request_id") == case["id"], f"Неожиданный ответ {case['id']}")
    if status == 422:
        require(set(body) == {"request_id", "detail"} and isinstance(body["detail"], list)
                and any(e["loc"] == ["body", case["field"]] and e["type"] == case["error_type"] for e in body["detail"]), f"Неверная причина отказа {case['id']}")
    else:
        require(set(body) == SUCCESS_FIELDS and all(body[k] == info[k] for k in VERSIONS)
                and body["fallback_used"] is case["fallback"] and type(body["eta_min"]) in (int, float)
                and math.isfinite(body["eta_min"]) and body["eta_min"] == case["eta"], f"Неверный прогноз {case['id']}")


def check_log(case, raw, body, record, info, release_id):
    status = case["status"]
    fallback = case["fallback"]
    reason = "validation_error" if status == 422 else "missing_distance" if fallback else None
    require(record["request_id"] == case["id"] and record["release_id"] == release_id
            and record["request_body_sha256"] == hashlib.sha256(raw).hexdigest()
            and record["http_status"] == status and record["log_schema_version"] == 1
            and record["reason"] == reason and record["fallback_used"] is fallback
            and record["fallback_version"] == (info["fallback_version"] if fallback else None)
            and record["eta_min"] == body.get("eta_min") and all(record[k] == info[k] for k in VERSIONS), f"Журнал не соответствует запросу {case['id']}")
    expected_input = {k: v for k, v in case["payload"].items() if k != "request_id"}
    if case["field"] == "distance_km" and case["error_type"] == "float_type":
        expected_input["distance_km"] = "<invalid>"
    if case["field"] == "aggregator":
        expected_input["aggregator"] = "<invalid>"
    require(record["input"] == expected_input, f"Неверная форма входа в журнале {case['id']}")
    require(record["event_time"] is None and bool(record["observed_at"]), "Неверное время записи")
    if status == 422:
        require(record["latency_ms"] is None, "Отказ до маршрута не имеет времени внутри маршрута")
    if status == 200:
        require(type(record["latency_ms"]) in (int, float) and math.isfinite(record["latency_ms"])
                and record["latency_ms"] >= 0, "Неверная задержка маршрута")
    if status == 422 or fallback:
        require(record["model_input_sha256"] is None and record["inference_ms"] is None, "При отказе/fallback не должно быть входа основной модели")
    else:
        expected_input["distance_km"] = float(expected_input["distance_km"])
        canonical = json.dumps(expected_input, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        require(record["model_input_sha256"] == hashlib.sha256(canonical).hexdigest()
                and type(record["inference_ms"]) in (int, float) and math.isfinite(record["inference_ms"]) and record["inference_ms"] >= 0, "Неверные сведения об основном вычислении")


def http_contract(url, name, evidence, get_logs):
    import httpx
    info = read_json(ART / "build-info.json")
    outputs = []
    with httpx.Client(base_url=url, timeout=8, trust_env=False) as client:
        for case in cases():
            raw = json.dumps(case["payload"], separators=(",", ":")).encode("utf-8")
            res = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
            # Сохраняем фактические ответы даже если проверка ниже завершится ошибкой.
            outputs.append({"case": case, "raw": raw.decode(), "status": res.status_code, "response_text": res.text})
            write_json(evidence / "s03-http.json", outputs)
            check_reply(case, res.status_code, res.json(), info)
    logs = get_logs()
    (evidence / "s03-http.log").write_text(logs + "\n", encoding="utf-8")
    for item in outputs:
        case = item["case"]
        records = []
        for line in logs.splitlines():
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict) and value.get("request_id") == case["id"]:
                records.append(value)
        require(len(records) == 1, f"Ожидалась ровно одна запись для {case['id']}")
        check_log(case, item["raw"].encode(), json.loads(item["response_text"]), records[0], info, name)
        item["log"] = records[0]
    write_json(evidence / "s03-http.json", outputs)
    return {"passed": len(outputs), "cases": [item["case"]["id"] for item in outputs]}



def check_extra_http(bad, broken, evidence):
    # Проверяем также, что прежний изолированный кандидат использует свой
    # комплект и что дефектный адаптер сохраняет исторический контракт null.
    import httpx
    extra = []
    with httpx.Client(timeout=8, trust_env=False) as client:
        candidate_case = {**cases()[3], "id": "s03-check-candidate-null"}
        candidate_case["payload"] = {**candidate_case["payload"], "request_id": candidate_case["id"]}
        r = client.post(bad + "/predict", json=candidate_case["payload"])
        extra.append({"case": candidate_case, "status": r.status_code, "body": r.text})
        write_json(evidence / "s03-http-extra.json", extra)
        check_reply(candidate_case, r.status_code, r.json(), read_json(BAD_DIR / "build-info.json"))
        r = client.post(broken + "/predict", json={**BASE_REQUEST, "distance_km": None, "request_id": "s03-check-legacy-null"})
        extra.append({"id": "s03-check-legacy-null", "status": r.status_code, "body": r.text})
        write_json(evidence / "s03-http-extra.json", extra)
        require(r.status_code == 422 and set(r.json()) == {"request_id", "detail"}
                and r.json()["request_id"] == "s03-check-legacy-null"
                and any(e["loc"] == ["body", "distance_km"] for e in r.json()["detail"]), "Нарушен исторический контракт дефектного адаптера")
    return {"candidate_null": "PASS", "legacy_null_rejected": "PASS"}

def negative_startup(name, attempt, image_id, evidence, problem):
    folder = evidence / ("invalid-" + problem)
    folder.mkdir()
    for artifact in ARTIFACT_NAMES:
        if problem == "missing" and artifact == "baseline.json":
            continue
        shutil.copy2(ART / artifact, folder / artifact)
    if problem == "tampered":
        with (folder / "baseline.json").open("ab") as fp:
            fp.write(b"\n")
    run(*container_args(name, attempt, folder=folder, network=False), image_id)
    for _ in range(60):
        state = json.loads(run("docker", "inspect", name))[0]["State"]
        if state["Status"] == "exited":
            break
        time.sleep(1)
    else:
        raise RuntimeError("Контейнер с некорректным baseline не завершился")
    logs = run("docker", "logs", name)
    (evidence / f"startup-{problem}.log").write_text(logs + "\n", encoding="utf-8")
    message = "baseline.json недоступен" if problem == "missing" else "Несовпадение SHA-256 запасного артефакта"
    require(state["ExitCode"] != 0 and message in logs and "Application startup complete" not in logs, "Не подтверждён отказ по причине baseline")
    return {"problem": problem, "exit_code": state["ExitCode"], "reason": message}


def acceptance_run(candidate, mode, evidence, label, commit, helper, url=None):
    source = ART / "acceptance" / f"{mode}-{candidate}.json"
    source.parent.mkdir(parents=True, exist_ok=True)
    # Не затираем локальные свидетельства старого запуска без архивной копии.
    if source.is_file():
        shutil.copy2(source, evidence / f"previous-{label}.json")
        source.unlink()
    args = [sys.executable, "-m", "tests.acceptance", "--candidate", candidate, f"--{mode}"]
    if url:
        args += ["--url", url]
    try:
        run(*args, expected=0 if candidate == "v1" else 1, log=evidence / f"{label}.log")
    finally:
        if source.is_file():
            shutil.copy2(source, evidence / f"{label}.json")
    report = read_json(evidence / f"{label}.json")
    helper.validate_report(report, candidate, commit, mode="holdout" if mode == "holdout" else "internal_validation",
                           transport="network_http" if url else "asgi_testclient")
    if mode == "holdout":
        row = next(r for r in report["slices"] if r["slice"] == "all")
        require(row["baseline"]["large_errors"] == 5262 and row["candidate"]["large_errors"] == (2036 if candidate == "v1" else 5252), "Изменились ранее зафиксированные результаты S02")
        failed = {c["id"] for c in report["checks"] if c["status"] == "FAIL"}
        require(failed == (set() if candidate == "v1" else {"overall", "baseline_gain", "slice/short", "slice/long", "slice/south/long", "MFT"}), "Изменился исход восьми условий S02")
    return report


def teaching_run(candidate, url, evidence, helper):
    xml = evidence / f"teaching-s02-{candidate}.xml"
    run(sys.executable, "-m", "pytest", "-q", "-s", "--tb=line", "examples/s02/test_acceptance.py", "--junitxml", xml,
        expected=0 if candidate == "v1" else 1, log=evidence / f"teaching-s02-{candidate}.log",
        env={**os.environ, "S02_CANDIDATE": candidate, "S02_URL": url})
    return helper.check_teaching_xml(xml, candidate)


def cleanup(attempt, evidence):
    """Удаляем только контейнеры с уникальной меткой попытки, сохраняем их логи."""
    errors = []
    try:
        ids = run("docker", "ps", "-aq", "--filter", f"label=ml-prod-s03-attempt={attempt}").splitlines()
    except Exception as exc:
        return [str(exc)]
    for cid in ids:
        try:
            name = run("docker", "inspect", "--format", "{{.Name}}", cid).lstrip("/")
            (evidence / f"container-{name}.log").write_text(run("docker", "logs", cid) + "\n", encoding="utf-8")
        except Exception as exc:
            errors.append(str(exc))
        try:
            run("docker", "rm", "-f", cid)
        except Exception as exc:
            errors.append(str(exc))
    try:
        require(not run("docker", "ps", "-aq", "--filter", f"label=ml-prod-s03-attempt={attempt}"), "Остались контейнеры попытки")
    except Exception as exc:
        errors.append(str(exc))
    return errors


def execute(record, evidence):
    def stage(name):
        record["stage"] = name
        write_json(OUT / "latest-attempt.json", record)
        explanations = {
            "environment": "Проверяем исходный коммит, среду, прежний аудит и freeze-запись",
            "train_only_preflight": "Проверяем обе модели внутри train, без holdout",
            "training_and_regression": "Воспроизводим артефакты и выполняем весь pytest",
            "docker_build_and_http": "Собираем образы, проверяем HTTP, журнал, регрессию S01 и учебные тесты S03",
            "negative_startup": "Проверяем отказ запуска с отсутствующим и изменённым baseline",
            "s02_acceptance_regression": "Повторяем приёмку S02 на прежнем holdout без изменения условий",
            "final_integrity": "Сверяем неизменность коммита, артефактов и исходной freeze-записи",
            "complete": "Все обязательные этапы выполнены; сохраняем доказательства и очищаем контейнеры",
        }
        print(f"\n[S03] {name}: {explanations[name]}", flush=True)

    stage("environment")
    require(sys.platform == "linux" and platform.machine() == "x86_64" and sys.version_info[:2] == (3, 13), "Нужны Linux/WSL2 x86_64 и Python 3.13")
    require(Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), "Запустите из проектной .venv через uv run --locked")
    require(all(os.environ.get(k) == "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")), "Установите три переменные потоков в 1 (см. инструкцию)")
    require(not os.environ.get("ML_DEMO_ARTIFACT_DIR"), "Уберите ML_DEMO_ARTIFACT_DIR из окружения проверки")
    uv = run("uv", "--version")
    require(uv.split()[1] == "0.13.9", "Нужен uv 0.13.9")
    commit = clean_commit()
    freeze_sha, frozen = verify_freeze(commit)
    shutil.copy2(FREEZE, evidence / "holdout-freeze.json")
    h1, h2 = load_helper("verify-s01"), load_helper("verify-s02")
    audit = h1.verify_audit()
    require(audit["uv"] == uv and audit["python"] == sys.version.split()[0], "Исторический аудит относится к другой среде")
    run("uv", "sync", "--locked", "--no-build", log=evidence / "uv-sync.log")
    run("uv", "pip", "check", "--python", sys.executable, log=evidence / "uv-pip-check.log")
    run("docker", "version", log=evidence / "docker-version.log")
    record.update(git_commit=commit, python=sys.version.split()[0], uv_version=uv, platform=platform.platform(),
                  dependency_audit=audit, dependency_audit_reused=True, freeze_sha256=freeze_sha,
                  docker_version=run("docker", "version", "--format", "{{.Server.Version}}"))
    stage("train_only_preflight")
    pre_good = acceptance_run("v1", "preflight", evidence, "preflight-v1", commit, h2)
    pre_bad = acceptance_run(BAD, "preflight", evidence, "preflight-no-distance", commit, h2)
    require(pre_good["train_only_rows_sha256"] == pre_bad["train_only_rows_sha256"], "Разные train-only снимки")
    stage("training_and_regression")
    for module in ("data.generate", "training.train", "training.candidates"):
        run(sys.executable, "-m", module, log=evidence / f"{module}.log")
    before = check_release_artifacts()
    record["artifact_sha256"] = before
    record["data_manifest"] = read_json(ROOT / "data/generated/manifest.json")
    xml = evidence / "pytest.xml"
    run(sys.executable, "-m", "pytest", "-q", "tests", "--junitxml", xml, log=evidence / "pytest.log")
    record["pytest"] = verify_regression_xml(xml)
    stage("docker_build_and_http")
    prefix = f"s03-{commit[:12]}-{evidence.name[:12]}"
    tags = {"good": f"ml-prod-demo:{prefix}", "broken": f"ml-prod-demo:{prefix}-parity-bug"}
    for key, dockerfile in (("good", "Dockerfile"), ("broken", "experiments/parity-bug/Dockerfile")):
        run("docker", "build", "--platform", "linux/amd64", "-t", tags[key], "-f", dockerfile, ".",
            log=evidence / f"build-{key}.log", timeout=1800)
    images = {key: inspect_image(tag) for key, tag in tags.items()}
    record["images"] = images
    record["containers_started"] = True  # Отсюда нужна очистка даже при падении docker run.
    containers = {}
    for key, image, folder, mounted in (("good", "good", ART, False), ("broken", "broken", ART, False), ("no_distance", "good", BAD_DIR, True)):
        containers[key] = start_container(prefix + "-" + key.replace("_", "-"), evidence.name, images[image]["image_id"], folder, mounted=mounted)
    record["containers"] = containers
    good, broken, bad = (containers[k]["url"] for k in ("good", "broken", "no_distance"))
    parity = [h1.check(good, "good"), h1.check(broken, "broken"), h1.check(good, "good")]
    write_json(evidence / "s01-parity.json", parity)
    record["parity"] = [r["passed"] for r in parity]
    record["http_contract"] = http_contract(good, containers["good"]["name"], evidence, lambda: run("docker", "logs", containers["good"]["name"]))
    record["extra_http"] = check_extra_http(bad, broken, evidence)
    traces = {key: h2.verify_trace(container["name"], container["url"],
                                    read_json((BAD_DIR if key == "no_distance" else ART) / "build-info.json"),
                                    evidence / f"trace-{key}.log") for key, container in containers.items()}
    require(traces["good"]["model_input_sha256"] != traces["broken"]["model_input_sha256"]
            and traces["good"]["eta_min"] != traces["broken"]["eta_min"], "Не воспроизведён дефект S01 в журнале")
    record["trace"] = traces
    xml = evidence / "teaching-s03.xml"
    run(sys.executable, "-m", "pytest", "-q", "-s", "examples/s03/test_input_validation.py", "--junitxml", xml,
        log=evidence / "teaching-s03.log", env={**os.environ, "S03_URL": good})
    record["teaching_s03"] = verify_teaching_xml(xml)
    stage("negative_startup")
    record["negative_startup"] = [negative_startup(prefix + "-" + problem, evidence.name, images["good"]["image_id"], evidence, problem)
                                  for problem in ("missing", "tampered")]
    require(clean_commit() == commit and check_release_artifacts() == before and verify_freeze(commit)[0] == freeze_sha,
            "Коммит, артефакты или freeze изменились до повторной приёмки")
    stage("s02_acceptance_regression")
    first = acceptance_run("v1", "holdout", evidence, "holdout-v1-first", commit, h2, good)
    rejected = acceptance_run(BAD, "holdout", evidence, "holdout-no-distance", commit, h2, bad)
    repeat = acceptance_run("v1", "holdout", evidence, "holdout-v1-repeat", commit, h2, good)
    h2.verify_comparison(first, rejected, repeat)
    for report, container in ((first, containers["good"]), (rejected, containers["no_distance"]), (repeat, containers["good"])):
        hashes = container["artifact_sha256"]
        require(report["holdout_freeze"] == frozen and report["build_info_sha256"] == hashes["build-info.json"]
                and report["model_info"]["model_artifact_sha256"] == hashes["model.joblib"]
                and report["model_info"]["fallback_artifact_sha256"] == hashes["baseline.json"], "Отчёт не связан с испытанной сборкой")
    record["acceptance"] = {"v1_first": first, "no_distance": rejected, "v1_repeat": repeat}
    record["teaching_s02"] = {"v1": teaching_run("v1", good, evidence, h2), BAD: teaching_run(BAD, bad, evidence, h2)}
    stage("final_integrity")
    require(clean_commit() == commit and check_release_artifacts() == before and verify_freeze(commit)[0] == freeze_sha,
            "Коммит, артефакты или freeze изменились во время испытаний")
    for label, folder in (("v1", ART), (BAD, BAD_DIR)):
        target = evidence / label
        target.mkdir()
        for name in ARTIFACT_NAMES:
            shutil.copy2(folder / name, target / name)
    stage("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", required=True, help="Разрешить повторную проверку прежней holdout после технических проверок")
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    # Эксклюзивный локальный lock: параллельные прогоны могут портить артефакты.
    lock = OUT / "active.lock"
    with lock.open("x", encoding="utf-8") as fp:
        fp.write(str(os.getpid()) + "\n")
    try:
        (OUT / "release.json").unlink(missing_ok=True)
        evidence = OUT / "runs" / uuid4().hex
        evidence.mkdir(parents=True)
        record = {"status": "IN_PROGRESS", "stage": "initializing", "base_commit": BASE,
                  "started_at_utc": now(), "run_dir": str(evidence.relative_to(ROOT)),
                  "containers_started": False, "manual_rehearsal": "NOT_TESTED", "published": False}
        write_json(OUT / "latest-attempt.json", record)
        try:
            execute(record, evidence)
        except BaseException as exc:
            record.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            errors = cleanup(evidence.name, evidence) if record["containers_started"] else []
            if errors:
                record.update(status="FAIL", cleanup_errors=errors)
            if record["status"] == "IN_PROGRESS" and record["stage"] == "complete":
                record["status"] = "PASS"
            elif record["status"] == "IN_PROGRESS":
                record["status"] = "FAIL"
            record["finished_at_utc"] = now()
            record["evidence_sha256"] = {p.relative_to(evidence).as_posix(): digest(p) for p in sorted(evidence.rglob("*")) if p.is_file()}
            write_json(evidence / "attempt.json", record)
            write_json(OUT / "latest-attempt.json", record)
            if record["status"] == "PASS":
                write_json(evidence / "release.json", record)
                write_json(OUT / "release.json", record)
            print(f"[S03] {record['status']}: {evidence.relative_to(ROOT)}", flush=True)
        require(record["status"] == "PASS", "Технические испытания не завершены успешно")
        print("Технические испытания пройдены; ручная репетиция и публикация НЕ выполнены.", flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
