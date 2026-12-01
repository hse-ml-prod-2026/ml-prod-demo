"""Комплексное испытание S02 на Linux/WSL2. Не публикует код и теги.

Использование: uv run --locked python scripts/verify-s02.py --holdout
До этой команды зафиксируйте согласованные условия и весь комплект в Git.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from uuid import uuid4
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ART / "s02-release"
BASE = "b001f6b276f6a1805909db5d8d637c6d5253a3c6"
BAD = "v1-no-distance"
POLICY_HASHES = {
    "docs/acceptance.yaml": "1e4a6963407330c0ed4928547c4612726f8ab526e4402cf7016c35b4434e1239",
    "docs/acceptance-cases.json": "faa24e95906aea5afbb199de8e11374e5080317183eaee460fda154736ab11e5",
    "uv.lock": "c30dbe2a019176d5d9ef240d95e78f6d0a49b61a4978df89d2d580675b71a8c9",
}
S01_HASHES = {
    "golden/inputs.jsonl": "27af8ccd2be44f6b785f4cf2876cef0eec77febd30fa2c53b4d9467bf930b801",
    "golden/expected.jsonl": "4cb0d5a37c12ab888500674e374322026b24e572df52ad359ccaede4feedb45a",
    "artifacts/model.joblib": "dbf037b6ed7105c260b5af3d475660831677c5a60e21303af82cf9a270c4d462",
    "artifacts/build-info.json": "f0b7fd98acdef940e512961a767f653e43d941924066dc04aa99d685b5b81c54",
}
ALLOWED = {
    "README.md", ".dockerignore", "docs/architecture.md", "docs/acceptance.md",
    "docs/acceptance.yaml", "docs/acceptance-cases.json", "training/baseline.py",
    "training/candidates.py", "tests/acceptance.py", "tests/test_acceptance.py",
    "tests/test_verify_s02.py", "scripts/verify-s02.py",
    "experiments/reports/s02-preflight.md", "experiments/reports/s02-validation.md",
    "examples/s02/test_acceptance.py",
}
CHECK_IDS = {"overall", "baseline_gain", "slice/short", "slice/long", "slice/south/long", "INV", "DIR", "MFT"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(*args, expected=0, log=None, env=None):
    """Сохраняем объединённый stdout/stderr даже при ненулевом коде."""
    p = subprocess.run(args, cwd=ROOT, env=env, text=True, encoding="utf-8", errors="replace",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if log is not None:
        log.write_text(f"$ {' '.join(map(str, args))}\n{p.stdout}\nexit={p.returncode}\n", encoding="utf-8")
        print(p.stdout, end="", flush=True)
    require(p.returncode == expected, f"Команда {args}: код {p.returncode}, ожидался {expected}; {log or p.stdout[-2000:]}")
    return p.stdout.strip()


TEACHING_CONDITIONS = {
    "test_e5": "E5", "test_baseline_gain": "baseline_gain",
    "test_slice_short": "short", "test_slice_long": "long",
    "test_slice_south_long": "south/long", "test_inv": "INV",
    "test_dir": "DIR", "test_mft": "MFT",
}


def check_teaching_xml(path, candidate):
    """Код 1 pytest недостаточен: должны упасть именно шесть условий, без ERROR."""
    require(candidate in ("v1", BAD), "Неизвестный учебный кандидат")
    cases = ET.parse(path).getroot().findall(".//testcase")
    names = [c.get("name") for c in cases]
    require(len(names) == len(TEACHING_CONDITIONS) and set(names) == set(TEACHING_CONDITIONS),
            "Учебный пример должен выполнить ровно восемь тестов")
    expected_failed = set() if candidate == "v1" else set(TEACHING_CONDITIONS) - {"test_inv", "test_dir"}
    failed = set()
    for case in cases:
        name = case.get("name")
        require(case.find("error") is None and case.find("skipped") is None,
                f"Учебный тест {name} не был корректно выполнен")
        failure = case.find("failure")
        if failure is not None:
            require(f"S02 condition: {TEACHING_CONDITIONS[name]}" in failure.get("message", ""),
                    f"Техническая ошибка вместо нарушения учебного условия {name}")
            failed.add(name)
    require(failed == expected_failed, f"Неожиданные нарушения учебных тестов: {sorted(failed)}")
    return {"candidate": candidate, "passed": len(names) - len(failed),
            "failed": len(failed), "failed_tests": sorted(failed)}


def teaching_run(candidate, url, evidence):
    label = "teaching-" + candidate
    report = evidence / f"{label}.xml"
    env = {**os.environ, "S02_CANDIDATE": candidate, "S02_URL": url}
    run(sys.executable, "-m", "pytest", "-q", "-s", "--tb=line",
        "examples/s02/test_acceptance.py", "--junitxml", str(report),
        expected=0 if candidate == "v1" else 1, log=evidence / f"{label}.log", env=env)
    return check_teaching_xml(report, candidate)


def clean_commit():
    require(run("git", "status", "--porcelain", "--untracked-files=all") == "",
            "Дерево Git должно быть чистым; сначала локальный коммит")
    require(run("git", "rev-parse", "s01^{commit}") == BASE, "Неверная локальная ссылка s01; не перемещайте тег")
    run("git", "merge-base", "--is-ancestor", BASE, "HEAD")
    changed = set(run("git", "diff", "--name-only", "--no-renames", BASE, "HEAD").splitlines())
    require(changed <= ALLOWED, f"Изменены файлы вне согласованного комплекта S02: {sorted(changed - ALLOWED)}")
    for name, sha in POLICY_HASHES.items():
        require(digest(ROOT / name) == sha, f"Изменён согласованный файл {name}; не открывайте holdout")
    return run("git", "rev-parse", "HEAD")


def s01_helpers():
    # Переиспользуем проверенные функции S01, но НИКОГДА не вызываем main():
    # он пересоздаёт s01-release и исторические локальные теги образов.
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("verify_s01_helpers", ROOT / "scripts/verify-s01.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def start_container(name, image_id, *, mounted=None):
    import httpx
    args = ["docker", "run", "-d", "--name", name, "--platform", "linux/amd64",
            "--memory", "2g", "--cpus", "2", "-e", f"ML_DEMO_RELEASE_ID={name}",
            "-p", "127.0.0.1::8000"]
    if mounted is not None:
        # Только отдельный кандидат, без записи в штатный артефакт.
        args += ["--mount", f"type=bind,source={mounted.resolve()},target=/app/artifacts,readonly"]
    run(*args, image_id)
    cfg = json.loads(run("docker", "inspect", name))[0]
    require(cfg["Image"] == image_id, "Запущен другой image ID")
    require(cfg["HostConfig"]["Memory"] == 2 * 1024**3 and cfg["HostConfig"]["NanoCpus"] == 2_000_000_000,
            "Не подтверждены лимиты CPU/памяти")
    require(run("docker", "exec", name, "python", "-c", "import os; print(os.getuid())") == "10001",
            "Не подтверждён непривилегированный UID")
    if mounted is not None:
        mounts = [m for m in cfg["Mounts"] if m["Destination"] == "/app/artifacts"]
        require(len(mounts) == 1 and mounts[0]["Type"] == "bind" and mounts[0]["RW"] is False,
                "Не подтверждено монтирование кандидата только для чтения")
    ports = cfg["NetworkSettings"]["Ports"]["8000/tcp"]
    require(len(ports) == 1 and ports[0]["HostIp"] == "127.0.0.1", "HTTP-порт не ограничен loopback")
    url = "http://127.0.0.1:" + ports[0]["HostPort"]
    with httpx.Client(trust_env=False, timeout=1) as client:
        for _ in range(60):
            try:
                res = client.get(url + "/health")
                if res.status_code == 200 and res.json().get("status") == "ok":
                    return url, cfg
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(1)
    raise RuntimeError(f"Контейнер {name} не готов; см. журнал")


def verify_container_artifact(name, directory):
    # Проверяем байты именно внутри запущенного контейнера, а не только метаданные HTTP.
    code = ("import hashlib,json,pathlib; p=pathlib.Path('/app/artifacts'); "
            "print(json.dumps({n:hashlib.sha256((p/n).read_bytes()).hexdigest() "
            "for n in ('model.joblib','build-info.json')}))")
    actual = json.loads(run("docker", "exec", name, "python", "-c", code))
    expected = {n: digest(directory / n) for n in ("model.joblib", "build-info.json")}
    require(actual == expected, f"Контейнер {name} не использует испытанный артефакт")
    return actual


def validate_report(report, candidate, commit, *, mode="holdout", transport="network_http"):
    """Код завершения сам по себе недостаточен: проверяем протокол и смысл результата."""
    expected_code = 0 if candidate == "v1" else 1
    require(report.get("candidate") == candidate and report.get("exit_code") == expected_code
            and report.get("decision") == ("ACCEPTED" if expected_code == 0 else "REJECTED"),
            f"Не подтверждён ожидаемый исход {candidate}")
    require(report.get("mode") == mode and report.get("behavior_transport") == transport,
            "Неверный режим оценивания")
    checks = {c["id"]: c for c in report["checks"]}
    require(len(report["checks"]) == len(CHECK_IDS) and set(checks) == CHECK_IDS,
            "Неполный набор условий или техническая ошибка")
    require(all(c["status"] in {"PASS", "FAIL"} for c in checks.values()), "Есть неподтверждённое условие")
    rows = {r["slice"]: r for r in report["slices"]}
    require(len(report["slices"]) == len(rows) == 39, "Неполный отчёт по срезам")
    n = 7200 if mode == "holdout" else 4800
    require(rows["all"]["candidate"]["n"] == rows["all"]["baseline"]["n"] == n,
            "Неверный размер проверочной выборки")
    for r in rows.values():
        require(r["candidate"]["n"] == r["baseline"]["n"], "Разные знаменатели сравнения")
    require(report["policy_sha256"] == POLICY_HASHES["docs/acceptance.yaml"]
            and report["cases_sha256"] == POLICY_HASHES["docs/acceptance-cases.json"], "Другие условия/примеры")
    if mode == "holdout":
        require(report["git_commit"] == commit and report["holdout_opened"] is True
                and report["evaluation_days"] == [55, 72] and report["fit_days"] == [1,54]
                and report["uv_lock_sha256"] == POLICY_HASHES["uv.lock"], "Не подтверждена идентичность независимого прогона")
    else:
        require(report["holdout_opened"] is False and report["fit_days"] == [1,42]
                and report["evaluation_days"] == [43,54], "Preflight не ограничен train")
    if candidate == "v1":
        require(all(c["status"] == "PASS" for c in checks.values()), "v1 не прошла все восемь условий")
        # Сценарный критерий (НЕ дополнительный порог промышленной приёмки):
        # заранее выбранный срез заметно хуже дополнения, не обязательно худший из шести.
        a, b = rows["all"]["candidate"], rows["south/long"]["candidate"]
        require(0 < b["n"] < a["n"], "Невозможно сравнить срез с дополнением")
        gap = 100 * (Fraction(b["large_errors"], b["n"]) -
                     Fraction(a["large_errors"] - b["large_errors"], a["n"] - b["n"]))
        require(gap >= 20, f"Не подтверждён учебный эффект южного длинного среза: {float(gap):.2f} п.п.")
    else:
        require(all(checks[k]["status"] == "FAIL" for k in ("overall", "baseline_gain", "MFT")),
                "Не подтверждено ухудшение качества и MFT у кандидата без расстояния")
        require(all(checks[k]["status"] == "PASS" for k in ("INV", "DIR"))
                and len(set(checks["DIR"]["predictions_min"])) == 1,
                "Не подтверждён контрпример постоянного прогноза")
    return rows


def verify_comparison(first, bad, repeated):
    for key in ("git_commit", "data_sha256", "baseline_sha256", "uv_lock_sha256",
                "policy_sha256", "cases_sha256", "holdout_freeze", "baseline_means_min"):
        require(first[key] == bad[key] == repeated[key], f"Прогоны не согласованы: {key}")
    require([(r["slice"], r["baseline"]) for r in first["slices"]] ==
            [(r["slice"], r["baseline"]) for r in bad["slices"]], "Baseline или состав срезов изменились")
    require(first["model_info"]["model_artifact_sha256"] != bad["model_info"]["model_artifact_sha256"],
            "Не проверен отдельный кандидат")
    require({k: v for k, v in first.items() if k != "recorded_at_utc"} ==
            {k: v for k, v in repeated.items() if k != "recorded_at_utc"}, "Повтор v1 дал другой результат")


def verify_trace(name, url, expected_artifact, log_path):
    import httpx
    body = b'{"request_id":"trace-001","distance_km":12.4,"hour":9,"pickup_area":"center","aggregator":"B"}'
    with httpx.Client(trust_env=False, timeout=8) as client:
        response = client.post(url + "/predict", content=body, headers={"Content-Type": "application/json"})
        response.raise_for_status()
    # docker logs может писать в оба потока. JSONL приложения находится в stdout.
    logs = run("docker", "logs", name)
    log_path.write_text(logs + "\n", encoding="utf-8")
    records = []
    for line in logs.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("request_id") == "trace-001":
            records.append(row)
    require(len(records) == 1, "Неоднозначная запись trace-001")
    r = records[0]
    require(r["release_id"] == name and r["http_status"] == 200
            and r["request_body_sha256"] == hashlib.sha256(body).hexdigest(), "Неверная связь журнала с запросом")
    require(all(r[k] == response.json()[k] for k in ("eta_min", "model_version", "code_version", "data_version")),
            "Журнал не соответствует HTTP-ответу")
    require(r["model_version"] == expected_artifact["model_version"] and r["data_version"] == expected_artifact["data_version"],
            "Журнал связан с другой моделью или данными")
    return r


def acceptance_run(candidate, mode, evidence, label, commit, url=None):
    source = ART / "acceptance" / f"{mode}-{candidate}.json"
    source.unlink(missing_ok=True)  # Не принимать старый результат за новый.
    args = [sys.executable, "-m", "tests.acceptance", "--candidate", candidate, f"--{mode}"]
    if url is not None:
        args += ["--url", url]
    try:
        run(*args, expected=0 if candidate == "v1" else 1, log=evidence / f"{label}.log")
    finally:
        if source.is_file():
            shutil.copy2(source, evidence / f"{label}.json")
    report = read_json(evidence / f"{label}.json")
    validate_report(report, candidate, commit, mode="holdout" if mode == "holdout" else "internal_validation",
                    transport="network_http" if url else "asgi_testclient")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--holdout", action="store_true", required=True,
                     help="Явно разрешить независимую оценку после всех предварительных проверок")
    cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    # Старые успешные записи остаются в runs/, но корневая запись действительна только для последней попытки.
    (OUT / "release.json").unlink(missing_ok=True)
    evidence = OUT / "runs" / uuid4().hex
    evidence.mkdir(parents=True)
    record = {"status": "IN_PROGRESS", "started_at_utc": now(), "run_dir": str(evidence.relative_to(ROOT)),
              "base_commit": BASE, "stage": "environment"}
    write_json(OUT / "latest-attempt.json", record)
    names = []
    try:
        require(sys.platform == "linux" and platform.machine() == "x86_64" and sys.version_info[:2] == (3,13),
                "Нужны Linux/WSL2 x86_64 и Python 3.13")
        require(Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), "Запустите из проектной .venv через uv run --locked")
        uv = run("uv", "--version")
        require(uv.split()[1] == "0.13.9", "Нужен uv 0.13.9")
        commit = clean_commit()
        record.update(git_commit=commit, python=sys.version.split()[0], uv_version=uv, platform=platform.platform())
        h = s01_helpers()
        # Применим прежний аудит только к тем же файлам, Python и uv. Не обновляем зависимости молча.
        audit = h.verify_audit()
        require(audit["uv"] == uv and audit["python"] == sys.version.split()[0],
                "Аудит зависимостей относится к другой среде; см. README о сохранении доказательств S01")
        run("uv", "sync", "--locked", "--no-build", log=evidence / "uv-sync.log")
        run("uv", "pip", "check", "--python", sys.executable, log=evidence / "uv-pip-check.log")
        run("docker", "version", log=evidence / "docker-version.log")
        record.update(dependency_audit=audit, docker_version=run("docker", "version", "--format", "{{.Server.Version}}"))

        record["stage"] = "preflight"
        # До первого открытия holdout. Временные модели на днях 1–42, оценка 43–54.
        pre_good = acceptance_run("v1", "preflight", evidence, "preflight-v1", commit)
        pre_bad = acceptance_run(BAD, "preflight", evidence, "preflight-no-distance", commit)
        require(pre_good["train_only_rows_sha256"] == pre_bad["train_only_rows_sha256"], "Разные train-only снимки")

        record["stage"] = "training_and_regression"
        for module, name in (("data.generate", "generate"), ("training.train", "train-v1"),
                             ("training.baseline", "train-baseline"), ("training.candidates", "train-no-distance")):
            run(sys.executable, "-m", module, log=evidence / f"{name}.log")
        for path, sha in S01_HASHES.items():
            require(digest(ROOT / path) == sha, f"Не воспроизведены байты проверенного S01: {path}; остановка до holdout")
        manifest = read_json(ROOT / "data/generated/manifest.json")
        good_info = read_json(ART / "build-info.json")
        bad_dir = ART / "candidates" / BAD
        bad_info = read_json(bad_dir / "build-info.json")
        require(good_info["model_version"] == "v1" and bad_info["model_version"] == BAD
                and good_info["data_version"] == bad_info["data_version"] == manifest["dataset_version"],
                "Не согласованы модельные артефакты")
        before = {str(p.relative_to(ROOT)): digest(p) for p in (ART / "model.joblib", ART / "build-info.json",
                  bad_dir / "model.joblib", bad_dir / "build-info.json", ART / "baseline.json")}
        pytest_output = run(sys.executable, "-m", "pytest", "-q", log=evidence / "pytest.log")
        # Проверяем, что обе группы реально обнаружены и запущены. Полный pytest — отдельно от подсчёта.
        for test_path in ("tests/test_s01.py", "tests/test_parity_http.py", "tests/test_acceptance.py", "tests/test_verify_s02.py"):
            run(sys.executable, "-m", "pytest", "--collect-only", "-q", test_path,
                log=evidence / (Path(test_path).stem + "-collect.log"))
        record.update(pytest=pytest_output, artifact_sha256=before, data_manifest=manifest)

        record["stage"] = "containers_and_s01_parity"
        tags = {"good": "ml-prod-demo:s02", "parity_bug": "ml-prod-demo:s02-parity-bug"}
        for key, dockerfile in (("good", "Dockerfile"), ("parity_bug", "experiments/parity-bug/Dockerfile")):
            run("docker", "build", "--platform", "linux/amd64", "-t", tags[key], "-f", dockerfile, ".",
                log=evidence / f"build-{key}.log")
        images = {key: h.inspect_image(tag) for key, tag in tags.items()}
        prefix = f"s02-{commit[:12]}-{evidence.name[:8]}"
        urls, containers = {}, {}
        for key, image_key, directory, mount in (("good", "good", ART, None),
                ("parity_bug", "parity_bug", ART, None), ("no_distance", "good", bad_dir, bad_dir)):
            name = prefix + "-" + key.replace("_", "-")
            names.append(name)
            url, cfg = start_container(name, images[image_key]["image_id"], mounted=mount)
            urls[key] = url
            containers[key] = {"name": name, "image_id": cfg["Image"], "url": url,
                               "artifact_sha256": verify_container_artifact(name, directory),
                               "mount_readonly": mount is not None, "limits": {"cpus": 2, "memory_bytes": 2*1024**3},
                               "uid": 10001}
        parity = [h.check(urls["good"], "good"), h.check(urls["parity_bug"], "broken"), h.check(urls["good"], "good")]
        write_json(evidence / "s01-parity.json", parity)
        traces = {key: verify_trace(containers[key]["name"], urls[key], bad_info if key == "no_distance" else good_info,
                                    evidence / f"trace-{key}.log") for key in containers}
        require(traces["good"]["model_input_sha256"] != traces["parity_bug"]["model_input_sha256"]
                and traces["good"]["eta_min"] != traces["parity_bug"]["eta_min"], "Не воспроизведён дефект S01 в журнале")
        record.update(images=images, containers=containers, parity=parity, trace=traces)
        require(clean_commit() == commit and all(digest(ROOT / p) == s for p,s in before.items()),
                "Исходники или артефакты изменились до независимого прогона")

        record["stage"] = "independent_acceptance"
        # Впервые читаем метки holdout только ЗДЕСЬ. Команда и критерии уже зафиксированы.
        good = acceptance_run("v1", "holdout", evidence, "holdout-v1-first", commit, urls["good"])
        bad = acceptance_run(BAD, "holdout", evidence, "holdout-no-distance", commit, urls["no_distance"])
        again = acceptance_run("v1", "holdout", evidence, "holdout-v1-repeat", commit, urls["good"])
        verify_comparison(good, bad, again)
        for report, key, directory in ((good,"good",ART),(bad,"no_distance",bad_dir),(again,"good",ART)):
            require(report["build_info_sha256"] == containers[key]["artifact_sha256"]["build-info.json"]
                    and report["model_info"]["model_artifact_sha256"] == containers[key]["artifact_sha256"]["model.joblib"],
                    "Отчёт не связан с испытанным контейнером и артефактом")
        record["stage"] = "teaching_example"
        record["teaching_example"] = {
            "v1": teaching_run("v1", urls["good"], evidence),
            "no_distance": teaching_run(BAD, urls["no_distance"], evidence),
        }
        freeze = ART / "acceptance/holdout-freeze.json"
        require(read_json(freeze) == good["holdout_freeze"], "Запись фиксации изменилась")
        run("git", "merge-base", "--is-ancestor", good["holdout_freeze"]["first_git_commit"], commit)
        require(clean_commit() == commit and all(digest(ROOT / p) == s for p,s in before.items()),
                "Исходники или артефакты изменились во время испытаний")
        for key, directory in (("v1", ART), (BAD, bad_dir)):
            target = evidence / key
            target.mkdir()
            for name in ("model.joblib", "build-info.json"):
                shutil.copy2(directory / name, target / name)
        shutil.copy2(ART / "baseline.json", evidence / "baseline.json")
        shutil.copy2(freeze, evidence / "holdout-freeze.json")
        record.update(stage="complete", acceptance={"v1_first":good,"no_distance":bad,"v1_repeat":again},
                      uv_lock_sha256=POLICY_HASHES["uv.lock"], policy_sha256=POLICY_HASHES["docs/acceptance.yaml"],
                      cases_sha256=POLICY_HASHES["docs/acceptance-cases.json"])
    except BaseException as exc:
        record.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        # Сохраняем диагностику и удаляем только свои контейнеры, даже при неудаче.
        cleanup_errors = []
        for name in names:
            try:
                logs = subprocess.run(["docker", "logs", name], cwd=ROOT, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                (evidence / f"{name}.log").write_text(logs.stdout, encoding="utf-8")
                rm = subprocess.run(["docker", "rm", "-f", name], cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
                if rm.returncode:
                    cleanup_errors.append(f"{name}: {rm.stdout.strip()}")
            except OSError as exc:
                cleanup_errors.append(str(exc))
        if cleanup_errors:
            record.update(status="FAIL", cleanup_errors=cleanup_errors)
        if record["status"] == "IN_PROGRESS" and record["stage"] == "complete":
            record["status"] = "PASS"
        record["finished_at_utc"] = now()
        record["evidence_sha256"] = {p.relative_to(evidence).as_posix(): digest(p) for p in sorted(evidence.rglob("*")) if p.is_file()}
        record["note"] = "Локальные ID образов и хеши артефактов; публикация registry и Git-тегов не выполнялась. Ручная репетиция отдельно."
        write_json(evidence / "attempt.json", record)
        write_json(OUT / "latest-attempt.json", record)
        if record["status"] == "PASS":
            write_json(evidence / "release.json", record)
            write_json(OUT / "release.json", record)
        print(f"Статус {record['status']}: {evidence.relative_to(ROOT)}", flush=True)
    require(record["status"] == "PASS", "Комплексная проверка не завершена успешно; см. latest-attempt.json")
    print("Комплексная проверка S02 пройдена. Тег не создан; ручная репетиция впереди.")


if __name__ == "__main__":
    main()
