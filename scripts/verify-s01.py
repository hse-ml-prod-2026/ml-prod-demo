"""Предпубликационная проверка S01 на Linux/WSL2. Не публикует Git-тег."""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import httpx
from tests.parity_http import parity_check, read_jsonl

ARTIFACTS = ROOT / "artifacts"
AUDIT = ARTIFACTS / "dependency-audit"
EVIDENCE = ARTIFACTS / "s01-release"
INPUTS = ROOT / "golden/inputs.jsonl"
EXPECTED = ROOT / "golden/expected.jsonl"
INFO = ARTIFACTS / "build-info.json"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(*args, capture=False):
    proc = subprocess.run(args, cwd=ROOT, check=True, text=True,
                          stdout=subprocess.PIPE if capture else None)
    return proc.stdout.strip() if capture else None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_audit():
    manifest = read_json(AUDIT / "manifest.json")
    required = {"pyproject.toml", "uv.lock", ".python-version",
                "artifacts/dependency-audit/runtime.txt", "artifacts/dependency-audit/dev.txt",
                "artifacts/dependency-audit/audit-runtime.json", "artifacts/dependency-audit/audit-dev.json"}
    require(set(manifest["sha256"]) == required, "Неполная запись аудита зависимостей")
    for path, expected in manifest["sha256"].items():
        require(digest(ROOT / path) == expected, f"После аудита изменён {path}; повторить refresh-dependencies.sh")
    for name in ("audit-runtime.json", "audit-dev.json"):
        data = read_json(AUDIT / name)
        require(data["dependencies"] and not any(dep.get("vulns") or dep.get("skip_reason") for dep in data["dependencies"]),
                f"Не закрыт аудит {name}")
    return manifest


def inspect_image(tag):
    meta = json.loads(run("docker", "image", "inspect", tag, capture=True))[0]
    require(meta["Os"] == "linux" and meta["Architecture"] == "amd64", "Неверная платформа образа")
    require(meta["Config"]["User"] == "10001:10001", "Не закреплён непривилегированный uid")
    return {"tag": tag, "image_id": meta["Id"], "repo_digests": meta.get("RepoDigests") or []}


def start(name, image, release_id):
    run("docker", "run", "-d", "--name", name, "--platform", "linux/amd64",
        "--memory", "2g", "--cpus", "2", "-e", f"ML_DEMO_RELEASE_ID={release_id}",
        "-p", "127.0.0.1::8000", image)
    cfg = json.loads(run("docker", "inspect", name, capture=True))[0]
    require(cfg["HostConfig"]["Memory"] == 2 * 1024**3 and cfg["HostConfig"]["NanoCpus"] == 2_000_000_000,
            "Не подтверждены лимиты CPU/памяти")
    require(run("docker", "exec", name, "python", "-c", "import os; print(os.getuid())", capture=True) == "10001",
            "Контейнер запущен с неправильным UID")
    ports = cfg["NetworkSettings"]["Ports"]["8000/tcp"]
    require(len(ports) == 1 and ports[0]["HostIp"] == "127.0.0.1", "Порт открыт не только на loopback")
    url = "http://127.0.0.1:" + ports[0]["HostPort"]
    with httpx.Client(trust_env=False, timeout=1) as client:
        for _ in range(60):
            try:
                response = client.get(url + "/health")
                if response.status_code == 200 and response.json().get("status") == "ok":
                    return url
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(1)
    raise RuntimeError(f"Контейнер {name} не готов")


def check(url, variant):
    result = parity_check(url, INPUTS, EXPECTED, INFO, variant=variant)
    expected_bad = {row["request_id"] for row in read_jsonl(INPUTS) if row["aggregator"] in {"A", "B"}} if variant == "broken" else set()
    actual_bad = {item["request_id"] for item in result["failures"]}
    require(actual_bad == expected_bad and all(item["kind"] == "prediction" for item in result["failures"]),
            f"Неожиданные расхождения/ошибки {variant}: {result}")
    require(result["passed"] == 20 - len(expected_bad), "Неверное число совпадений")
    print(f"{variant}: {result['passed']}/20", flush=True)
    return result


def main():
    require(sys.version_info[:2] == (3, 13) and sys.platform == "linux" and platform.machine() == "x86_64",
            "Используйте Linux/WSL2 x86_64 и Python 3.13")
    require(Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), "Запустите через uv run --locked python scripts/verify-s01.py")
    require(run("uv", "--version", capture=True).split()[1] == "0.13.9", "Нужен uv 0.13.9")
    # Старый успешный отчёт не должен маскировать неудачную повторную проверку.
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "release.json").unlink(missing_ok=True)
    require(run("git", "status", "--porcelain", "--untracked-files=all", capture=True) == "",
            "Сначала зафиксируйте проверяемый исходный код и lock-файлы в Git")
    commit = run("git", "rev-parse", "HEAD", capture=True)
    require(not any((ROOT / name).exists() for name in ("requirements.in", "requirements-dev.in", "requirements.lock", "requirements-dev.lock")),
            "После успешной миграции удалите четыре старых requirements-файла и зафиксируйте изменения")
    audit = verify_audit()
    run("uv", "sync", "--locked", "--no-build")
    run("uv", "pip", "check", "--python", sys.executable)
    require(audit["uv"] == run("uv", "--version", capture=True), "Версия uv изменилась после аудита")
    require(audit["python"] == sys.version.split()[0], "Версия Python изменилась после аудита")
    run(sys.executable, "-m", "data.generate")
    run(sys.executable, "-m", "training.train")
    pytest_output = run(sys.executable, "-m", "pytest", "-q", capture=True)
    print(pytest_output)
    run("docker", "version")
    run("docker", "build", "--platform", "linux/amd64", "-t", "ml-prod-demo:s01", "-f", "Dockerfile", ".")
    run("docker", "build", "--platform", "linux/amd64", "-t", "ml-prod-demo:s01-broken", "-f", "experiments/parity-bug/Dockerfile", ".")
    good = inspect_image("ml-prod-demo:s01")
    broken = inspect_image("ml-prod-demo:s01-broken")
    prefix = f"s01-{commit[:12]}-{uuid4().hex[:8]}"
    good["release_id"] = prefix + "-good"
    broken["release_id"] = prefix + "-broken"
    names = [good["release_id"], broken["release_id"]]
    try:
        good_url = start(names[0], good["image_id"], good["release_id"])
        broken_url = start(names[1], broken["image_id"], broken["release_id"])
        results = [check(good_url, "good"), check(broken_url, "broken"), check(good_url, "good")]
        body = b'{"request_id":"trace-001","distance_km":12.4,"hour":9,"pickup_area":"center","aggregator":"B"}'
        traces = []
        for url, name, image in zip((good_url, broken_url), names, (good, broken)):
            with httpx.Client(trust_env=False, timeout=8) as client:
                response = client.post(url + "/predict", content=body, headers={"Content-Type": "application/json"})
                response.raise_for_status()
            logs = run("docker", "logs", name, capture=True)
            records = []
            for line in logs.splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("request_id") == "trace-001":
                    records.append(row)
            require(len(records) == 1, "Не найдена однозначная запись trace-001")
            row = records[0]
            require(row["release_id"] == image["release_id"] and row["http_status"] == 200
                    and row["request_body_sha256"] == hashlib.sha256(body).hexdigest(), "Неверная связь запроса с выпуском")
            require(all(row[k] == response.json()[k] for k in ("eta_min", "model_version", "code_version", "data_version")), "Журнал расходится с ответом")
            traces.append(row)
            (EVIDENCE / f"{image['release_id']}.log").write_text(logs + "\n", encoding="utf-8")
        require(traces[0]["model_input_sha256"] != traces[1]["model_input_sha256"] and traces[0]["eta_min"] != traces[1]["eta_min"], "Не подтверждена учебная ошибка в журнале")
        build_info = read_json(INFO)
        require(digest(ARTIFACTS / "model.joblib") == build_info["model_artifact_sha256"], "Модель изменилась")
        require(run("git", "rev-parse", "HEAD", capture=True) == commit and not run("git", "status", "--porcelain", "--untracked-files=all", capture=True), "Исходники изменились во время проверки")
        record = {"verified_at": datetime.now(timezone.utc).isoformat(), "git_commit": commit,
                  "platform": platform.platform(), "python": sys.version.split()[0],
                  "docker_version": run("docker", "version", "--format", "{{.Server.Version}}", capture=True),
                  "dependency_audit": audit, "uv_version": run("uv", "--version", capture=True),
                  "uv_lock_sha256": digest(ROOT / "uv.lock"), "build_info": build_info,
                  "build_info_sha256": digest(INFO), "images": {"good": good, "broken": broken},
                  "pytest": pytest_output, "parity": results, "trace": traces,
                  "note": "image_id и repo_digests — значения Id и RepoDigests из docker image inspect; тип digest зависит от представления образа. Наличие RepoDigests не подтверждает публикацию в registry. Тег Git не создан."}
        # Сохраняем именно испытанные байты для показа после повторного обучения.
        shutil.copy2(ARTIFACTS / "model.joblib", EVIDENCE / "model.joblib")
        shutil.copy2(INFO, EVIDENCE / "build-info.json")
        (EVIDENCE / "release.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Проверка завершена: artifacts/s01-release/release.json. Git-тег не создан.")
    finally:
        for name in names:
            subprocess.run(["docker", "rm", "-f", name], cwd=ROOT, capture_output=True)


if __name__ == "__main__":
    main()
