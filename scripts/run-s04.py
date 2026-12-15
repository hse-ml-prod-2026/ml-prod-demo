"""Подготовительная серия S04: одинаковый образ, разное число workers, сырые доказательства."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import time
from uuid import uuid4
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import httpx
from experiments.load import BUDGET_MS, TIMEOUT_S, percentile, utc_now


def command(*args: str) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()


def capture(path: Path, args: list[str], env=None) -> int:
    with path.open("w", encoding="utf-8") as fp:
        return subprocess.run(args, cwd=ROOT, stdout=fp, stderr=subprocess.STDOUT, env=env).returncode


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def wait_health(url: str, expected: str) -> None:
    with httpx.Client(timeout=1, trust_env=False) as client:
        for _ in range(90):
            try:
                r = client.get(url + "/health")
                if r.status_code == 200 and r.json() == {"status": "ok", "model_version": expected}:
                    return
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(.5)
    raise RuntimeError("Контейнер не прошёл /health")


# Docker CLI может оборачивать JSON в управляющие последовательности CSI
# даже при stdout, направленном в pipe (наблюдается в WSL2).
ANSI_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def decode_stats_line(raw: str) -> dict | None:
    clean = ANSI_CSI.sub("", raw).strip()
    if not clean:  # Строка очистки экрана, а не наблюдение ресурсов.
        return None
    try:
        value = json.loads(clean)
    except ValueError:
        return {"unparsed": raw.strip()}
    return value if isinstance(value, dict) else {"unparsed": raw.strip()}


def sample_stats(proc: subprocess.Popen, path: Path) -> None:
    with path.open("w", encoding="utf-8") as fp:
        for line in proc.stdout:
            value = decode_stats_line(line)
            if value is None:
                continue
            fp.write(json.dumps({"utc": utc_now(), "stats": value}, ensure_ascii=False) + "\n")
            fp.flush()

def mib(s: str) -> float:
    match = re.fullmatch(r"\s*([0-9.]+)\s*(B|KiB|MiB|GiB|TiB|kB|MB|GB|TB)\s*", s)
    if not match:
        raise ValueError(f"Неизвестный формат памяти: {s}")
    n, unit = match.groups()
    factors = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "TiB": 1024**4,
               "kB": 1000, "MB": 1000**2, "GB": 1000**3, "TB": 1000**4}
    return float(n) * factors[unit] / 1024**2


def resources(path: Path, measurement: dict) -> dict:
    start = datetime.fromisoformat(measurement["started_at_utc"])
    end = start + timedelta(seconds=measurement["window_s"])
    cpu, memory = [], []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if not start <= datetime.fromisoformat(r["utc"]) < end:
                    continue
                s = r["stats"]
                # Совместимость с raw-архивами первого прогона S04: данные
                # сохранились в unparsed, хотя исходная сводка их не распознала.
                if "unparsed" in s:
                    s = decode_stats_line(s["unparsed"])
                    if s is None:
                        continue
                c, m = float(s["CPUPerc"].removesuffix("%")), mib(s["MemUsage"].split("/")[0])
                cpu.append(c)
                memory.append(m)
            except (ValueError, KeyError, TypeError):
                continue
    return {"stats_samples": len(cpu), "cpu_mean_pct": round(sum(cpu)/len(cpu), 2) if cpu else None,
            "cpu_max_pct": max(cpu) if cpu else None,
            "memory_max_sampled_mib": round(max(memory), 2) if memory else None}


def server_diagnostics(log: Path, measure: dict, versions: dict) -> dict:
    success = {r["request_id"]: r for r in measure["requests"] if r["outcome"] == "ok"}
    by_id = {}
    duplicates = set()
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not isinstance(r, dict) or r.get("request_id") not in success:
            continue
        key = r["request_id"]
        if key in by_id:
            duplicates.add(key)
        by_id[key] = r
    latency, inference = [], []
    matched = 0
    for key, req in success.items():
        r = by_id.get(key)
        if (key in duplicates or not r or r.get("http_status") != 200
                or any(r.get(k) != v for k, v in versions.items())
                or r.get("fallback_used") is not req["expected_fallback"]):
            continue
        matched += 1
        if type(r.get("latency_ms")) in (int, float):
            latency.append(r["latency_ms"])
        if not req["expected_fallback"] and type(r.get("inference_ms")) in (int, float):
            inference.append(r["inference_ms"])
    return {"successful_log_matches": matched, "successful_log_missing_or_inconsistent": len(success)-matched,
            "server_latency_samples": len(latency), "server_latency_p95_ms": percentile(latency, .95),
            "server_inference_samples": len(inference), "server_inference_p95_ms": percentile(inference, .95)}


def check_container(name: str, image: str, workers: int, cpus: float, port: int) -> dict:
    c = json.loads(command("docker", "inspect", name))[0]
    h, config = c["HostConfig"], c["Config"]
    actual = {"image_id": c["Image"], "nano_cpus": h["NanoCpus"], "memory_bytes": h["Memory"],
              "user": config["User"], "cmd": config["Cmd"], "port_bindings": h["PortBindings"],
              "thread_env": {k: v for k, v in (pair.split("=", 1) for pair in config["Env"])
                             if k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
    expected_cmd = ["/app/.venv/bin/uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000",
                    "--workers", str(workers), "--no-access-log"]
    if (actual["image_id"] != image or actual["nano_cpus"] != int(cpus * 1e9)
            or actual["memory_bytes"] != 2 * 1024**3 or actual["user"] != "10001:10001"
            or actual["thread_env"] != {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
            or actual["cmd"] != expected_cmd
            or actual["port_bindings"] != {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(port)}]}):
        raise RuntimeError(f"Docker-конфигурация отличается от заданной: {actual}")
    # Подтверждаем не только версии API, но и байты артефактов именно этого образа.
    names = ("model.joblib", "baseline.json", "build-info.json")
    hashes = json.loads(command("docker", "exec", name, "/app/.venv/bin/python", "-c",
                                "import hashlib,json,pathlib; "
                                "p=pathlib.Path('/app/artifacts'); "
                                "print(json.dumps({n:hashlib.sha256((p/n).read_bytes()).hexdigest() "
                                "for n in ('model.joblib','baseline.json','build-info.json')}))"))
    expected_hashes = {n: hashlib.sha256((ROOT / "artifacts" / n).read_bytes()).hexdigest() for n in names}
    if hashes != expected_hashes:
        raise RuntimeError("Артефакты образа отличаются от локальных: требуется пересобрать тот же комплект")
    actual["artifact_sha256"] = hashes
    return actual


def trial(out: Path, image: str, workers: int, rate: int, repeat: int, args, versions: dict) -> dict:
    folder = out / f"w{workers}-r{rate}-n{repeat}"
    folder.mkdir()
    name = "ml-s04-" + uuid4().hex[:12]
    url = f"http://127.0.0.1:{args.port}"
    cmd = ["docker", "run", "-d", "--name", name, "--memory", "2g", "--cpus", str(args.cpus),
           "-p", f"127.0.0.1:{args.port}:8000", "-e", f"ML_DEMO_RELEASE_ID={name}", image,
           "/app/.venv/bin/uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000",
           "--workers", str(workers), "--no-access-log"]
    save_json(folder / "command.json", cmd)
    stats = None
    reader = None
    created = False
    try:
        # Только собственное уникальное имя; не останавливаем чужой контейнер или порт.
        try:
            command(*cmd)
            created = True
        except subprocess.CalledProcessError as exc:
            (folder / "start-error.txt").write_text(exc.output or "", encoding="utf-8")
            # Docker может создать контейнер при неудачном назначении порта.
            created = subprocess.run(["docker", "inspect", name], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL).returncode == 0
            raise
        save_json(folder / "container.json", check_container(name, image, workers, args.cpus, args.port))
        wait_health(url, versions["model_version"])
        # Непрерывная выборка Docker stats. Храним исходные строки с UTC клиента.
        with (folder / "stats-stderr.txt").open("w", encoding="utf-8") as err:
            stats = subprocess.Popen(["docker", "stats", "--format", "{{json .}}", name],
                                     stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
            reader = threading.Thread(target=sample_stats, args=(stats, folder / "stats.jsonl"), daemon=True)
            reader.start()
            rc = capture(folder / "client.txt", [sys.executable, "-m", "experiments.load", "--url", url,
                         "--rate", str(rate), "--warmup", str(args.warmup), "--seconds", str(args.seconds),
                         "--output", str(folder / "load.json")])
            if rc:
                raise RuntimeError(f"Нагрузочный клиент завершился кодом {rc}; см. {folder}/client.txt")
            stats.terminate()
            try:
                stats.wait(timeout=5)
            except subprocess.TimeoutExpired:
                stats.kill()
                stats.wait()
            reader.join(timeout=5)
            stats = None
        result = json.loads((folder / "load.json").read_text(encoding="utf-8"))
        measurement = result["measurement"]
        parity_rc = capture(folder / "parity.txt", [sys.executable, "-m", "tests.parity_http", "--url", url])
        input_rc = capture(folder / "input-tests.txt", [sys.executable, "-m", "pytest", "-q",
                           "examples/s03/test_input_validation.py"], env={**os.environ, "S03_URL": url})
    finally:
        if stats is not None:
            stats.kill()
            stats.wait()
        if reader is not None:
            reader.join(timeout=5)
        if created:
            capture(folder / "server.log", ["docker", "logs", name])
            cleanup_rc = capture(folder / "cleanup.txt", ["docker", "rm", "-f", name])
            if cleanup_rc:
                raise RuntimeError(f"Не удалось удалить собственный контейнер {name}; см. cleanup.txt")
    m = measurement["summary"]
    row = {"trial": folder.name, "workers": workers, "cpus": args.cpus, "memory_limit_mib": 2048,
           "repeat": repeat, "target_rps": rate, "warmup_seconds": args.warmup, "measure_seconds": args.seconds,
           "warmup_scheduled": result["warmup"]["summary"]["scheduled"],
           "warmup_errors": result["warmup"]["summary"]["errors"],
           "warmup_unsent": result["warmup"]["summary"]["unsent"],
           "warmup_generator_valid": result["warmup"]["summary"]["generator_valid"],
           **{k: v for k, v in m.items() if k != "outcomes"},
           **{f"outcome_{k}": v for k, v in m["outcomes"].items()},
           **resources(folder / "stats.jsonl", measurement),
           **server_diagnostics(folder / "server.log", measurement, result["versions"]),
           "parity_exit_code": parity_rc, "s03_tests_exit_code": input_rc,
           "image_id": image, "profile_sha256": result["profile_sha256"],
           "measurement_profile_sha256": measurement["profile_sha256"],
           "history_sha256": result["history_sha256"], "build_info_sha256": result["build_info_sha256"]}
    save_json(folder / "summary.json", row)
    return row


def write_summary(out: Path, rows: list[dict]) -> None:
    if rows:
        with (out / "summary.csv").open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)



def write_readable_report(out: Path, rows: list[dict], state: dict, args) -> None:
    """Короткое представление тех же измерений; исходные JSON и CSV неизменны."""
    def number(value) -> str:
        return "—" if value is None else f"{value:.2f}"

    lines = [
        "# S04. Результаты нагрузочного прогона", "",
        f"**Серия:** {state['status']}; выполнено {state['completed_trials']} из {state['expected_trials']} опытов.",
        "",
        f"**Условия:** {args.cpus:g} CPU, 2 ГиБ, workers: {', '.join(map(str, args.workers))}; "
        f"прогрев {args.warmup} с, измерение {args.seconds} с, дедлайн {TIMEOUT_S:g} с.",
        f"**Бюджет:** p95 ≤ {BUDGET_MS} мс и 0 ошибок при валидном генераторе.",
        "", "## Измерения", "",
        "| Опыт | RPS цель / старт | Начато / план | p50, мс | p95, мс | Ошибки / начато (%) | Пропуски | Успехи в окне / всего | Статус |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        error_pct = number(r['error_pct_started'])
        error_label = f"{r['errors']}/{r['started']} ({error_pct}%)" if r['started'] else "— (0 начато)"
        lines.append(
            f"| {r['trial']} | {r['target_rps']} / {number(r['actual_start_rps'])} | "
            f"{r['started']}/{r['scheduled']} | {number(r['p50_ms'])} | {number(r['p95_ms'])} | "
            f"{error_label} | {r['unsent']} | {r['success_in_window']}/{r['ok']} | {r['verdict']} |"
        )
    if not rows:
        lines += ["", "Нет завершённых опытов; вывод о бюджете сделать нельзя."]
    lines += [
        "", "`PASS` — выполнен бюджет в данном измерении. `FAIL` — бюджет нарушен. "
        "`INVALID_GENERATOR` — заданная нагрузка не подтверждена. `—` — значение отсутствует.",
        "p50/p95 рассчитаны только по корректным ответам; все ошибки учитываются отдельно. "
        "`COMPLETE` означает завершение серии, не успех каждого опыта.",
        "", "## Сопутствующие проверки", "",
        "Учебный вывод о нагрузке и регрессионные проверки — отдельные результаты.",
        "", "| Опыт | Прогрев: ошибки / пропуски | Генератор прогрева | Golden (код) | S03 (код) |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for r in rows:
        lines.append(f"| {r['trial']} | {r['warmup_errors']} / {r['warmup_unsent']} | "
                     f"{'валиден' if r['warmup_generator_valid'] else 'невалиден'} | "
                     f"{r['parity_exit_code']} | {r['s03_tests_exit_code']} |")
    lines += ["", "Код 0 — проверка прошла; ненулевой код требует анализа соответствующего журнала.",
              "", "## Сохранённые доказательства", ""]
    for name, description in (("summary.csv", "полная машинная сводка завершённых опытов"),
                              ("environment.json", "условия, версии и хеши"),
                              ("series-status.json", "статус всей серии")):
        if (out / name).is_file():
            lines.append(f"- [{name}]({name}) — {description}.")
    if rows:
        lines.append("- Первичные данные: " + ", ".join(
            f"[{r['trial']}/load.json]({r['trial']}/load.json)" for r in rows) + ".")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="ml-prod-demo:s04-local")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2], choices=[1, 2])
    parser.add_argument("--rates", nargs="+", type=int, default=[10, 30, 60])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--cpus", type=float, default=2.0, choices=[2.0, .5, .1])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, required=True, help="Новый каталог; ZIP рядом с ним")
    args = parser.parse_args()
    if (args.repeats < 1 or min(args.warmup, args.seconds) < 1
            or len(set(args.workers)) != len(args.workers) or len(set(args.rates)) != len(args.rates)
            or any(not 1 <= r <= 120 or r * (args.warmup + args.seconds) > 7200 for r in args.rates)
            or not 1 <= args.port <= 65535):
        parser.error("Некорректные параметры серии")
    out = args.output.resolve()
    archive_path = out.with_name(out.name + ".zip")
    if out.exists() or archive_path.exists():
        parser.error("Каталог или ZIP уже существует: укажите новый путь")
    out.mkdir(parents=True)
    rows = []
    state = {"status": "INCOMPLETE", "started_at_utc": utc_now()}
    try:
        info = json.loads((ROOT / "artifacts/build-info.json").read_text(encoding="utf-8"))
        image = command("docker", "image", "inspect", args.image, "--format", "{{.Id}}")
        meta = {"args": {**vars(args), "output": str(out)}, "image_id": image,
                "platform": platform.platform(), "python": sys.version, "host_cpu_count": os.cpu_count(),
                "docker_version": command("docker", "version", "--format", "{{.Server.Version}}"),
                "git_head": command("git", "rev-parse", "HEAD"),
                "git_status": command("git", "status", "--porcelain"),
                "versions": {k: info[k] for k in ("model_version", "code_version", "data_version")},
                "sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                           ("experiments/load.py", "scripts/run-s04.py", "tests/test_load.py", "tests/test_s04_runner.py", "uv.lock",
                            "Dockerfile", "artifacts/build-info.json", "artifacts/model.joblib", "artifacts/baseline.json")}}
        save_json(out / "environment.json", meta)
        # Чередование A/B внутри каждого (повтор, уровень), чтобы снизить влияние порядка.
        for repeat in range(1, args.repeats + 1):
            for rate in args.rates:
                order = args.workers if repeat % 2 else list(reversed(args.workers))
                for workers in order:
                    print(f"[{len(rows)+1}/{args.repeats*len(args.rates)*len(args.workers)}] workers={workers}, RPS={rate}, repeat={repeat}", flush=True)
                    row = trial(out, image, workers, rate, repeat, args, meta["versions"])
                    rows.append(row)
                    write_summary(out, rows)
                    print(f"  {row['verdict']}: p95={row['p95_ms']}, errors={row['errors']}, unsent={row['unsent']}", flush=True)
        state["status"] = "COMPLETE"
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError, KeyboardInterrupt) as exc:
        state["error"] = str(exc) or type(exc).__name__
        print(f"Серия не завершена: {state['error']}", file=sys.stderr)
    finally:
        state.update({"finished_at_utc": utc_now(), "completed_trials": len(rows),
                      "expected_trials": args.repeats * len(args.rates) * len(args.workers)})
        save_json(out / "series-status.json", state)
        write_readable_report(out, rows, state, args)
        # Даже неполная серия сохраняется для диагностики, но не считается успешной.
        with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(out.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(out))
        print(f"Отчёт: {archive_path}", flush=True)
    return 0 if state["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
