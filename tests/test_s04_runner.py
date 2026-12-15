"""Детерминированные проверки обработки результатов и инспекции Docker S04."""
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.load import sha256

SPEC = importlib.util.spec_from_file_location("s04_runner", Path(__file__).resolve().parents[1] / "scripts/run-s04.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def test_stats_window_and_units(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stats.jsonl"
            rows = [{"utc": (start + timedelta(seconds=t)).isoformat(),
                     "stats": {"CPUPerc": f"{cpu}%", "MemUsage": mem + " / 2GiB"}}
                    for t, cpu, mem in [(-1, 900, "5GiB"), (0, 100, "128MiB"),
                                        (1, 50, "0.25GiB"), (2, 900, "6GiB")]]
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\ninvalid\n", encoding="utf-8")
            result = runner.resources(path, {"started_at_utc": start.isoformat(), "window_s": 2})
            self.assertEqual(result, {"stats_samples": 2, "cpu_mean_pct": 75.0,
                                      "cpu_max_pct": 100.0, "memory_max_sampled_mib": 256.0})
            self.assertEqual(runner.resources(path, {"started_at_utc": start.isoformat(), "window_s": 0})["stats_samples"], 0)

    def test_stats_ansi_and_old_unparsed_archive(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        stats = {"CPUPerc": "21.85%", "MemUsage": "274.5MiB / 2GiB"}
        raw = "\x1b[J\x1b[H" + json.dumps(stats) + "\x1b[K"
        self.assertEqual(runner.decode_stats_line(raw), stats)
        self.assertIsNone(runner.decode_stats_line("\x1b[K\n"))
        self.assertEqual(runner.decode_stats_line("invalid"), {"unparsed": "invalid"})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stats.jsonl"
            entries = [{"utc": start.isoformat(), "stats": {"unparsed": x}} for x in
                       (raw, "\x1b[K", "not-json")]
            path.write_text("\n".join(json.dumps(x) for x in entries), encoding="utf-8")
            result = runner.resources(path, {"started_at_utc": start.isoformat(), "window_s": 1})
            self.assertEqual(result, {"stats_samples": 1, "cpu_mean_pct": 21.85,
                                      "cpu_max_pct": 21.85, "memory_max_sampled_mib": 274.5})

    def test_correlate_logs_without_inference_for_fallback(self):
        versions = {"model_version": "v1", "code_version": "s03+test", "data_version": "test"}
        requests = [{"request_id": key, "outcome": outcome, "expected_fallback": fb}
                    for key, outcome, fb in [("a", "ok", False), ("b", "ok", True), ("c", "ok", False),
                                             ("d", "timeout", False), ("e", "ok", False)]]
        log = [{**versions, "request_id": key, "http_status": 200, "fallback_used": fb,
                "latency_ms": latency, "inference_ms": inference}
               for key, fb, latency, inference in [("a", False, 8, 7), ("b", True, 2, None),
                                                   ("c", False, 3, 2), ("c", False, 3, 2), ("d", False, 9, 8)]]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "server.log"
            path.write_text("INFO: startup\n" + "\n".join(json.dumps(r) for r in log), encoding="utf-8")
            result = runner.server_diagnostics(path, {"requests": requests}, versions)
        self.assertEqual(result["successful_log_matches"], 2)
        self.assertEqual(result["successful_log_missing_or_inconsistent"], 2)
        self.assertEqual(result["server_latency_p95_ms"], 8)
        self.assertEqual(result["server_inference_samples"], 1)
        self.assertEqual(result["server_inference_p95_ms"], 7)

    def test_readable_report_preserves_failures_and_incomplete_series(self):
        args = SimpleNamespace(cpus=2.0, workers=[1], warmup=15, seconds=60)
        base = dict(trial="w1-r10-n1", target_rps=10, actual_start_rps=10.0,
                    started=600, scheduled=600, p50_ms=11.2, p95_ms=14.5,
                    errors=0, error_pct_started=0.0, unsent=0, success_in_window=600,
                    ok=600, verdict="PASS", warmup_errors=0, warmup_unsent=0,
                    warmup_generator_valid=True, parity_exit_code=0, s03_tests_exit_code=0)
        stalled = {**base, "trial": "w1-r60-n1", "target_rps": 60,
                   "actual_start_rps": 60.0, "started": 3600, "scheduled": 3600,
                   "p50_ms": None, "p95_ms": None, "ok": 0, "success_in_window": 0,
                   "errors": 3600, "error_pct_started": 100.0, "verdict": "FAIL",
                   "parity_exit_code": 2, "s03_tests_exit_code": 1}
        skipped = {**base, "trial": "w1-r30-n1", "target_rps": 30,
                   "actual_start_rps": 0.0, "started": 0, "scheduled": 1800,
                   "p50_ms": None, "p95_ms": None, "ok": 0, "success_in_window": 0,
                   "errors": 0, "error_pct_started": None, "unsent": 1800,
                   "verdict": "INVALID_GENERATOR"}
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            runner.write_readable_report(out, [base, stalled, skipped],
                {"status": "COMPLETE", "completed_trials": 3, "expected_trials": 3}, args)
            text = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("| w1-r10-n1 | 10 / 10.00 | 600/600 | 11.20 | 14.50 | 0/600 (0.00%) | 0 | 600/600 | PASS |", text)
            self.assertIn("| w1-r60-n1 | 60 / 60.00 | 3600/3600 | — | — | 3600/3600 (100.00%) | 0 | 0/0 | FAIL |", text)
            self.assertIn("| w1-r60-n1 | 0 / 0 | валиден | 2 | 1 |", text)
            self.assertIn("| w1-r30-n1 | 30 / 0.00 | 0/1800 | — | — | — (0 начато) | 1800 | 0/0 | INVALID_GENERATOR |", text)
            runner.write_readable_report(out, [],
                {"status": "INCOMPLETE", "completed_trials": 0, "expected_trials": 3}, args)
            text = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("INCOMPLETE", text)
            self.assertIn("Нет завершённых опытов", text)
            self.assertNotIn("w1-r10-n1", text)


    def test_inspect_validates_resources_and_artifacts(self):
        image = "sha256:test"
        inspect = {"Image": image, "HostConfig": {"NanoCpus": 2000000000, "Memory": 2*1024**3,
                   "PortBindings": {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8000"}]}},
                   "Config": {"User": "10001:10001", "Env": ["OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1"],
                              "Cmd": ["/app/.venv/bin/uvicorn", "service.app:app", "--host", "0.0.0.0",
                                      "--port", "8000", "--workers", "2", "--no-access-log"]}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "artifacts").mkdir()
            hashes = {}
            for name in ("model.joblib", "baseline.json", "build-info.json"):
                path = root / "artifacts" / name
                path.write_text(name)
                hashes[name] = sha256(path)
            with patch.object(runner, "ROOT", root), patch.object(runner, "command", side_effect=[json.dumps([inspect]), json.dumps(hashes)]):
                actual = runner.check_container("container", image, 2, 2.0, 8000)
                self.assertEqual(actual["artifact_sha256"], hashes)
            with patch.object(runner, "ROOT", root), patch.object(runner, "command", side_effect=[json.dumps([inspect]), "{}"]):
                with self.assertRaises(RuntimeError):
                    runner.check_container("container", image, 2, 2.0, 8000)
            with patch.object(runner, "command", return_value=json.dumps([inspect])):
                with self.assertRaises(RuntimeError):
                    runner.check_container("container", image, 2, .5, 8000)


if __name__ == "__main__":
    unittest.main()
