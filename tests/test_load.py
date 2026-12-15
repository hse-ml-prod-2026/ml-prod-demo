"""Проверки S04 без Docker; сетевой прогон остаётся отдельным испытанием."""
from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
import tempfile
import unittest

import httpx

from experiments.load import (check_response, check_source, digest, load_profile, local_url,
                              percentile, run_phase, send_one, sha256, summarize)

VERSIONS = {"model_version": "v1", "code_version": "s03+test", "data_version": "test"}
FEATURES = {"distance_km": 12.4, "hour": 9, "pickup_area": "center", "aggregator": "B"}


def response(payload, **changes):
    return {**VERSIONS, "request_id": payload["request_id"], "eta_min": 31.0,
            "fallback_used": payload["distance_km"] is None, **changes}


class LoadTests(unittest.TestCase):
    def test_percentiles_nearest_rank(self):
        self.assertIsNone(percentile([], .95))
        self.assertEqual(percentile([3], .99), 3)
        self.assertEqual(percentile(list(reversed(range(1, 21))), .95), 19)
        self.assertEqual(percentile([2, 4], .50), 2)

    def test_local_url(self):
        self.assertEqual(local_url("http://localhost:8000/"), "http://localhost:8000")
        for invalid in ("http://example.org:8000", "http://127.0.0.1", "https://localhost:8000",
                        "http://a@localhost:8000", "http://localhost:8000/api"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                local_url(invalid)

    def test_profile_only_holdout_and_deterministic(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "history.csv"
            columns = ["dataset_split", "day_index", *FEATURES, "actual_duration_min"]
            with path.open("w", encoding="utf-8", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=columns)
                writer.writeheader()
                # Намеренно недопустимые значения вне holdout и в целевой колонке.
                writer.writerow({"dataset_split": "train", "distance_km": "not-read"})
                writer.writerow({"dataset_split": "reserve", "distance_km": "not-read"})
                for i in range(7200):
                    writer.writerow({**FEATURES, "distance_km": i % 200,
                                     "dataset_split": "holdout", "day_index": 55 + i // 400,
                                     "actual_duration_min": "not-read"})
            profile = load_profile(path)
            self.assertEqual(len(profile), 7200)
            self.assertEqual(sum(r["distance_km"] is None for r in profile), 360)
            self.assertGreater(sum(r["distance_km"] == 0 for r in profile), 0)
            self.assertTrue(all(set(r) == set(FEATURES) for r in profile))
            self.assertEqual(digest(profile), digest(load_profile(path)))
            self.assertEqual(sum(r["distance_km"] is None for r in profile[:1800]), 90)

    def test_source_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            csv_path, manifest, info = (root / name for name in ("data.csv", "manifest.json", "info.json"))
            csv_path.write_text("original", encoding="utf-8")
            manifest.write_text(json.dumps({"data_file_sha256": sha256(csv_path), "dataset_version": "test"}))
            info.write_text(json.dumps({**VERSIONS, "training_data_sha256": sha256(csv_path)}))
            self.assertEqual(check_source(csv_path, manifest, info)[0], VERSIONS)
            csv_path.write_text("tampered", encoding="utf-8")
            with self.assertRaises(ValueError):
                check_source(csv_path, manifest, info)

    def test_response_contract(self):
        p = {**FEATURES, "request_id": "test"}
        self.assertEqual(check_response(httpx.Response(200, json=response(p)), p, VERSIONS), "ok")
        for changes in ({"request_id": "other"}, {"eta_min": True}, {"eta_min": "31.0"},
                        {"model_version": "v2"}, {"fallback_used": True}, {"extra": 1}):
            with self.subTest(changes=changes):
                self.assertEqual(check_response(httpx.Response(200, json=response(p, **changes)), p, VERSIONS), "invalid_response")
        self.assertEqual(check_response(httpx.Response(200, content=b"{invalid"), p, VERSIONS), "invalid_response")
        self.assertEqual(check_response(httpx.Response(500), p, VERSIONS), "http_error")
        p["distance_km"] = None
        self.assertEqual(check_response(httpx.Response(200, json=response(p)), p, VERSIONS), "ok")

    def test_summary_drain_errors_and_unsent(self):
        base = {"start_s": 0.1, "end_s": .2, "lag_ms": 1, "latency_ms": 100, "expected_fallback": False}
        rows = [{**base, "outcome": "ok"}, {**base, "outcome": "ok", "end_s": 1.2, "latency_ms": 500},
                {**base, "outcome": "timeout", "end_s": 2.1, "latency_ms": 2000},
                {**base, "outcome": "skipped", "start_s": None, "end_s": None, "latency_ms": None}]
        result = summarize(rows, 1, 4)
        self.assertEqual(result["scheduled"], 4)
        self.assertEqual(result["started"], 3)
        self.assertEqual(result["ok"], 2)
        self.assertEqual(result["errors"], 1)
        self.assertAlmostEqual(result["error_pct_started"], 100/3)
        self.assertEqual(result["unsent"], 1)
        self.assertEqual(result["pending_at_window_end"], 2)
        self.assertEqual(result["success_rps_in_window"], 1)
        self.assertEqual(result["p95_ms"], 500)
        self.assertEqual(result["verdict"], "INVALID_GENERATOR")

    def test_summary_pass_fail_and_empty_success(self):
        base = {"start_s": 0.0, "end_s": .1, "lag_ms": 1, "latency_ms": 100,
                "expected_fallback": False, "outcome": "ok"}
        self.assertEqual(summarize([base], 1, 1)["verdict"], "PASS")
        self.assertEqual(summarize([{**base, "latency_ms": 301}], 1, 1)["verdict"], "FAIL")
        self.assertEqual(summarize([{**base, "outcome": "http_error"}], 1, 1)["verdict"], "FAIL")
        self.assertIsNone(summarize([{**base, "outcome": "timeout"}], 1, 1)["p95_ms"])
        self.assertEqual(summarize([{**base, "lag_ms": 11}], 1, 1)["verdict"], "INVALID_GENERATOR")
        self.assertEqual(summarize([{**base, "outcome": "pool_timeout"}], 1, 1)["verdict"], "INVALID_GENERATOR")


class AsyncLoadTests(unittest.IsolatedAsyncioTestCase):
    async def test_open_loop_does_not_wait_for_responses(self):
        active = peak = 0
        async def handler(request):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(.31)
            active -= 1
            return httpx.Response(200, json=response(json.loads(request.content)))
        async with httpx.AsyncClient(base_url="http://localhost:8000", transport=httpx.MockTransport(handler)) as client:
            result = await run_phase(client, [FEATURES] * 5, VERSIONS, 5, 1, "test")
        self.assertGreaterEqual(peak, 2)
        self.assertEqual(result["summary"]["started"], 5)
        self.assertEqual(result["summary"]["ok"], 5)
        self.assertGreaterEqual(result["summary"]["pending_at_window_end"], 1)
        self.assertEqual(result["summary"]["scheduled"], 5)

    async def test_errors_and_skip(self):
        async def handler(request):
            mode = json.loads(request.content)["request_id"]
            if mode == "network":
                raise httpx.ConnectError("test")
            if mode == "timeout":
                raise httpx.ReadTimeout("test")
            if mode == "pool":
                raise httpx.PoolTimeout("test")
            raise AssertionError("Unexpected send")
        async with httpx.AsyncClient(base_url="http://localhost:8000", transport=httpx.MockTransport(handler)) as client:
            loop = asyncio.get_running_loop()
            for id_, expected in (("network", "network_error"), ("timeout", "timeout"), ("pool", "pool_timeout")):
                r = await send_one(client, {**FEATURES, "request_id": id_}, VERSIONS, loop.time(), 0, 1, .1)
                self.assertEqual(r["outcome"], expected)
            r = await send_one(client, {**FEATURES, "request_id": "skip"}, VERSIONS, loop.time()-1, 0, 2, .1)
            self.assertEqual(r["outcome"], "skipped")
            self.assertIsNone(r["start_s"])

    async def test_total_deadline(self):
        async def slow(request):
            await asyncio.sleep(10)
            return httpx.Response(200, json=response(json.loads(request.content)))
        async with httpx.AsyncClient(base_url="http://localhost:8000", transport=httpx.MockTransport(slow)) as client:
            loop = asyncio.get_running_loop()
            row = await send_one(client, {**FEATURES, "request_id": "slow"}, VERSIONS, loop.time(), 0, 1, .1)
        self.assertEqual(row["outcome"], "timeout")
        self.assertGreaterEqual(row["latency_ms"], 1900)
        self.assertLess(row["latency_ms"], 5000)


if __name__ == "__main__":
    unittest.main()
