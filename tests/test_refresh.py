import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import requests

from floodrisk.acquire import lga_rainfall

from floodrisk.refresh.state import atomic_json, freshness, publish


class RefreshStateTests(unittest.TestCase):
    def test_failed_or_old_snapshot_cannot_replace_latest(self):
        now = datetime(2026, 11, 24, 12, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "forecast/first"
            atomic_json(
                first / "summary.json",
                {
                    "issue_utc": now.isoformat(),
                    "window_end_utc": (now + timedelta(hours=72)).isoformat(),
                },
            )
            entry = publish(root, "forecast", first, now)
            old = root / "forecast/old"
            atomic_json(
                old / "summary.json",
                {"issue_utc": (now - timedelta(hours=1)).isoformat()},
            )
            with self.assertRaises(ValueError):
                publish(root, "forecast", old, now)
            self.assertEqual(
                json.loads((root / "forecast/latest.json").read_text()), entry
            )
            self.assertEqual(freshness(root, "forecast", now)["status"], "fresh")
            # One missed 6-hourly run plus GitHub schedule delay stays fresh.
            self.assertEqual(
                freshness(root, "forecast", now + timedelta(hours=14))["status"],
                "fresh",
            )
            self.assertEqual(
                freshness(root, "forecast", now + timedelta(hours=16))["status"],
                "stale",
            )

    def test_expired_window_and_future_timestamp_are_stale(self):
        now = datetime(2026, 11, 24, 12, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(freshness(root, "forecast", now)["status"], "missing")
            atomic_json(
                root / "forecast/latest.json",
                {"issue_utc": now.isoformat(), "window_end_utc": now.isoformat()},
            )
            self.assertEqual(freshness(root, "forecast", now)["status"], "stale")
            atomic_json(
                root / "forecast/latest.json",
                {"issue_utc": (now + timedelta(hours=1)).isoformat()},
            )
            self.assertEqual(freshness(root, "forecast", now)["status"], "stale")


def _response(code, headers=None):
    response = requests.Response()
    response.status_code = code
    response.headers.update(headers or {})
    return response


class OpenMeteoRetryTests(unittest.TestCase):
    def setUp(self):
        lga_rainfall._last_request[0] = None

    def test_rate_limit_waits_then_succeeds(self):
        replies = [_response(429, {"Retry-After": "30"}), _response(429), _response(200)]
        with mock.patch.object(lga_rainfall.requests, "get", side_effect=replies), \
                mock.patch.object(lga_rainfall.time, "sleep") as sleep:
            self.assertEqual(lga_rainfall._get("url", {}).status_code, 200)
        waits = [c.args[0] for c in sleep.call_args_list if c.args[0] >= 30]
        self.assertEqual(waits, [31, 2 * lga_rainfall.RATE_LIMIT_WAIT_SECONDS])

    def test_client_error_is_not_retried(self):
        with mock.patch.object(lga_rainfall.requests, "get", return_value=_response(400)) as get, \
                mock.patch.object(lga_rainfall.time, "sleep"):
            with self.assertRaises(requests.HTTPError):
                lga_rainfall._get("url", {})
        self.assertEqual(get.call_count, 1)

    def test_gives_up_after_max_attempts(self):
        with mock.patch.object(lga_rainfall.requests, "get", return_value=_response(503)) as get, \
                mock.patch.object(lga_rainfall.time, "sleep"):
            with self.assertRaises(requests.HTTPError):
                lga_rainfall._get("url", {})
        self.assertEqual(get.call_count, lga_rainfall.MAX_ATTEMPTS)

    def test_consecutive_requests_are_spaced(self):
        clock = iter([100.0, 100.5, 100.5])
        with mock.patch.object(lga_rainfall.requests, "get", return_value=_response(200)), \
                mock.patch.object(lga_rainfall.time, "monotonic", side_effect=lambda: next(clock)), \
                mock.patch.object(lga_rainfall.time, "sleep") as sleep:
            lga_rainfall._get("url", {})
            lga_rainfall._get("url", {})
        sleep.assert_called_once_with(lga_rainfall.REQUEST_INTERVAL_SECONDS - 0.5)
