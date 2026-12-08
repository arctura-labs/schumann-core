"""Unit tests on synthetic images with the real profile layout (no third-party images needed)."""

from __future__ import annotations

import contextlib
import json
import os
import stat
import tempfile
import signal
import time
import unittest
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock
from zoneinfo import ZoneInfo

import httpx
import main as main_module
import numpy as np

from calibrator import ColorbarCalibrator
from extractor import (
    DEFAULT_PROFILE_PATH,
    LayoutError,
    SpectrogramExtractor,
    StaleSourceError,
    load_profile,
    validate_dataset_contract,
)
from fetcher import DEFAULT_USER_AGENT, DownloadTimeoutError, FetchError, SpectrogramFetcher, StationFetchConfig
from main import WebhookError, post_ingest_webhook, _full_sync_due, build_incremental_slice, main, run_pipeline, write_json_atomic
from tests.synthetic_spectrogram import (
    PROFILE,
    build_synthetic_palette,
    data_end_for,
    generate_synthetic_spectrogram,
    image_to_png_bytes,
    plot_column,
)

TOMSK = ZoneInfo("Asia/Tomsk")
DAY1 = date(2026, 12, 3)
# Data drawn up to 20:15 Tomsk (13:15Z) on the third canvas day; fetched 5 minutes later.
LAST_LOCAL = datetime(2026, 12, 5, 20, 15)
REFERENCE = datetime(2026, 12, 5, 13, 20, tzinfo=timezone.utc)
END_COL = data_end_for(PROFILE, DAY1, LAST_LOCAL)


def synthetic(**kwargs: Any):
    kwargs.setdefault("data_end_col", END_COL)
    return generate_synthetic_spectrogram(day1=DAY1, **kwargs)


class CalibrationTest(unittest.TestCase):
    def test_dynamic_colorbar_calibration_cielab_and_rgb(self) -> None:
        """Calibrator recovers [0..1000] scale dynamically from standard and custom colorbars."""
        img = synthetic(draw_colorbar_border_ticks=True)
        lut = build_synthetic_palette()
        sample_levels = [0, 120, 250, 490, 640, 820, 1000]
        sample_pixels = np.array([[lut[level] for level in sample_levels]], dtype=np.uint8)

        for space in ("cielab", "rgb"):
            calibrator = ColorbarCalibrator(color_space=space)
            calibration = calibrator.calibrate_from_image(img, PROFILE.colorbar_bbox)
            mapped = calibrator.map_pixels(sample_pixels, calibration)[0]
            for expected, actual in zip(sample_levels, mapped, strict=True):
                self.assertAlmostEqual(int(actual), expected, delta=6, msg=f"{space}: {expected} vs {actual}")

        custom_stops = ((0, (35, 10, 65)), (500, (20, 145, 140)), (1000, (250, 215, 45)))
        custom_img = synthetic(color_stops=custom_stops)
        custom_lut = build_synthetic_palette(custom_stops)
        calibrator = ColorbarCalibrator(color_space="cielab")
        cal = calibrator.calibrate_from_image(custom_img, PROFILE.colorbar_bbox)
        probe = np.array([[custom_lut[0], custom_lut[500], custom_lut[1000]]], dtype=np.uint8)
        recovered = calibrator.map_pixels(probe, cal)[0].tolist()
        self.assertAlmostEqual(recovered[0], 0, delta=5)
        self.assertAlmostEqual(recovered[1], 500, delta=6)
        self.assertAlmostEqual(recovered[2], 1000, delta=5)


class TimeAxisTest(unittest.TestCase):
    def test_axis_is_anchored_on_image_columns_and_dates(self) -> None:
        """Timestamps come from the pixel column and the image dates, not from the clock."""
        ds = SpectrogramExtractor().extract(synthetic(), PROFILE, reference_utc=REFERENCE)
        self.assertEqual(ds["station_timezone_original"], "UTC+7")
        self.assertEqual(ds["generated_at_utc"], "2026-12-05T13:20:00Z")
        self.assertEqual(ds["timestamps_utc"][0], "2026-12-04T13:15:00Z")
        self.assertEqual(ds["timestamps_utc"][1], "2026-12-04T13:18:00Z")
        self.assertEqual(ds["timestamps_utc"][-1], "2026-12-05T13:15:00Z")
        self.assertEqual(len(ds["timestamps_utc"]), 481)  # 24 h at 3 min, both ends included
        self.assertEqual(len(set(ds["timestamps_utc"])), 481)  # 24:00 duplicate column skipped
        self.assertEqual(ds["quality"]["status"], "ok")

        full = SpectrogramExtractor().extract(
            synthetic(), PROFILE, reference_utc=REFERENCE, extract_full_canvas=True
        )
        self.assertEqual(full["timestamps_utc"][0], "2026-12-02T17:00:00Z")  # 00:00 Tomsk on day 1
        self.assertEqual(full["timestamps_utc"][-1], "2026-12-05T13:15:00Z")
        self.assertEqual(len(full["timestamps_utc"]), 480 * 2 + 406)

    def test_reference_clock_does_not_move_the_axis(self) -> None:
        """A later fetch of the same image yields the same timestamps (no 'now'-based shift)."""
        later = REFERENCE + timedelta(minutes=50)
        a = SpectrogramExtractor().extract(synthetic(), PROFILE, reference_utc=REFERENCE)
        b = SpectrogramExtractor().extract(synthetic(), PROFILE, reference_utc=later)
        self.assertEqual(a["timestamps_utc"], b["timestamps_utc"])

    def test_canvas_not_rolled_over_after_midnight(self) -> None:
        """At 00:05 Tomsk the server may still serve yesterday's canvas: day 1 recedes one day."""
        last = datetime(2026, 12, 5, 23, 51)
        img = generate_synthetic_spectrogram(day1=DAY1, data_end_col=data_end_for(PROFILE, DAY1, last))
        ref = datetime(2026, 12, 6, 0, 5, tzinfo=TOMSK).astimezone(timezone.utc)
        ds = SpectrogramExtractor().extract(img, PROFILE, reference_utc=ref)
        self.assertEqual(ds["timestamps_utc"][-1], "2026-12-05T16:51:00Z")
        self.assertEqual(ds["quality"]["status"], "ok")

    def test_rolled_canvas_right_after_midnight(self) -> None:
        """The new canvas (day 3 = today) with a single column of data is read as today."""
        day1 = date(2026, 12, 4)
        img = generate_synthetic_spectrogram(
            day1=day1, data_end_col=data_end_for(PROFILE, day1, datetime(2026, 12, 6, 0, 0))
        )
        ref = datetime(2026, 12, 6, 0, 5, tzinfo=TOMSK).astimezone(timezone.utc)
        ds = SpectrogramExtractor().extract(img, PROFILE, reference_utc=ref)
        self.assertEqual(ds["timestamps_utc"][-1], "2026-12-05T17:00:00Z")

    def test_wrong_image_dates_raise(self) -> None:
        """A stale mirror (labels from another date) is rejected instead of being relabelled."""
        with self.assertRaisesRegex(
            StaleSourceError, r"2026-12-03\.\.2026-12-05 do not match today's canvas 2026-12-10\.\.2026-12-12 at"
        ):
            SpectrogramExtractor().extract(
                synthetic(), PROFILE, reference_utc=REFERENCE + timedelta(days=7)
            )
        # An old canvas with a full third day: the message keeps today's expectation first
        old_full = generate_synthetic_spectrogram(
            day1=DAY1,
            data_end_col=data_end_for(PROFILE, DAY1, datetime(2026, 12, 5, 23, 51)),
            label_dates=[date(2025, 8, 30), date(2025, 8, 31), date(2025, 9, 1)],
        )
        ref = datetime(2026, 12, 5, 9, 19, tzinfo=TOMSK).astimezone(timezone.utc)
        with self.assertRaisesRegex(
            StaleSourceError, r"today's canvas 2026-12-03\.\.2026-12-05 \(or 2026-12-02\.\.2026-12-04 before rollover"
        ):
            SpectrogramExtractor().extract(old_full, PROFILE, reference_utc=ref)
        mislabelled = synthetic(label_dates=[date(2025, 8, 30), date(2025, 8, 31), date(2025, 9, 1)])
        with self.assertRaises(StaleSourceError):
            SpectrogramExtractor().extract(mislabelled, PROFILE, reference_utc=REFERENCE)

    def test_stale_data_is_offline(self) -> None:
        """Data ending more than max_staleness before the reference clock is offline."""
        late = REFERENCE + timedelta(minutes=PROFILE.max_staleness_minutes + 10)
        ds = SpectrogramExtractor().extract(synthetic(), PROFILE, reference_utc=late)
        self.assertEqual(ds["quality"]["status"], "offline")
        self.assertEqual(ds["timestamps_utc"][-1], "2026-12-05T13:15:00Z")

    def test_long_upstream_delay_never_emits_zeros(self) -> None:
        """A 2 h publishing delay moves the data end back; black future columns are not data."""
        delayed_end = END_COL - 40
        ds = SpectrogramExtractor().extract(
            synthetic(data_end_col=delayed_end), PROFILE, reference_utc=REFERENCE
        )
        self.assertEqual(ds["timestamps_utc"][-1], "2026-12-05T11:15:00Z")
        self.assertEqual(ds["quality"]["missing_columns"], 0)
        self.assertFalse(any(all(v == 0 for v in row) for row in ds["intensities"]))


class LayoutValidationTest(unittest.TestCase):
    def test_resized_image_is_rejected(self) -> None:
        img = synthetic().resize((1500, 460))
        with self.assertRaises(LayoutError):
            SpectrogramExtractor().extract(img, PROFILE, reference_utc=REFERENCE)

    def test_shifted_layout_is_rejected(self) -> None:
        arr = np.asarray(synthetic())
        shifted = np.zeros_like(arr)
        shifted[:, 5:] = arr[:, :-5]
        from PIL import Image

        with self.assertRaises(LayoutError):
            SpectrogramExtractor().extract(Image.fromarray(shifted), PROFILE, reference_utc=REFERENCE)

    def test_inverted_palette_is_rejected(self) -> None:
        stops = ((0, (252, 248, 242)), (500, (40, 205, 85)), (1000, (0, 0, 30)))
        with self.assertRaises(LayoutError):
            SpectrogramExtractor().extract(synthetic(color_stops=stops), PROFILE, reference_utc=REFERENCE)

    def test_unreadable_date_label_is_rejected(self) -> None:
        arr = np.asarray(synthetic()).copy()
        left, top, right, bottom = PROFILE.date_label_bbox
        arr[top + 2 : top + 5, 290:300] = 255  # smudge over the first label
        from PIL import Image

        with self.assertRaises(LayoutError):
            SpectrogramExtractor().extract(Image.fromarray(arr), PROFILE, reference_utc=REFERENCE)


class ExtractionTest(unittest.TestCase):
    def test_data_contract_and_harmonic_extraction_accuracy(self) -> None:
        """Dataset adheres to the README payload format and recovers all 5 Schumann modes."""
        expected_modes = {7.83: 820, 14.3: 640, 20.8: 490, 27.3: 360, 33.8: 250}
        ds = SpectrogramExtractor().extract(
            synthetic(harmonic_amplitudes=expected_modes), PROFILE, reference_utc=REFERENCE
        )
        validate_dataset_contract(ds)
        self.assertEqual(ds["schema_version"], "2.0.0")
        self.assertEqual(ds["frequency_axis_hz"][:4], [0.0, 0.1, 0.2, 0.3])
        self.assertEqual(ds["frequency_axis_hz"][-1], 40.0)
        self.assertEqual(len(ds["frequency_axis_hz"]), 401)

        for freq_hz, target in expected_modes.items():
            series = ds["harmonics"][str(freq_hz)]
            self.assertEqual(len(series), len(ds["timestamps_utc"]))
            self.assertAlmostEqual(float(np.median(series)), target, delta=20, msg=str(freq_hz))

        idx_3hz = ds["frequency_axis_hz"].index(3.0)
        self.assertAlmostEqual(ds["intensities"][0][idx_3hz], 120, delta=15)

    def test_quality_whiteout_blackout_and_omitted_columns(self) -> None:
        """Whiteout is measured, blackout columns are omitted from the payload and counted missing."""
        extractor = SpectrogramExtractor()
        whiteout = ((END_COL - 100, END_COL - 80), (200, 280))
        ok = extractor.extract(synthetic(whiteout_patch=whiteout), PROFILE, reference_utc=REFERENCE)
        self.assertEqual(ok["quality"]["status"], "ok")
        self.assertGreater(ok["quality"]["saturation_ratio"], 0.0)
        self.assertLess(ok["quality"]["saturation_ratio"], 0.25)

        gap = (END_COL - 200, END_COL - 152)
        degraded = extractor.extract(synthetic(blackout_col_ranges=[gap]), PROFILE, reference_utc=REFERENCE)
        self.assertEqual(degraded["quality"]["status"], "degraded")
        self.assertEqual(degraded["quality"]["missing_columns"], 48)
        self.assertEqual(len(degraded["timestamps_utc"]), 481 - 48)
        self.assertFalse(any(all(v == 0 for v in row) for row in degraded["intensities"]))
        gap_start = datetime(2026, 12, 5, 20, 15, tzinfo=TOMSK) - timedelta(minutes=3 * 198)
        self.assertNotIn(
            gap_start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), degraded["timestamps_utc"]
        )

        outage = extractor.extract(
            synthetic(blackout_col_ranges=[(END_COL - 400, END_COL - 5)]), PROFILE, reference_utc=REFERENCE
        )
        self.assertEqual(outage["quality"]["status"], "offline")

    def test_logo_overlay_is_ignored(self) -> None:
        """The overlay logo is neither data, saturation, nor a data-end marker."""
        logo_left = PROFILE.ignore_rects[0][0] - PROFILE.plot_bbox[0]
        last = datetime(2026, 12, 5, 23, 0)  # data reaches under the logo
        img = generate_synthetic_spectrogram(day1=DAY1, data_end_col=data_end_for(PROFILE, DAY1, last))
        self.assertLess(logo_left, plot_column(PROFILE, DAY1, last))
        ref = datetime(2026, 12, 5, 23, 5, tzinfo=TOMSK).astimezone(timezone.utc)
        ds = SpectrogramExtractor().extract(img, PROFILE, reference_utc=ref)
        self.assertEqual(ds["quality"]["saturation_ratio"], 0.0)
        self.assertEqual(ds["timestamps_utc"][-1], "2026-12-05T16:00:00Z")
        self.assertIsNone(ds["intensities"][-1][0])  # 0 Hz cell under the logo carries no data
        self.assertIsNotNone(ds["intensities"][-1][ds["frequency_axis_hz"].index(7.5)])  # logo ends at 7.4 Hz
        self.assertTrue(all(v is not None for series in ds["harmonics"].values() for v in series))

        # Without data under the logo, the logo itself must not extend the data end
        ds_short = SpectrogramExtractor().extract(synthetic(), PROFILE, reference_utc=REFERENCE)
        self.assertEqual(ds_short["timestamps_utc"][-1], "2026-12-05T13:15:00Z")

    def test_harmonic_is_null_only_when_whole_band_is_masked(self) -> None:
        profile = replace(PROFILE, ignore_rects=[[1436, 0, 1500, 120]])  # covers the 7.83 Hz band too
        last = datetime(2026, 12, 5, 23, 0)
        img = generate_synthetic_spectrogram(day1=DAY1, data_end_col=data_end_for(PROFILE, DAY1, last))
        ref = datetime(2026, 12, 5, 23, 5, tzinfo=TOMSK).astimezone(timezone.utc)
        ds = SpectrogramExtractor().extract(img, profile, reference_utc=ref)
        self.assertIsNone(ds["harmonics"]["7.83"][-1])
        self.assertIsNotNone(ds["harmonics"]["7.83"][0])

    def test_contract_accepts_null_and_rejects_bad_cells(self) -> None:
        ds = SpectrogramExtractor().extract(synthetic(), PROFILE, reference_utc=REFERENCE)
        ds["intensities"][0][0] = None
        ds["harmonics"]["7.83"][0] = None
        validate_dataset_contract(ds)
        for bad in (True, "5", 1001):
            for target in (ds["intensities"][0], ds["harmonics"]["7.83"]):
                target[1] = bad
                with self.assertRaises(ValueError):
                    validate_dataset_contract(ds)
                target[1] = 0


class FetcherTest(unittest.TestCase):
    def test_fetcher_retry_backoff_and_checksum_skip(self) -> None:
        png_bytes = image_to_png_bytes(synthetic())
        attempts = 0
        identity_requests = 0
        sleeps: list[float] = []
        user_agents: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts, identity_requests
            attempts += 1
            user_agents.append(request.headers["User-Agent"])
            identity_requests += request.headers.get("Accept-Encoding") == "identity"
            if attempts < 3:
                return httpx.Response(503, content=b"Service Unavailable", request=request)
            return httpx.Response(200, content=png_bytes, request=request)

        fetcher = SpectrogramFetcher(
            max_retries=3, backoff_base_seconds=1.0, sleep_fn=sleeps.append, transport=httpx.MockTransport(handler)
        )
        cfg = StationFetchConfig(source="tomsk", urls=("https://example.test/shm.png",))

        with tempfile.TemporaryDirectory() as tmp_dir:
            state_path = Path(tmp_dir) / ".schumann_state.json"
            output_path = Path(tmp_dir) / "latest_24h.json"
            result = fetcher.fetch_station(cfg, state_path=state_path, output_path=output_path)
            self.assertEqual(attempts, 3)
            self.assertEqual(sleeps, [1.0, 2.0])
            self.assertFalse(result.unchanged)
            self.assertEqual(set(user_agents), {DEFAULT_USER_AGENT})
            self.assertEqual(identity_requests, attempts)

            write_json_atomic(state_path, {"source": "tomsk", "sha256": result.sha256})
            write_json_atomic(output_path, {"placeholder": True})
            self.assertTrue(fetcher.fetch_station(cfg, state_path=state_path, output_path=output_path).unchanged)

            output_path.unlink()
            self.assertFalse(fetcher.fetch_station(cfg, state_path=state_path, output_path=output_path).unchanged)

    def test_reached_tells_http_answers_from_transport_failures(self) -> None:
        def refused(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down", request=request)

        def to_http(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"Location": "http://example.test/x.png"}, request=request)

        def loop(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"Location": "https://example.test/again"}, request=request)

        cfg = StationFetchConfig(source="tomsk", urls=("https://a.test/x.png", "https://b.test/x.png"))
        cases = {
            "503": (lambda r: httpx.Response(503, request=r), True),
            "404": (lambda r: httpx.Response(404, request=r), True),
            "transport": (refused, False),
            "redirect to http": (to_http, True),
            "too many redirects": (loop, True),
        }
        for name, (handler, reached) in cases.items():
            with self.subTest(name):
                fetcher = SpectrogramFetcher(sleep_fn=lambda _: None, transport=httpx.MockTransport(handler))
                with self.assertRaises(FetchError) as caught:
                    fetcher.fetch_station(cfg)
                self.assertIs(caught.exception.reached, reached)

        def mixed(request: httpx.Request) -> httpx.Response:
            return refused(request) if request.url.host == "a.test" else httpx.Response(404, request=request)

        with self.assertRaises(FetchError) as caught:
            SpectrogramFetcher(sleep_fn=lambda _: None, transport=httpx.MockTransport(mixed)).fetch_station(cfg)
        self.assertTrue(caught.exception.reached)

    def test_total_download_deadline_stops_a_slow_stream(self) -> None:
        ticks = iter(range(0, 1000, 40))  # each clock read advances 40 s

        calls: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(1)
            return httpx.Response(200, content=iter([b"x"] * 10), request=request)

        fetcher = SpectrogramFetcher(
            total_timeout_seconds=60, sleep_fn=lambda _: None, clock=lambda: next(ticks),
            transport=httpx.MockTransport(handler),
        )
        cfg = StationFetchConfig(source="tomsk", urls=("https://example.test/shm.png",))
        with self.assertRaisesRegex(FetchError, "exceeded 60s"):
            fetcher.fetch_station(cfg)
        self.assertEqual(len(calls), 1)  # a timed-out download is not retried

    def test_download_and_pixel_caps(self) -> None:
        calls = 0

        def big(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, content=b"\xff" * 2048, request=request)

        fetcher = SpectrogramFetcher(
            max_download_bytes=1024, sleep_fn=lambda _: None, transport=httpx.MockTransport(big)
        )
        cfg = StationFetchConfig(source="tomsk", urls=("https://example.test/shm.jpg",))
        with self.assertRaises(FetchError):
            fetcher.fetch_station(cfg)
        self.assertEqual(calls, 1)  # oversize responses are not retried

        from PIL import Image

        huge = image_to_png_bytes(Image.new("RGB", (4000, 1001)))
        fetcher = SpectrogramFetcher(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=huge, request=r))
        )
        with self.assertRaises(FetchError):
            fetcher.fetch_station(cfg)

    def test_non_https_redirect_is_refused_without_retry(self) -> None:
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(str(request.url))
            return httpx.Response(302, headers={"Location": "http://example.test/shm.jpg"}, request=request)

        fetcher = SpectrogramFetcher(sleep_fn=lambda _: None, transport=httpx.MockTransport(handler))
        with self.assertRaises(FetchError):
            fetcher.fetch_station(StationFetchConfig(source="tomsk", urls=("https://example.test/shm.jpg",)))
        self.assertEqual(calls, ["https://example.test/shm.jpg"])

    def test_only_jpeg_and_png_are_decoded(self) -> None:
        from io import BytesIO

        from PIL import Image

        from fetcher import decode_rgb_image

        for fmt in ("GIF", "BMP", "TIFF"):
            buf = BytesIO()
            Image.new("RGB", (8, 8)).save(buf, format=fmt)
            with self.assertRaises(FetchError, msg=fmt):
                decode_rgb_image(buf.getvalue(), fmt)
        buf = BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="JPEG")
        self.assertEqual(decode_rgb_image(buf.getvalue(), "jpeg").size, (8, 8))

    def test_fetcher_raises_when_station_unreachable(self) -> None:
        fetcher = SpectrogramFetcher(
            max_retries=2,
            sleep_fn=lambda _: None,
            transport=httpx.MockTransport(lambda req: httpx.Response(502, request=req)),
        )
        with self.assertRaises(FetchError):
            fetcher.fetch_station(StationFetchConfig(source="tomsk", urls=("https://down.example/a.png",)))

    def test_profile_sources_are_https_sos70_copies(self) -> None:
        self.assertEqual(
            PROFILE.urls,
            ("https://sos70.ru/provider.php?file=shm.jpg", "https://theswissfrequency.com/schumann/schumann.jpg"),
        )
        self.assertEqual(PROFILE.minutes_per_px, 3)


class ProfileValidationTest(unittest.TestCase):
    def _load_with(self, old: str, new: str) -> None:
        text = DEFAULT_PROFILE_PATH.read_text(encoding="utf-8")
        self.assertIn(old, text)
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "p.toml"
            path.write_text(text.replace(old, new, 1), encoding="utf-8")
            load_profile(path)

    def test_incoherent_or_insecure_profiles_are_rejected(self) -> None:
        cases = (
            ('"https://sos70.ru/', '"http://sos70.ru/'),
            ("day_width_px = 481", "day_width_px = 470"),
            ("plot_bbox = [60, 30, 1501, 430]", "plot_bbox = [60, 30, 1601, 430]"),
            ("reference_size = [1540, 460]", "reference_size = [40000, 40000]"),
        )
        for old, new in cases:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self._load_with(old, new)


def _upstream(png: bytes) -> httpx.MockTransport:
    return httpx.MockTransport(lambda r: httpx.Response(200, content=png, request=r))


class PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.png = image_to_png_bytes(synthetic())
        self.fetcher = SpectrogramFetcher(sleep_fn=lambda _: None, transport=_upstream(self.png))
        self.payloads: list[dict[str, Any]] = []

    @property
    def sent(self) -> list[str]:
        return [ts for payload in self.payloads for ts in payload["timestamps_utc"]]

    def _webhook(self, status: int = 200) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers.get("Authorization"), "Bearer test-token")
            body = json.loads(request.content.decode("utf-8"))
            validate_dataset_contract(body)
            self.payloads.append(body)
            return httpx.Response(status, json={"detail": "rejected"}, request=request)

        return httpx.MockTransport(handler)

    def _run(self, out_dir: Path, status: int = 200, reference: datetime = REFERENCE, **kwargs: Any):
        return run_pipeline(
            output_dir=out_dir,
            profile=PROFILE,
            fetcher=self.fetcher,
            webhook_url="https://ingest.example/webhook",
            webhook_token="test-token",
            webhook_transport=self._webhook(status),
            sleep_fn=lambda _: None,
            reference_utc=reference,
            **kwargs,
        )

    def test_pipeline_atomic_write_state_and_webhook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            dataset = self._run(out_dir)
            assert dataset is not None
            self.assertEqual(dataset["source"], "tomsk")

            for name in ("latest_24h.json", "latest_72h.json"):
                self.assertEqual(stat.S_IMODE((out_dir / name).stat().st_mode), 0o644)
            self.assertEqual(list(out_dir.glob("*.tmp")), [])

            # First delivery is the full canvas backfill, split in chunks
            self.assertEqual(len(self.payloads), 5)
            self.assertEqual(len(self.sent), 480 * 2 + 406)

            state = json.loads((out_dir / ".schumann_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["url"], "https://sos70.ru/provider.php?file=shm.jpg")
            self.assertEqual(state["sha256_first_seen_utc"], "2026-12-05T13:20:00Z")
            self.assertEqual(state["last_data_end_utc"], "2026-12-05T13:15:00Z")
            self.assertEqual(state["last_ingested_timestamp_utc"], "2026-12-05T13:15:00Z")
            self.assertEqual(state["webhook_synced"], "true")

            # Unchanged image within max_staleness is skipped
            self.assertIsNone(self._run(out_dir, reference=REFERENCE + timedelta(minutes=15)))

            incremental = build_incremental_slice(dataset, "2026-12-05T13:09:00Z", overlap_slices=2)
            self.assertEqual(incremental["timestamps_utc"][0], "2026-12-05T13:06:00Z")
            self.assertEqual(incremental["timestamps_utc"][-1], "2026-12-05T13:15:00Z")

    def test_frozen_upstream_image_becomes_offline_without_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            self._run(out_dir)
            self.payloads.clear()
            later = REFERENCE + timedelta(minutes=PROFILE.max_staleness_minutes + 15)
            dataset = self._run(out_dir, reference=later)
            assert dataset is not None
            self.assertEqual(dataset["quality"]["status"], "offline")
            self.assertEqual(self.payloads, [])
            written = json.loads((out_dir / "latest_24h.json").read_text(encoding="utf-8"))
            self.assertEqual(written["quality"]["status"], "offline")

    def test_full_canvas_is_resent_when_the_last_full_sync_is_over_a_day_old(self) -> None:
        day1 = date(2026, 12, 2)
        first_png = image_to_png_bytes(
            generate_synthetic_spectrogram(
                day1=day1, data_end_col=data_end_for(PROFILE, day1, datetime(2026, 12, 4, 5, 0))
            )
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            self.fetcher = SpectrogramFetcher(sleep_fn=lambda _: None, transport=_upstream(first_png))
            self._run(out_dir, reference=datetime(2026, 12, 4, 5, 5, tzinfo=TOMSK).astimezone(timezone.utc))
            self.payloads_first = self.sent[:]
            self.fetcher = SpectrogramFetcher(sleep_fn=lambda _: None, transport=_upstream(self.png))
            self._run(out_dir)  # 39 h later

            resumed = self.sent[len(self.payloads_first):]
            self.assertEqual(resumed[0], "2026-12-02T17:00:00Z")  # 39 h since the last full sync: full resend
            self.assertEqual(resumed[-1], "2026-12-05T13:15:00Z")
            self.assertEqual(len(resumed), 480 * 2 + 406)

    def test_chunked_backfill_fits_a_body_limit_and_retries_after_a_failure(self) -> None:
        accepted: list[str] = []
        fail_on_call = 3

        def handler(request: httpx.Request) -> httpx.Response:
            if len(request.content) > 1_000_000:
                return httpx.Response(413, request=request)
            if fail_on_call and len(accepted) >= 2 * 288:
                return httpx.Response(422, request=request)
            accepted.extend(json.loads(request.content)["timestamps_utc"])
            return httpx.Response(200, request=request)

        def run() -> None:
            run_pipeline(
                output_dir=out_dir, profile=PROFILE, fetcher=self.fetcher, webhook_url="https://ingest.example/w",
                webhook_transport=httpx.MockTransport(handler), sleep_fn=lambda _: None, reference_utc=REFERENCE,
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            with self.assertRaises(WebhookError):
                run()
            state = json.loads((out_dir / ".schumann_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["last_ingested_timestamp_utc"], accepted[-1])
            self.assertEqual(len(accepted), 2 * 288)

            fail_on_call = 0
            run()  # the full sync never finished, so it is sent again
            self.assertEqual(accepted[-1], "2026-12-05T13:15:00Z")

    def test_full_resend_is_due_once_a_day(self) -> None:
        now = REFERENCE
        self.assertTrue(_full_sync_due({}, now))
        self.assertTrue(_full_sync_due({"last_full_sync_utc": "garbage"}, now))
        self.assertFalse(_full_sync_due({"last_full_sync_utc": "2026-12-04T13:21:00Z"}, now))
        self.assertTrue(_full_sync_due({"last_full_sync_utc": "2026-12-04T13:20:00Z"}, now))

    def test_full_sync_time_survives_incremental_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            self._run(out_dir)
            self._run(out_dir, reference=REFERENCE + timedelta(hours=1))
            state = json.loads((out_dir / ".schumann_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["last_full_sync_utc"], "2026-12-05T13:20:00Z")

    def test_full_sync_time_is_stored_only_after_a_full_delivery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            with self.assertRaises(WebhookError):
                self._run(out_dir, status=422)
            state = json.loads((out_dir / ".schumann_state.json").read_text(encoding="utf-8"))
            self.assertNotIn("last_full_sync_utc", state)
            self._run(out_dir)
            state = json.loads((out_dir / ".schumann_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["last_full_sync_utc"], "2026-12-05T13:20:00Z")

    def test_offline_by_gaps_is_still_ingested(self) -> None:
        png = image_to_png_bytes(synthetic(blackout_col_ranges=[(END_COL - 400, END_COL - 5)]))
        self.fetcher = SpectrogramFetcher(sleep_fn=lambda _: None, transport=_upstream(png))
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset = self._run(Path(tmp_dir))
            assert dataset is not None
            self.assertEqual(dataset["quality"]["status"], "offline")
            self.assertEqual(len(self.sent), 480 * 2 + 406 - 395)

    def test_webhook_synced_is_kept_when_nothing_was_sent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            with self.assertRaises(WebhookError):
                self._run(out_dir, status=422)
            later = REFERENCE + timedelta(minutes=PROFILE.max_staleness_minutes + 15)
            self.payloads.clear()
            self._run(out_dir, reference=later)  # frozen image: no delivery attempted
            self.assertEqual(self.payloads, [])
            state = json.loads((out_dir / ".schumann_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["webhook_synced"], "false")

    def test_malformed_first_seen_restarts_the_clock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            self._run(out_dir)
            state_path = out_dir / ".schumann_state.json"
            for bad in ("not-a-date", "2026-12-05T10:00:00"):
                state = json.loads(state_path.read_text(encoding="utf-8"))
                state.update(sha256_first_seen_utc=bad, webhook_synced="false")
                write_json_atomic(state_path, state)
                with self.assertLogs("schumann_core", level="WARNING"):
                    self._run(out_dir, reference=REFERENCE + timedelta(minutes=5))
                state = json.loads(state_path.read_text(encoding="utf-8"))
                self.assertEqual(state["sha256_first_seen_utc"], "2026-12-05T13:25:00Z")

    def test_webhook_rejection_raises_after_writing_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            with self.assertRaises(WebhookError) as ctx:
                self._run(out_dir, status=422)
            self.assertIn("HTTP 422", str(ctx.exception))
            self.assertIn("rejected", str(ctx.exception))
            state = json.loads((out_dir / ".schumann_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["webhook_synced"], "false")
            self.assertNotIn("last_ingested_timestamp_utc", state)

    def test_layout_failure_keeps_previous_outputs(self) -> None:
        bad_png = image_to_png_bytes(synthetic().resize((1500, 460)))
        self.fetcher = SpectrogramFetcher(sleep_fn=lambda _: None, transport=_upstream(bad_png))
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            for name in ("latest_24h.json", "latest_72h.json"):
                write_json_atomic(out_dir / name, {"previous": True})
            with self.assertRaises(LayoutError):
                self._run(out_dir)
            for name in ("latest_24h.json", "latest_72h.json"):
                self.assertEqual(json.loads((out_dir / name).read_text(encoding="utf-8")), {"previous": True})
            self.assertEqual(self.payloads, [])


class WebhookRetryTest(unittest.TestCase):
    def _post(self, statuses: list[int | Exception]) -> tuple[list[float], int]:
        calls: list[int] = []
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            outcome = statuses[len(calls)]
            calls.append(1)
            if isinstance(outcome, Exception):
                raise outcome
            return httpx.Response(outcome, request=request)

        try:
            post_ingest_webhook(
                "https://ingest.example/w", {"timestamps_utc": ["2026-12-05T13:15:00Z"]},
                sleep_fn=sleeps.append, transport=httpx.MockTransport(handler),
            )
        finally:
            self.calls = len(calls)
        return sleeps, len(calls)

    def test_retries_5xx_with_backoff_then_succeeds(self) -> None:
        self.assertEqual(self._post([503, 429, 200]), ([1.0, 2.0], 3))

    def test_gives_up_on_4xx_without_retrying(self) -> None:
        with self.assertRaises(WebhookError):
            self._post([400, 200])
        self.assertEqual(self.calls, 1)

    def test_network_errors_exhaust_attempts(self) -> None:
        with self.assertRaises(WebhookError):
            self._post([httpx.ReadTimeout("slow")] * 3)
        self.assertEqual(self.calls, 3)


def _today_image(base: Path) -> Path:
    now_local = datetime.now(TOMSK).replace(tzinfo=None)
    day1 = now_local.date() - timedelta(days=2)
    img = generate_synthetic_spectrogram(
        day1=day1, data_end_col=data_end_for(PROFILE, day1, now_local - timedelta(minutes=10))
    )
    path = base / "synthetic_tomsk.png"
    img.save(path, format="PNG")
    return path


class CliTest(unittest.TestCase):
    _today_image = staticmethod(_today_image)

    def test_cli_offline_image_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            img_path = self._today_image(base)
            out_dir = base / "out"
            with mock.patch.dict(os.environ, {"INGEST_WEBHOOK_URL": ""}):
                exit_code = main(["--input-image", str(img_path), "--output-dir", str(out_dir)])
            self.assertEqual(exit_code, 0)
            written = json.loads((out_dir / "latest_24h.json").read_text(encoding="utf-8"))
            validate_dataset_contract(written)
            self.assertEqual(written["source"], "tomsk")
            self.assertEqual(written["station_timezone_original"], "UTC+7")

    def test_job_timeout_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch("main.JOB_TIMEOUT_SECONDS", 1), mock.patch(
            "main.run_pipeline", side_effect=lambda **_: time.sleep(5)
        ):
            self.assertEqual(main(["--output-dir", tmp_dir]), 1)
        self.assertEqual(signal.alarm(0), 0)  # the job alarm is cleared on the way out

    def test_job_alarm_is_cleared_after_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch("main.run_pipeline"):
            self.assertEqual(main(["--output-dir", tmp_dir]), 0)
        self.assertEqual(signal.alarm(0), 0)

    def test_job_timeout_is_not_swallowed_by_network_error_handlers(self) -> None:
        def slow(request: httpx.Request) -> httpx.Response:
            raise main_module.JobTimeout("alarm")  # raised inside httpx's transport call

        fetcher = SpectrogramFetcher(sleep_fn=lambda _: None, transport=httpx.MockTransport(slow))
        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch("main.SpectrogramFetcher", return_value=fetcher):
            self.assertEqual(main(["--output-dir", tmp_dir]), 1)

    def test_cli_returns_nonzero_on_webhook_failure_and_layout_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            img_path = self._today_image(base)
            env = {"INGEST_WEBHOOK_URL": "https://ingest.example/webhook"}
            with mock.patch.dict(os.environ, env), mock.patch(
                "main.post_ingest_webhook", side_effect=WebhookError("HTTP 422: 'bad'")
            ):
                code = main(["--input-image", str(img_path), "--output-dir", str(base / "out")])
            self.assertNotEqual(code, 0)

            bad = base / "bad.png"
            synthetic().resize((1500, 460)).save(bad, format="PNG")
            code = main(["--input-image", str(bad), "--output-dir", str(base / "out2")])
            self.assertNotEqual(code, 0)
            self.assertFalse((base / "out2" / "latest_24h.json").exists())


class RunStatusTest(unittest.TestCase):
    T0 = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)

    def _main(self, out: Path, now: datetime, fetcher_transport: httpx.MockTransport | None = None, **pipeline: Any) -> int:
        patches = [mock.patch.dict(os.environ, {"INGEST_WEBHOOK_URL": ""})]
        if fetcher_transport is not None:
            fetcher = SpectrogramFetcher(sleep_fn=lambda _: None, transport=fetcher_transport)
            patches.append(mock.patch("main.SpectrogramFetcher", return_value=fetcher))
        if pipeline:
            patches.append(mock.patch("main.run_pipeline", **pipeline))
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            return main(["--output-dir", str(out)], now_fn=lambda: now)

    def _status(self, out: Path) -> dict[str, Any]:
        return json.loads((out / "run_status.json").read_text(encoding="utf-8"))

    def test_outcome_and_exit_code_per_failure_kind(self) -> None:
        def status(code: int) -> httpx.MockTransport:
            return httpx.MockTransport(lambda r: httpx.Response(code, request=r))

        def refused(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down", request=request)

        def only_first_refused(request: httpx.Request) -> httpx.Response:
            if "sos70" in request.url.host:
                raise httpx.ConnectError("down", request=request)
            return httpx.Response(404, request=request)

        cases: list[tuple[str, int, dict[str, Any]]] = [
            ("processed", 0, {"return_value": {}}),
            ("unchanged", 0, {"return_value": None}),
            ("source_stale", 3, {"side_effect": StaleSourceError("old")}),
            ("layout_error", 1, {"side_effect": LayoutError("size")}),
            ("webhook_error", 1, {"side_effect": WebhookError("HTTP 500")}),
            ("error", 1, {"side_effect": RuntimeError("boom")}),
            ("error", 1, {"side_effect": main_module.JobTimeout("alarm")}),
            ("fetch_rejected", 1, {"transport": status(503)}),
            ("fetch_unreachable", 1, {"transport": httpx.MockTransport(refused)}),
            ("fetch_rejected", 1, {"transport": httpx.MockTransport(only_first_refused)}),
            ("fetch_rejected", 1, {"transport": status(200)}),  # empty body: the source answered
        ]
        for outcome, code, kwargs in cases:
            with self.subTest(outcome=outcome, kwargs=list(kwargs)), tempfile.TemporaryDirectory() as tmp_dir:
                out = Path(tmp_dir)
                transport = kwargs.pop("transport", None)
                self.assertEqual(self._main(out, self.T0, transport, **kwargs), code)
                self.assertEqual(self._status(out)["outcome"], outcome)

    def test_download_deadline_counts_as_not_reached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch(
            "fetcher.SpectrogramFetcher._download_url", side_effect=DownloadTimeoutError("slow")
        ):
            self.assertEqual(self._main(Path(tmp_dir), self.T0, httpx.MockTransport(lambda r: httpx.Response(200))), 1)
            self.assertEqual(self._status(Path(tmp_dir))["outcome"], "fetch_unreachable")

    def test_real_run_records_processed_with_fixed_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out = Path(tmp_dir)
            img = _today_image(out)
            with mock.patch.dict(os.environ, {"INGEST_WEBHOOK_URL": ""}):
                self.assertEqual(main(["--input-image", str(img), "--output-dir", str(out)], now_fn=lambda: self.T0), 0)
            self.assertEqual(
                self._status(out),
                {
                    "schema_version": "1",
                    "source": "tomsk",
                    "finished_at_utc": "2026-12-08T10:00:00Z",
                    "outcome": "processed",
                    "outcome_since_utc": "2026-12-08T10:00:00Z",
                    "previous_outcome": None,
                },
            )

    def test_outcome_since_kept_while_outcome_repeats_and_reset_on_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out = Path(tmp_dir)
            self._main(out, self.T0, side_effect=StaleSourceError("old"))
            self._main(out, self.T0 + timedelta(minutes=15), side_effect=StaleSourceError("old"))
            status = self._status(out)
            self.assertEqual(status["finished_at_utc"], "2026-12-08T10:15:00Z")
            self.assertEqual(status["outcome_since_utc"], "2026-12-08T10:00:00Z")
            self.assertIsNone(status["previous_outcome"])

            self._main(out, self.T0 + timedelta(minutes=30), return_value={})
            status = self._status(out)
            self.assertEqual(status["outcome"], "processed")
            self.assertEqual(status["previous_outcome"], "source_stale")
            self.assertEqual(status["outcome_since_utc"], "2026-12-08T10:30:00Z")

            # A repeat after a change keeps the earlier previous_outcome
            self._main(out, self.T0 + timedelta(minutes=45), return_value={})
            status = self._status(out)
            self.assertEqual(status["previous_outcome"], "source_stale")
            self.assertEqual(status["outcome_since_utc"], "2026-12-08T10:30:00Z")

    def test_unreadable_previous_file_starts_from_scratch(self) -> None:
        bad_files = [b"{not json", b"[]", b'{"outcome": "weird", "outcome_since_utc": "2026-12-01T00:00:00Z"}',
                     b'{"outcome": "processed", "outcome_since_utc": "yesterday"}',
                     b'{"outcome": "processed", "outcome_since_utc": 123}',
                     b'{"outcome": "processed", "outcome_since_utc": null}',
                     b'{"outcome": ["x"], "outcome_since_utc": "2026-12-01T00:00:00Z"}',
                     b"[" * 100_000,  # RecursionError in the JSON parser
                     b'{"outcome": "processed", "outcome_since_utc": "2026-12-01T00:00:00Z", "pad": "' + b"x" * 5000 + b'"}']
        for raw in bad_files:
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as tmp_dir:
                out = Path(tmp_dir)
                (out / "run_status.json").write_bytes(raw)
                self.assertEqual(self._main(out, self.T0, return_value={}), 0)
                status = self._status(out)
                self.assertEqual(status["outcome_since_utc"], "2026-12-08T10:00:00Z")
                self.assertIsNone(status["previous_outcome"])

    def test_special_previous_files_are_refused_without_opening(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out = Path(tmp_dir)
            target = out / "elsewhere.json"
            target.write_text('{"outcome": "error", "outcome_since_utc": "2026-12-01T00:00:00Z"}')
            (out / "run_status.json").symlink_to(target)
            self.assertEqual(self._main(out, self.T0, return_value={}), 0)
            self.assertFalse((out / "run_status.json").is_symlink())
            self.assertEqual(self._status(out)["previous_outcome"], None)
            self.assertIn("2026-12-01", target.read_text())  # the link target was not written through

            (out / "run_status.json").unlink()
            os.mkfifo(out / "run_status.json")  # opening it would block forever
            self.assertEqual(self._main(out, self.T0, return_value={}), 0)

    def test_previous_fields_are_validated_and_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out = Path(tmp_dir)
            (out / "run_status.json").write_text(
                '{"outcome": "processed", "outcome_since_utc": "2026-12-01T05:00:00+05:00", "previous_outcome": "bogus"}'
            )
            self._main(out, self.T0, return_value={})
            status = self._status(out)
            self.assertEqual(status["outcome_since_utc"], "2026-12-01T00:00:00Z")
            self.assertIsNone(status["previous_outcome"])

    def test_write_failure_never_changes_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch(
            "main.write_json_atomic", side_effect=OSError("disk full")
        ):
            self.assertEqual(self._main(Path(tmp_dir), self.T0, return_value={}), 0)
            self.assertEqual(self._main(Path(tmp_dir), self.T0, side_effect=StaleSourceError("old")), 3)
            self.assertFalse((Path(tmp_dir) / "run_status.json").exists())


if __name__ == "__main__":
    unittest.main()
