"""Unit tests covering calibration, UTC conversion, DATA_CONTRACT adherence, fetcher, and atomic output."""

from __future__ import annotations

import json
import stat
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from calibrator import ColorbarCalibrator
from extractor import (
    CUMIANA_PROFILE,
    SCHEMA_VERSION,
    TOMSK_PROFILE,
    SpectrogramExtractor,
    tomsk_to_utc,
    validate_dataset_contract,
)
from fetcher import FetchError, SpectrogramFetcher, StationFetchConfig
from main import build_incremental_slice, main, run_pipeline, write_json_atomic
from tests.synthetic_spectrogram import (
    build_synthetic_palette,
    generate_synthetic_spectrogram,
    image_to_png_bytes,
)


class SchumannCoreTestSuite(unittest.TestCase):
    """Comprehensive verification of schumann-core extraction engine."""

    def test_dynamic_colorbar_calibration_cielab_and_rgb(self) -> None:
        """Calibrator recovers [0..1000] scale dynamically from standard and custom colorbars."""
        img = generate_synthetic_spectrogram(draw_colorbar_border_ticks=True)
        lut = build_synthetic_palette()
        sample_levels = [0, 120, 250, 490, 640, 820, 1000]
        sample_pixels = np.array([[lut[level] for level in sample_levels]], dtype=np.uint8)

        for space in ("cielab", "rgb"):
            calibrator = ColorbarCalibrator(color_space=space)
            calibration = calibrator.calibrate_from_image(img, TOMSK_PROFILE.colorbar_bbox)
            mapped = calibrator.map_pixels(sample_pixels, calibration)[0]
            for expected, actual in zip(sample_levels, mapped, strict=True):
                self.assertAlmostEqual(
                    int(actual),
                    expected,
                    delta=6,
                    msg=f"Mismatch in {space} space: expected {expected}, got {actual}",
                )

        # Verify completely non-standard palette (purple -> teal -> gold) without hardcoded tables
        custom_stops = (
            (0, (35, 10, 65)),
            (500, (20, 145, 140)),
            (1000, (250, 215, 45)),
        )
        custom_img = generate_synthetic_spectrogram(color_stops=custom_stops)
        custom_lut = build_synthetic_palette(custom_stops)
        calibrator = ColorbarCalibrator(color_space="cielab")
        cal = calibrator.calibrate_from_image(custom_img, TOMSK_PROFILE.colorbar_bbox)
        probe = np.array([[custom_lut[0], custom_lut[500], custom_lut[1000]]], dtype=np.uint8)
        recovered = calibrator.map_pixels(probe, cal)[0].tolist()
        self.assertAlmostEqual(recovered[0], 0, delta=5)
        self.assertAlmostEqual(recovered[1], 500, delta=6)
        self.assertAlmostEqual(recovered[2], 1000, delta=5)

    def test_tomsk_utc_plus_7_conversion_and_day_rollover(self) -> None:
        """Tomsk timestamps (UTC+7) convert strictly to ISO-8601 UTC ('Z') including day rollovers."""
        # Exact DATA_CONTRACT.md example: 20:15 in Tomsk (UTC+7) == 13:15Z in UTC
        tomsk_evening = datetime(2026, 12, 5, 20, 15, 0)
        converted = tomsk_to_utc(tomsk_evening)
        self.assertEqual(converted, datetime(2026, 12, 5, 13, 15, 0, tzinfo=timezone.utc))

        # Early-morning Tomsk timestamp crosses backward into previous UTC calendar day
        tomsk_early = datetime(2026, 12, 5, 3, 10, 0)
        converted_rollover = tomsk_to_utc(tomsk_early)
        self.assertEqual(converted_rollover, datetime(2026, 12, 4, 20, 10, 0, tzinfo=timezone.utc))

        # Verify full 24h axis extracted from Tomsk synthetic spectrogram
        img = generate_synthetic_spectrogram(profile=TOMSK_PROFILE)
        extractor = SpectrogramExtractor()
        dataset = extractor.extract(
            img,
            profile=TOMSK_PROFILE,
            station_end_time=tomsk_evening,
            generated_at_utc=datetime(2026, 12, 5, 13, 15, 0, tzinfo=timezone.utc),
        )

        self.assertEqual(dataset["source"], "tomsk")
        self.assertEqual(dataset["station_timezone_original"], "UTC+7")
        self.assertEqual(dataset["generated_at_utc"], "2026-12-05T13:15:00Z")
        self.assertEqual(dataset["timestamps_utc"][0], "2026-12-04T13:15:00Z")
        self.assertEqual(dataset["timestamps_utc"][1], "2026-12-04T13:20:00Z")
        self.assertEqual(dataset["timestamps_utc"][-1], "2026-12-05T13:15:00Z")
        self.assertEqual(len(dataset["timestamps_utc"]), 289)

    def test_data_contract_and_harmonic_extraction_accuracy(self) -> None:
        """Extracted dataset adheres strictly to DATA_CONTRACT.md and recovers all 5 Schumann modes."""
        expected_modes = {
            7.83: 820,
            14.3: 640,
            20.8: 490,
            27.3: 360,
            33.8: 250,
        }
        img = generate_synthetic_spectrogram(
            profile=TOMSK_PROFILE,
            background_intensity=120,
            harmonic_amplitudes=expected_modes,
        )
        extractor = SpectrogramExtractor()
        dataset = extractor.extract(
            img,
            profile=TOMSK_PROFILE,
            station_end_time=datetime(2026, 12, 5, 20, 15, 0),
        )

        # Contract structural validation
        validate_dataset_contract(dataset)
        self.assertEqual(dataset["schema_version"], SCHEMA_VERSION)
        self.assertEqual(dataset["frequency_axis_hz"][:4], [0.0, 0.1, 0.2, 0.3])
        self.assertEqual(dataset["frequency_axis_hz"][-1], 40.0)
        self.assertEqual(len(dataset["frequency_axis_hz"]), 401)

        # Verify harmonic peak amplitudes recovered accurately (0 Hz at bottom -> 40 Hz at top)
        for freq_hz, target_amp in expected_modes.items():
            key = str(freq_hz)
            series = dataset["harmonics"][key]
            self.assertEqual(len(series), len(dataset["timestamps_utc"]))
            median_val = float(np.median(series))
            self.assertAlmostEqual(
                median_val,
                target_amp,
                delta=20,
                msg=f"Harmonic {key} Hz expected ~{target_amp}, got {median_val}",
            )

        # Verify quiet frequency bin away from harmonics (e.g., 3.0 Hz -> index 30) stays near 120
        idx_3hz = dataset["frequency_axis_hz"].index(3.0)
        self.assertAlmostEqual(dataset["intensities"][0][idx_3hz], 120, delta=15)

    def test_blackout_and_whiteout_quality_detection(self) -> None:
        """Extractor detects normal ('ok'), partial blackout/whiteout ('degraded'), and outage ('offline')."""
        extractor = SpectrogramExtractor()
        ref_time = datetime(2026, 12, 5, 13, 15, 0, tzinfo=timezone.utc)

        # 1. Healthy spectrogram with minor 2% whiteout burst inside active 24h slice -> status == 'ok'
        healthy_img = generate_synthetic_spectrogram(
            whiteout_patch=((0.70, 0.7333), (0.20, 0.40)),
        )
        ok_ds = extractor.extract(healthy_img, reference_utc=ref_time)
        self.assertEqual(ok_ds["quality"]["status"], "ok")
        self.assertEqual(ok_ds["quality"]["missing_columns"], 0)
        self.assertAlmostEqual(ok_ds["quality"]["saturation_ratio"], 0.02, delta=0.01)

        # 2. Partial station downtime (10% of active 24h window blacked out) -> status == 'degraded'
        degraded_img = generate_synthetic_spectrogram(
            blackout_col_ranges=[(0.70, 0.7333)],
        )
        deg_ds = extractor.extract(degraded_img, reference_utc=ref_time)
        self.assertEqual(deg_ds["quality"]["status"], "degraded")
        self.assertGreater(deg_ds["quality"]["missing_columns"], 20)
        # Blackout columns must have all-zero intensities
        self.assertTrue(any(all(v == 0 for v in col) for col in deg_ds["intensities"]))

        # 3. Severe station outage (60% columns blacked out) -> status == 'offline'
        offline_img = generate_synthetic_spectrogram(
            blackout_col_ranges=[(0.40, 1.00)],
        )
        off_ds = extractor.extract(offline_img, reference_utc=ref_time)
        self.assertEqual(off_ds["quality"]["status"], "offline")

    def test_fetcher_retry_backoff_and_checksum_skip(self) -> None:
        """Fetcher retries transient 503 errors with exponential backoff and detects unchanged SHA-256."""
        png_bytes = image_to_png_bytes(generate_synthetic_spectrogram())
        attempts = 0
        recorded_sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                return httpx.Response(503, content=b"Service Unavailable", request=request)
            return httpx.Response(200, content=png_bytes, request=request)

        fetcher = SpectrogramFetcher(
            max_retries=3,
            backoff_base_seconds=1.0,
            sleep_fn=recorded_sleeps.append,
            transport=httpx.MockTransport(handler),
        )
        cfg = StationFetchConfig(source="tomsk", urls=("https://example.test/shm.png",))

        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            state_path = base / ".schumann_state.json"
            output_path = base / "latest_24h.json"

            result = fetcher.fetch_station(cfg, state_path=state_path, output_path=output_path)
            self.assertEqual(attempts, 3)
            self.assertEqual(recorded_sleeps, [1.0, 2.0])
            self.assertFalse(result.unchanged)

            # Persist state and output file; next fetch with identical image marks unchanged=True
            write_json_atomic(state_path, {"source": "tomsk", "sha256": result.sha256})
            write_json_atomic(output_path, {"placeholder": True})

            second = fetcher.fetch_station(cfg, state_path=state_path, output_path=output_path)
            self.assertTrue(second.unchanged)

            # If latest_24h.json is missing, unchanged must be False so output gets regenerated
            output_path.unlink()
            third = fetcher.fetch_station(cfg, state_path=state_path, output_path=output_path)
            self.assertFalse(third.unchanged)

    def test_pipeline_atomic_write_offline_fallback_and_webhook(self) -> None:
        """Full pipeline writes atomically (0644, no .tmp leftovers), falls back to Cumiana, and POSTs slices."""
        tomsk_offline_bytes = image_to_png_bytes(
            generate_synthetic_spectrogram(
                profile=TOMSK_PROFILE,
                blackout_col_ranges=[(0.0, 1.0)],
            )
        )
        cumiana_healthy_bytes = image_to_png_bytes(
            generate_synthetic_spectrogram(profile=CUMIANA_PROFILE)
        )
        webhook_payloads: list[dict[str, Any]] = []

        def upstream_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "tomsk.example" in url:
                return httpx.Response(200, content=tomsk_offline_bytes, request=request)
            if "cumiana.example" in url:
                return httpx.Response(200, content=cumiana_healthy_bytes, request=request)
            return httpx.Response(404, request=request)

        def webhook_handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers.get("Authorization"), "Bearer test-token")
            body = json.loads(request.content.decode("utf-8"))
            validate_dataset_contract(body)
            webhook_payloads.append(body)
            return httpx.Response(200, json={"ingested": len(body["timestamps_utc"])}, request=request)

        fetcher = SpectrogramFetcher(
            sleep_fn=lambda _: None,
            transport=httpx.MockTransport(upstream_handler),
        )
        primary_cfg = StationFetchConfig(source="tomsk", urls=("https://tomsk.example/shm.png",))
        fallback_cfg = StationFetchConfig(source="cumiana", urls=("https://cumiana.example/shm.png",))

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            t1 = datetime(2026, 12, 5, 13, 15, 0, tzinfo=timezone.utc)

            dataset = run_pipeline(
                output_dir=out_dir,
                fetcher=fetcher,
                primary_fetch_config=primary_cfg,
                fallback_fetch_config=fallback_cfg,
                webhook_url="https://ingest.example/webhook",
                webhook_token="test-token",
                webhook_transport=httpx.MockTransport(webhook_handler),
                sleep_fn=lambda _: None,
                reference_utc=t1,
            )

            self.assertIsNotNone(dataset)
            assert dataset is not None
            # Primary Tomsk was offline -> pipeline automatically fell back to Cumiana
            self.assertEqual(dataset["source"], "cumiana")
            self.assertEqual(dataset["quality"]["status"], "ok")

            output_file = out_dir / "latest_24h.json"
            self.assertTrue(output_file.is_file())
            # Ensure world-readable permissions (0644) for static web servers and zero leftover .tmp files
            file_mode = stat.S_IMODE(output_file.stat().st_mode)
            self.assertEqual(file_mode, 0o644)
            leftover_tmps = list(out_dir.glob("*.tmp"))
            self.assertEqual(leftover_tmps, [])

            # First webhook call delivers full 24h window (289 slices)
            self.assertEqual(len(webhook_payloads), 1)
            self.assertEqual(len(webhook_payloads[0]["timestamps_utc"]), 289)

            # Verify incremental slice helper sends only newly elapsed slices + 2 overlap slices
            t2 = datetime(2026, 12, 5, 13, 30, 0, tzinfo=timezone.utc)  # +15 min = 3 new 5-min slices
            next_ds = SpectrogramExtractor().extract(
                generate_synthetic_spectrogram(profile=CUMIANA_PROFILE),
                profile=CUMIANA_PROFILE,
                reference_utc=t2,
            )
            incremental = build_incremental_slice(
                next_ds,
                last_ingested_timestamp_utc="2026-12-05T13:15:00Z",
                overlap_slices=2,
            )
            self.assertEqual(len(incremental["timestamps_utc"]), 5)  # 3 new + 2 overlap
            self.assertEqual(incremental["timestamps_utc"][-1], "2026-12-05T13:30:00Z")

    def test_fetcher_raises_when_all_stations_unreachable(self) -> None:
        """Fetcher raises FetchError cleanly when both primary and fallback fail."""
        fetcher = SpectrogramFetcher(
            max_retries=2,
            sleep_fn=lambda _: None,
            transport=httpx.MockTransport(lambda req: httpx.Response(502, request=req)),
        )
        with self.assertRaises(FetchError):
            fetcher.fetch_with_fallback(
                primary=StationFetchConfig(source="tomsk", urls=("https://down1.example/a.png",)),
                fallback=StationFetchConfig(source="cumiana", urls=("https://down2.example/b.png",)),
            )

    def test_cli_offline_image_execution(self) -> None:
        """CLI entrypoint processes a local spectrogram image and writes canonical latest_24h.json."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            img_path = base / "synthetic_tomsk.png"
            out_dir = base / "out"
            generate_synthetic_spectrogram(profile=TOMSK_PROFILE).save(img_path, format="PNG")

            exit_code = main(
                [
                    "--input-image",
                    str(img_path),
                    "--source",
                    "tomsk",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(exit_code, 0)
            written = json.loads((out_dir / "latest_24h.json").read_text(encoding="utf-8"))
            validate_dataset_contract(written)
            self.assertEqual(written["source"], "tomsk")
            self.assertEqual(written["station_timezone_original"], "UTC+7")


if __name__ == "__main__":
    unittest.main()


class EdgeColumnTrimTest(unittest.TestCase):
    """The newest, partially drawn observatory column must not become the 'latest' reading."""

    def test_faint_trailing_column_is_trimmed(self) -> None:
        from PIL import Image as PILImage

        img = generate_synthetic_spectrogram(profile=TOMSK_PROFILE)
        ref = datetime(2026, 12, 5, 13, 15, 0, tzinfo=timezone.utc)
        baseline = SpectrogramExtractor().extract(img, profile=TOMSK_PROFILE, reference_utc=ref)

        # Make the last 3 canvas columns of the "today" slice faint, like a half-painted column.
        arr = np.asarray(img).copy()
        left, top, right, bottom = TOMSK_PROFILE.plot_bbox
        station_now = ref.astimezone(timezone(timedelta(hours=7)))
        hours_in_day = station_now.hour + station_now.minute / 60.0
        plot_w = right - left
        end_frac = (48.0 + hours_in_day) / 72.0
        col_end = left + int(round(end_frac * plot_w))
        arr[top:bottom, col_end - 1 : col_end, :] = (6, 8, 40)
        faint = PILImage.fromarray(arr)

        trimmed = SpectrogramExtractor().extract(faint, profile=TOMSK_PROFILE, reference_utc=ref)
        self.assertEqual(len(trimmed["timestamps_utc"]), len(baseline["timestamps_utc"]))
        last_vals = trimmed["harmonics"]["7.83"][-3:]
        self.assertTrue(all(v > 0 for v in last_vals), last_vals)
