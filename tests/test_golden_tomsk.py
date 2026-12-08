"""Regression tests on real Tomsk (SOS70) images.

The images are not redistributed with this repository. Point SCHUMANN_GOLDEN_DIR to a
directory containing:
  - tomsk-sos70.jpg: sos70.ru canvas 4.12.2026-6.12.2026, downloaded 2026-12-06 00:48 UTC
  - tomsk-tsu.jpg:   stale sosrff.tsu.ru mirror canvas 30.08.2025-1.09.2025
Without it these tests are skipped.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import httpx
from PIL import Image

from calibrator import ColorbarCalibrator, rgb_to_cielab
from extractor import (
    LayoutError,
    SpectrogramExtractor,
    StaleSourceError,
    read_date_labels,
    validate_layout,
)
from main import run_pipeline
from tests.synthetic_spectrogram import PROFILE

GOLDEN_DIR = os.getenv("SCHUMANN_GOLDEN_DIR", "")
TOMSK = ZoneInfo("Asia/Tomsk")
DOWNLOADED_AT = datetime(2026, 12, 6, 0, 48, tzinfo=timezone.utc)  # 07:48 Tomsk


def _load(name: str) -> Image.Image:
    with Image.open(Path(GOLDEN_DIR) / name) as img:
        return img.convert("RGB")


@unittest.skipUnless(GOLDEN_DIR, "SCHUMANN_GOLDEN_DIR not set")
class GoldenTomskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sos = _load("tomsk-sos70.jpg")
        cls.tsu = _load("tomsk-tsu.jpg")
        cls.extractor = SpectrogramExtractor()
        cls.day = cls.extractor.extract(cls.sos, PROFILE, reference_utc=DOWNLOADED_AT)
        cls.full = cls.extractor.extract(cls.sos, PROFILE, reference_utc=DOWNLOADED_AT, extract_full_canvas=True)

    def test_01_layout_and_palette_ends(self) -> None:
        validate_layout(np.asarray(self.sos), PROFILE)
        validate_layout(np.asarray(self.tsu), PROFILE)
        left, top, right, bottom = PROFILE.colorbar_bbox
        trim = PROFILE.colorbar_trim_px
        cal = ColorbarCalibrator().calibrate_from_image(self.sos, (left, top + trim, right, bottom - trim))
        l_bottom, l_top = rgb_to_cielab(cal.palette_rgb[[0, -1]])[:, 0]
        self.assertLess(l_bottom, 10.0)
        self.assertGreater(l_top, 90.0)

    def test_02_date_labels(self) -> None:
        self.assertEqual(
            read_date_labels(np.asarray(self.sos), PROFILE),
            [date(2026, 12, 4), date(2026, 12, 5), date(2026, 12, 6)],
        )
        self.assertEqual(
            read_date_labels(np.asarray(self.tsu), PROFILE),
            [date(2025, 8, 30), date(2025, 8, 31), date(2025, 9, 1)],
        )

    def test_03_data_end(self) -> None:
        # Last full data column x=1174 -> 07:36 Tomsk on 6.12 (download at 07:48 Tomsk)
        self.assertEqual(self.day["timestamps_utc"][-1], "2026-12-06T00:36:00Z")
        self.assertEqual(self.full["timestamps_utc"][-1], "2026-12-06T00:36:00Z")
        self.assertEqual(self.full["timestamps_utc"][0], "2026-12-03T17:00:00Z")
        self.assertEqual(self.day["quality"]["status"], "ok")

    def test_04_black_gap_on_day_one_is_absent(self) -> None:
        # Columns x=362..367 (4.12, ~15:06-15:21 Tomsk) are black: missing and omitted
        self.assertEqual(self.full["quality"]["missing_columns"], 6)
        for minute in range(906, 924, 3):
            ts = datetime(2026, 12, 4, tzinfo=TOMSK) + timedelta(minutes=minute)
            self.assertNotIn(ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), self.full["timestamps_utc"])
        self.assertFalse(any(all(v == 0 for v in row) for row in self.full["intensities"]))

    def test_05_logo_is_not_data(self) -> None:
        # The logo sits over the black future area of day 3; it must not move the data end
        self.assertLess(self.full["quality"]["saturation_ratio"], 0.01)
        self.assertEqual(self.day["timestamps_utc"][-1], "2026-12-06T00:36:00Z")

    def test_06_physical_sanity(self) -> None:
        freqs = self.day["frequency_axis_hz"]
        grid = np.array(self.day["intensities"], dtype=float)
        fundamental = np.median(grid[:, freqs.index(7.5) : freqs.index(8.2) + 1])
        calm = np.median(grid[:, freqs.index(10.5) : freqs.index(11.0) + 1])
        self.assertGreater(fundamental, calm)

    def test_07_snapshot(self) -> None:
        medians = {k: float(np.median(v)) for k, v in self.day["harmonics"].items()}
        expected = {"7.83": 328, "14.3": 310, "20.8": 214, "27.3": 147, "33.8": 87}
        for mode, value in expected.items():
            self.assertAlmostEqual(medians[mode], value, delta=15, msg=mode)

    def test_08_stale_mirror_is_rejected(self) -> None:
        for ref in (
            datetime(2026, 12, 6, 1, 30, tzinfo=timezone.utc),
            datetime(2026, 12, 6, 12, 0, tzinfo=TOMSK).astimezone(timezone.utc),
        ):
            with self.assertRaises(StaleSourceError):
                self.extractor.extract(self.tsu, PROFILE, reference_utc=ref)

    def test_09_canvas_not_rolled_over(self) -> None:
        ref = datetime(2026, 12, 7, 0, 5, tzinfo=TOMSK).astimezone(timezone.utc)
        ds = self.extractor.extract(self.sos, PROFILE, reference_utc=ref, extract_full_canvas=True)
        self.assertEqual(ds["timestamps_utc"][0], "2026-12-03T17:00:00Z")
        self.assertEqual(ds["timestamps_utc"][-1], "2026-12-06T00:36:00Z")
        self.assertEqual(ds["quality"]["status"], "offline")  # 16 h old at that time

    def test_10_altered_layout_is_rejected(self) -> None:
        with self.assertRaises(LayoutError):
            self.extractor.extract(self.sos.resize((1500, 450)), PROFILE, reference_utc=DOWNLOADED_AT)
        arr = np.asarray(self.sos)
        shifted = np.zeros_like(arr)
        shifted[:, 5:] = arr[:, :-5]
        with self.assertRaises(LayoutError):
            self.extractor.extract(Image.fromarray(shifted), PROFILE, reference_utc=DOWNLOADED_AT)

    def test_11_two_hour_delay(self) -> None:
        arr = np.asarray(self.sos).copy()
        arr[30:430, 1135:1501] = 0  # blank the last 40 data columns (2 h)
        ds = self.extractor.extract(Image.fromarray(arr), PROFILE, reference_utc=DOWNLOADED_AT)
        self.assertFalse(any(all(v == 0 for v in row) for row in ds["intensities"]))
        self.assertEqual(ds["timestamps_utc"][-1], "2026-12-05T22:33:00Z")  # x=1133 -> 05:33 Tomsk

    def test_12_pipeline_writes_and_ingests_nothing_on_stale_or_altered_image(self) -> None:
        posted: list[httpx.Request] = []
        webhook = httpx.MockTransport(lambda r: posted.append(r) or httpx.Response(200, request=r))
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            resized = out_dir / "resized.png"
            self.sos.resize((1500, 450)).save(resized)
            for image, error in ((Path(GOLDEN_DIR) / "tomsk-tsu.jpg", StaleSourceError), (resized, LayoutError)):
                with self.assertRaises(error):
                    run_pipeline(
                        output_dir=out_dir,
                        profile=PROFILE,
                        webhook_url="https://ingest.example/webhook",
                        webhook_token="t",
                        webhook_transport=webhook,
                        reference_utc=DOWNLOADED_AT,
                        input_image_path=image,
                    )
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["resized.png"])
            self.assertEqual(posted, [])


if __name__ == "__main__":
    unittest.main()
