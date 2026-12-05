"""Coordinate & UTC time mapping, harmonic extraction, and quality assessment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from calibrator import BoundingBox, ColorbarCalibrator, INTENSITY_MAX, INTENSITY_MIN
from fetcher import StationSource

SCHEMA_VERSION: str = "1.0.0"
QualityStatus = Literal["ok", "degraded", "offline"]

HARMONIC_MODES: tuple[tuple[str, float], ...] = (
    ("7.83", 7.83),
    ("14.3", 14.3),
    ("20.8", 20.8),
    ("27.3", 27.3),
    ("33.8", 33.8),
)


@dataclass(frozen=True, slots=True)
class StationProfile:
    """Geometric and temporal configuration for an upstream spectrogram layout."""

    source: StationSource
    station_timezone_original: str
    tz_offset_hours: int
    reference_size: tuple[int, int]  # (width, height) in pixels
    plot_bbox: BoundingBox  # (left, top, right, bottom) at reference_size
    colorbar_bbox: BoundingBox  # (left, top, right, bottom) at reference_size
    zero_hz_at_top: bool = False
    freq_min_hz: float = 0.0
    freq_max_hz: float = 40.0
    freq_step_hz: float = 0.1
    window_hours: float = 24.0
    canvas_total_hours: float = 24.0
    time_step_minutes: int = 5
    harmonic_half_band_hz: float = 0.3

    def scaled_bboxes(self, image_size: tuple[int, int]) -> tuple[BoundingBox, BoundingBox]:
        """Scale plot and colorbar bounding boxes proportionally to actual image dimensions."""
        plot = _parse_env_bbox(f"{self.source.upper()}_PLOT_BBOX") or _scale_bbox(
            self.plot_bbox, self.reference_size, image_size
        )
        colorbar = _parse_env_bbox(f"{self.source.upper()}_COLORBAR_BBOX") or _scale_bbox(
            self.colorbar_bbox, self.reference_size, image_size
        )
        return plot, colorbar


def _parse_env_bbox(env_var: str) -> BoundingBox | None:
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return None
    parts = [int(p.strip()) for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"{env_var} must contain 4 comma-separated integers: left,top,right,bottom")
    return parts[0], parts[1], parts[2], parts[3]


def _scale_bbox(
    bbox: BoundingBox,
    ref_size: tuple[int, int],
    actual_size: tuple[int, int],
) -> BoundingBox:
    if actual_size == ref_size:
        return bbox
    ref_w, ref_h = ref_size
    act_w, act_h = actual_size
    sx = act_w / float(ref_w)
    sy = act_h / float(ref_h)
    left = max(0, min(act_w - 2, int(round(bbox[0] * sx))))
    top = max(0, min(act_h - 2, int(round(bbox[1] * sy))))
    right = max(left + 1, min(act_w, int(round(bbox[2] * sx))))
    bottom = max(top + 1, min(act_h, int(round(bbox[3] * sy))))
    return left, top, right, bottom


TOMSK_PROFILE = StationProfile(
    source="tomsk",
    station_timezone_original="UTC+7",
    tz_offset_hours=7,
    reference_size=(1540, 460),
    plot_bbox=(60, 30, 1500, 430),
    colorbar_bbox=(1512, 116, 1528, 422),
    zero_hz_at_top=True,
    window_hours=24.0,
    canvas_total_hours=72.0,
)

CUMIANA_PROFILE = StationProfile(
    source="cumiana",
    station_timezone_original="UTC+0",
    tz_offset_hours=0,
    reference_size=(960, 480),
    plot_bbox=(60, 40, 860, 440),
    colorbar_bbox=(890, 40, 920, 440),
    zero_hz_at_top=False,
)

DEFAULT_PROFILES: dict[StationSource, StationProfile] = {
    "tomsk": TOMSK_PROFILE,
    "cumiana": CUMIANA_PROFILE,
}


def station_time_to_utc(station_dt: datetime, tz_offset_hours: int) -> datetime:
    """Convert a station-local timestamp (or aware datetime) into strict UTC."""
    station_tz = timezone(timedelta(hours=tz_offset_hours))
    if station_dt.tzinfo is None:
        aware_station_dt = station_dt.replace(tzinfo=station_tz)
    else:
        aware_station_dt = station_dt
    return aware_station_dt.astimezone(timezone.utc)


def tomsk_to_utc(tomsk_dt: datetime) -> datetime:
    """Convert a Tomsk station timestamp (UTC+7) immediately into UTC."""
    return station_time_to_utc(tomsk_dt, tz_offset_hours=7)


def floor_station_time(dt: datetime, step_minutes: int) -> datetime:
    """Floor a datetime to the nearest multiple of step_minutes."""
    if step_minutes <= 1:
        return dt.replace(second=0, microsecond=0)
    floored_minute = (dt.minute // step_minutes) * step_minutes
    return dt.replace(minute=floored_minute, second=0, microsecond=0)


def format_utc_iso8601(dt: datetime) -> str:
    """Format a datetime as a canonical ISO-8601 UTC string ending with 'Z'."""
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return utc_dt.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resample_2d_crisp(
    grid: NDArray[np.float32],
    y_coords: NDArray[np.float32],
    x_coords: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Sample a 2D array (H, W) onto (len(x_coords), len(y_coords)) preserving sharp spectral features."""
    height, width = grid.shape
    yi = np.clip(np.rint(y_coords).astype(np.int32), 0, height - 1)
    xi = np.clip(np.rint(x_coords).astype(np.int32), 0, width - 1)
    return grid[np.ix_(yi, xi)].T


class SpectrogramExtractor:
    """Extracts calibrated, UTC-normalized Schumann Resonance datasets from spectrogram images."""

    def __init__(
        self,
        calibrator: ColorbarCalibrator | None = None,
        blackout_rgb_max: int = 8,
        blackout_column_fraction: float = 0.95,
        whiteout_rgb_min: int = 248,
        saturation_intensity_threshold: int = 995,
        degraded_saturation_threshold: float = 0.25,
        offline_saturation_threshold: float = 0.85,
        offline_missing_ratio: float = 0.50,
    ) -> None:
        self.calibrator = calibrator or ColorbarCalibrator(color_space="cielab")
        self.blackout_rgb_max = blackout_rgb_max
        self.blackout_column_fraction = blackout_column_fraction
        self.whiteout_rgb_min = whiteout_rgb_min
        self.saturation_intensity_threshold = saturation_intensity_threshold
        self.degraded_saturation_threshold = degraded_saturation_threshold
        self.offline_saturation_threshold = offline_saturation_threshold
        self.offline_missing_ratio = offline_missing_ratio

    def extract(
        self,
        image: Image.Image,
        profile: StationProfile | None = None,
        station_end_time: datetime | None = None,
        reference_utc: datetime | None = None,
        generated_at_utc: datetime | None = None,
        extract_full_canvas: bool = False,
    ) -> dict[str, Any]:
        """Run full calibration, coordinate/time mapping, harmonic slicing, and quality checks."""
        active_profile = profile or TOMSK_PROFILE
        env_step = int(os.getenv("TIME_STEP_MINUTES", "0") or "0")
        step_minutes = env_step if env_step > 0 else active_profile.time_step_minutes
        rgb_img = image.convert("RGB") if image.mode != "RGB" else image
        plot_bbox, colorbar_bbox = active_profile.scaled_bboxes(rgb_img.size)

        left, top, right, bottom = plot_bbox
        width, height = rgb_img.size
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Invalid plot_bbox {plot_bbox} for image size {(width, height)}")

        # 1. Calibrate palette dynamically from the vertical legend bar
        calibration = self.calibrator.calibrate_from_image(rgb_img, colorbar_bbox)

        # 2. Resolve station end time and convert immediately to UTC
        now_utc = reference_utc or datetime.now(timezone.utc)
        station_tz = timezone(timedelta(hours=active_profile.tz_offset_hours))
        if station_end_time is not None:
            end_utc = station_time_to_utc(station_end_time, active_profile.tz_offset_hours)
            floored_station_dt = end_utc.astimezone(station_tz)
        else:
            local_station_now = now_utc.astimezone(station_tz)
            floored_station_dt = floor_station_time(local_station_now, step_minutes)
            end_utc = station_time_to_utc(floored_station_dt, active_profile.tz_offset_hours)

        gen_utc = generated_at_utc or reference_utc or end_utc

        # 3. Crop Cartesian plot area; slice active 24h (or full rendered multi-day) window
        full_plot_rgb = np.asarray(rgb_img.crop(plot_bbox), dtype=np.uint8)
        if active_profile.zero_hz_at_top:
            full_plot_rgb = full_plot_rgb[::-1, :, :]

        full_h, full_w, _ = full_plot_rgb.shape
        if full_h < 2 or full_w < 2:
            raise ValueError(f"Plot crop too small for extraction: {(full_w, full_h)}")

        effective_window_hours = active_profile.window_hours
        if active_profile.canvas_total_hours > active_profile.window_hours:
            prior_days_hours = active_profile.canvas_total_hours - 24.0
            hours_into_station_day = (
                floored_station_dt.hour
                + (floored_station_dt.minute / 60.0)
                + (floored_station_dt.second / 3600.0)
            )
            end_frac = min(
                1.0,
                (prior_days_hours + hours_into_station_day) / active_profile.canvas_total_hours,
            )
            col_end = max(2, min(full_w, int(round(end_frac * full_w))))

            # Compensate for normal upstream observatory publishing lag (up to 45 minutes)
            max_lag_px = max(1, int(round((0.75 / active_profile.canvas_total_hours) * full_w)))
            probe_start = max(0, col_end - max_lag_px)
            probe_non_black = (
                np.mean(
                    np.max(full_plot_rgb[:, probe_start:col_end, :], axis=-1)
                    <= self.blackout_rgb_max,
                    axis=0,
                )
                < self.blackout_column_fraction
            )
            active_offsets = np.where(probe_non_black)[0]
            if active_offsets.size > 0:
                actual_end = probe_start + int(active_offsets[-1]) + 1
                lag_px = col_end - actual_end
                if lag_px > 0 and station_end_time is None:
                    minutes_per_px = (active_profile.canvas_total_hours * 60.0) / float(full_w)
                    lag_steps = int(round((lag_px * minutes_per_px) / step_minutes))
                    end_utc -= timedelta(minutes=lag_steps * step_minutes)
                col_end = max(2, actual_end)

            if extract_full_canvas:
                col_start = 0
                effective_window_hours = (col_end / float(full_w)) * active_profile.canvas_total_hours
            else:
                window_px = max(
                    2,
                    int(
                        round(
                            (active_profile.window_hours / active_profile.canvas_total_hours)
                            * full_w
                        )
                    ),
                )
                col_start = max(0, col_end - window_px)
            plot_rgb = full_plot_rgb[:, col_start:col_end, :]
        else:
            plot_rgb = full_plot_rgb

        plot_h, plot_w, _ = plot_rgb.shape

        # 4. Detect blackouts (downtime) and full-white saturation on raw pixels
        pixel_max_channel = np.max(plot_rgb, axis=-1)
        pixel_min_channel = np.min(plot_rgb, axis=-1)
        raw_blackout_cols = (
            np.mean(pixel_max_channel <= self.blackout_rgb_max, axis=0)
            >= self.blackout_column_fraction
        )
        raw_whiteout_mask = pixel_min_channel >= self.whiteout_rgb_min

        # 5. Map plot pixels to calibrated [0..1000] intensities
        raw_intensities = self.calibrator.map_pixels(plot_rgb, calibration).astype(np.float32)
        raw_intensities[raw_whiteout_mask] = float(INTENSITY_MAX)
        raw_intensities[:, raw_blackout_cols] = float(INTENSITY_MIN)

        # 5b. Drop trailing, partially drawn edge columns (the observatory is still painting the
        # newest column, which shows only a faint fraction of its real energy).
        trimmed_px = 0
        if active_profile.canvas_total_hours > active_profile.window_hours:
            col_energy = raw_intensities.mean(axis=0)
            for _ in range(3):
                n_cols = raw_intensities.shape[1]
                if n_cols < 20:
                    break
                reference = col_energy[max(0, n_cols - 13) : n_cols - 1]
                reference = reference[reference > 0]
                if reference.size < 4:
                    break
                if col_energy[n_cols - 1] < 0.45 * float(np.median(reference)):
                    raw_intensities = raw_intensities[:, :-1]
                    raw_blackout_cols = raw_blackout_cols[:-1]
                    raw_whiteout_mask = raw_whiteout_mask[:, :-1]
                    col_energy = col_energy[:-1]
                    trimmed_px += 1
                else:
                    break
            if trimmed_px > 0 and station_end_time is None:
                minutes_per_px_trim = (active_profile.canvas_total_hours * 60.0) / float(full_w)
                trim_steps = max(
                    1, int(round((trimmed_px * minutes_per_px_trim) / step_minutes))
                )
                end_utc -= timedelta(minutes=trim_steps * step_minutes)
            plot_w = raw_intensities.shape[1]

        # 6. Build frequency axis (0 Hz at bottom -> 40 Hz at top in canonical contract)
        num_freq_bins = (
            int(
                round(
                    (active_profile.freq_max_hz - active_profile.freq_min_hz)
                    / active_profile.freq_step_hz
                )
            )
            + 1
        )
        freq_axis_arr = np.linspace(
            active_profile.freq_min_hz,
            active_profile.freq_max_hz,
            num=num_freq_bins,
            dtype=np.float64,
        )
        frequency_axis_hz = [round(float(f), 2) for f in freq_axis_arr]

        # Row 0 is freq_max_hz (top), row (plot_h - 1) is freq_min_hz (bottom)
        freq_span = active_profile.freq_max_hz - active_profile.freq_min_hz
        y_coords = (
            (1.0 - ((freq_axis_arr - active_profile.freq_min_hz) / freq_span)) * (plot_h - 1)
        ).astype(np.float32)

        total_minutes = max(step_minutes, int(round(effective_window_hours * 60.0)))
        num_time_steps = (total_minutes // step_minutes) + 1
        start_utc = end_utc - timedelta(minutes=(num_time_steps - 1) * step_minutes)
        step_delta = timedelta(minutes=step_minutes)

        timestamps_utc = [
            format_utc_iso8601(start_utc + (i * step_delta)) for i in range(num_time_steps)
        ]

        x_coords = np.linspace(0.0, float(plot_w - 1), num=num_time_steps, dtype=np.float32)

        # 7. Sample intensities and saturation masks onto (num_time_steps, num_freq_bins) crisply
        resampled_float = _resample_2d_crisp(raw_intensities, y_coords, x_coords)
        intensities_grid = np.clip(
            np.rint(resampled_float), INTENSITY_MIN, INTENSITY_MAX
        ).astype(np.int16)

        nearest_raw_col = np.clip(np.rint(x_coords).astype(np.int32), 0, plot_w - 1)
        sampled_blackout = raw_blackout_cols[nearest_raw_col]
        intensities_grid[sampled_blackout, :] = INTENSITY_MIN

        whiteout_resampled = _resample_2d_crisp(
            raw_whiteout_mask.astype(np.float32), y_coords, x_coords
        )
        saturated_cells = (whiteout_resampled >= 0.5) | (
            intensities_grid >= self.saturation_intensity_threshold
        )

        # 8. Quality assessment
        missing_columns = int(np.sum(sampled_blackout))
        active_mask = ~sampled_blackout
        if np.any(active_mask):
            saturation_ratio = round(float(np.mean(saturated_cells[active_mask, :])), 4)
        else:
            saturation_ratio = 0.0

        status = self._classify_quality(
            sampled_blackout=sampled_blackout,
            missing_columns=missing_columns,
            saturation_ratio=saturation_ratio,
            time_step_minutes=step_minutes,
        )

        # 9. Pre-extract harmonic mode series aligned 1:1 with timestamps_utc
        harmonics: dict[str, list[int]] = {}
        for mode_label, center_hz in HARMONIC_MODES:
            band_indices = np.where(
                np.abs(freq_axis_arr - center_hz) <= active_profile.harmonic_half_band_hz + 1e-6
            )[0]
            if band_indices.size == 0:
                nearest_bin = int(np.argmin(np.abs(freq_axis_arr - center_hz)))
                band_series = intensities_grid[:, nearest_bin]
            else:
                band_series = np.max(intensities_grid[:, band_indices], axis=1)
            harmonics[mode_label] = [int(v) for v in band_series]

        dataset: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "source": active_profile.source,
            "station_timezone_original": active_profile.station_timezone_original,
            "generated_at_utc": format_utc_iso8601(gen_utc),
            "frequency_axis_hz": frequency_axis_hz,
            "timestamps_utc": timestamps_utc,
            "intensities": intensities_grid.tolist(),
            "harmonics": harmonics,
            "quality": {
                "status": status,
                "missing_columns": missing_columns,
                "saturation_ratio": saturation_ratio,
            },
        }
        validate_dataset_contract(dataset)
        return dataset

    def _classify_quality(
        self,
        sampled_blackout: NDArray[np.bool_],
        missing_columns: int,
        saturation_ratio: float,
        time_step_minutes: int,
    ) -> QualityStatus:
        total_columns = int(sampled_blackout.shape[0])
        if total_columns == 0:
            return "offline"

        missing_ratio = missing_columns / float(total_columns)

        # Trailing 2-hour blackout check indicates active station outage
        recent_window = max(2, int(round(120 / max(1, time_step_minutes))))
        trailing_all_blackout = (
            total_columns >= recent_window * 2
            and bool(np.all(sampled_blackout[-recent_window:]))
        )

        if (
            missing_ratio >= self.offline_missing_ratio
            or saturation_ratio >= self.offline_saturation_threshold
            or trailing_all_blackout
        ):
            return "offline"

        if missing_columns > 0 or saturation_ratio >= self.degraded_saturation_threshold:
            return "degraded"

        return "ok"


def validate_dataset_contract(dataset: dict[str, Any]) -> None:
    """Validate that a generated dictionary strictly conforms to DATA_CONTRACT.md."""
    required_keys = {
        "schema_version",
        "source",
        "station_timezone_original",
        "generated_at_utc",
        "frequency_axis_hz",
        "timestamps_utc",
        "intensities",
        "harmonics",
        "quality",
    }
    missing = required_keys - set(dataset.keys())
    if missing:
        raise ValueError(f"Dataset missing required contract keys: {sorted(missing)}")

    if dataset["source"] not in ("tomsk", "cumiana"):
        raise ValueError(f"Invalid source: {dataset['source']}")

    if not isinstance(dataset["generated_at_utc"], str) or not dataset["generated_at_utc"].endswith("Z"):
        raise ValueError(f"generated_at_utc must be UTC ISO-8601 ending with 'Z': {dataset['generated_at_utc']}")

    freqs = dataset["frequency_axis_hz"]
    timestamps = dataset["timestamps_utc"]
    intensities = dataset["intensities"]

    if not isinstance(freqs, list) or len(freqs) < 2:
        raise ValueError("frequency_axis_hz must be a non-empty list of floats")
    if not isinstance(timestamps, list) or len(timestamps) < 1:
        raise ValueError("timestamps_utc must be a non-empty list of UTC ISO-8601 strings")
    if any(not isinstance(ts, str) or not ts.endswith("Z") for ts in timestamps):
        raise ValueError("All timestamps_utc entries must end with 'Z'")

    if not isinstance(intensities, list) or len(intensities) != len(timestamps):
        raise ValueError(
            f"intensities outer length ({len(intensities)}) must equal timestamps_utc length ({len(timestamps)})"
        )

    num_freqs = len(freqs)
    for row_idx, row in enumerate(intensities):
        if len(row) != num_freqs:
            raise ValueError(
                f"intensities[{row_idx}] length ({len(row)}) does not match frequency_axis_hz ({num_freqs})"
            )
        for val in row:
            if not isinstance(val, int) or isinstance(val, bool) or not (INTENSITY_MIN <= val <= INTENSITY_MAX):
                raise ValueError(f"Intensity value out of integer bounds [0, 1000]: {val!r}")

    expected_harmonics = {label for label, _ in HARMONIC_MODES}
    harmonics = dataset["harmonics"]
    if not isinstance(harmonics, dict) or set(harmonics.keys()) != expected_harmonics:
        raise ValueError(f"harmonics keys must be {sorted(expected_harmonics)}, got {list(harmonics.keys())}")
    for key, series in harmonics.items():
        if len(series) != len(timestamps):
            raise ValueError(f"harmonics['{key}'] length ({len(series)}) != timestamps ({len(timestamps)})")

    quality = dataset["quality"]
    if quality.get("status") not in ("ok", "degraded", "offline"):
        raise ValueError(f"Invalid quality.status: {quality.get('status')}")
    if not isinstance(quality.get("missing_columns"), int) or quality["missing_columns"] < 0:
        raise ValueError("quality.missing_columns must be a non-negative integer")
    sat = quality.get("saturation_ratio")
    if not isinstance(sat, (int, float)) or not (0.0 <= float(sat) <= 1.0):
        raise ValueError(f"quality.saturation_ratio must be in [0.0, 1.0], got {sat}")
