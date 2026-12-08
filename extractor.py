"""Image-anchored UTC time mapping, layout validation, harmonic extraction, and quality assessment."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from calibrator import BoundingBox, ColorbarCalibrator, INTENSITY_MAX, INTENSITY_MIN, rgb_to_cielab
from fetcher import MAX_IMAGE_PIXELS, StationSource

SCHEMA_VERSION: str = "1.0.0"
QualityStatus = Literal["ok", "degraded", "offline"]

HARMONIC_MODES: tuple[tuple[str, float], ...] = (
    ("7.83", 7.83),
    ("14.3", 14.3),
    ("20.8", 20.8),
    ("27.3", 27.3),
    ("33.8", 33.8),
)

PROFILES_DIR: Path = Path(__file__).resolve().parent / "profiles"
DEFAULT_PROFILE_PATH: Path = PROFILES_DIR / "tomsk-sos70.toml"

# Data ending this far after the reference clock means the canvas has not rolled over yet.
FUTURE_TOLERANCE = timedelta(minutes=10)
FRAME_WHITE_MIN: int = 200
FRAME_MIN_WHITE_FRACTION: float = 0.9
GLYPH_INK_MIN: int = 128
GLYPH_MAX_MISMATCH: int = 1


class LayoutError(ValueError):
    """The image does not match the declared station layout; nothing may be written."""


class StaleSourceError(ValueError):
    """The image dates do not match the expected canvas (stale mirror or wrong clock)."""


@dataclass(frozen=True, slots=True)
class StationProfile:
    """Declarative geometry and time axis of one upstream spectrogram layout (see profiles/*.toml).

    Time axis model: the canvas holds `days` whole calendar days of `profile.timezone`, each
    `day_width_px` wide, the last one being today (or yesterday before the canvas rolls over),
    and every day has a date label read with `glyphs` / `date_label_format`. Station-specific
    values (zone, days, frequency range/orientation, label position and format) live only in
    the profile. A canvas anchored differently (e.g. a datetime header on a sub-day canvas)
    needs a new anchor mode, not a new constant here.
    """

    source: StationSource
    urls: tuple[str, ...]
    timezone: str
    station_timezone_original: str
    reference_size: tuple[int, int]  # exact (width, height); other sizes are rejected
    plot_bbox: BoundingBox
    colorbar_bbox: BoundingBox
    days: int
    day_width_px: int
    minutes_per_px: int
    date_label_bbox: BoundingBox
    date_label_format: str  # strptime format of each label, e.g. "%d.%m.%Y"
    glyphs: dict[str, tuple[str, ...]]
    frame_lines: tuple[BoundingBox, ...]
    ignore_rects: tuple[BoundingBox, ...] = ()
    max_staleness_minutes: int = 180
    trailing_partial_px: int = 0
    colorbar_trim_px: int = 0
    # A column has no data when >= blackout_column_fraction of its pixels have max channel <= blackout_rgb_max.
    blackout_rgb_max: int = 8
    blackout_column_fraction: float = 0.95
    date_label_gap_px: int = 10  # wider ink gaps start a new label
    palette_bottom_max_lstar: float = 10.0
    palette_top_min_lstar: float = 90.0
    zero_hz_at_top: bool = False
    freq_min_hz: float = 0.0
    freq_max_hz: float = 40.0
    freq_step_hz: float = 0.1
    window_hours: float = 24.0
    harmonic_half_band_hz: float = 0.3


def load_profile(path: Path) -> StationProfile:
    """Load a station profile from TOML; unknown or missing keys raise instead of being guessed."""
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    for key in ("urls", "reference_size", "plot_bbox", "colorbar_bbox", "date_label_bbox"):
        data[key] = tuple(data[key])
    for key in ("frame_lines", "ignore_rects"):
        data[key] = tuple(tuple(rect) for rect in data.get(key, ()))
    data["glyphs"] = {char: tuple(rows) for char, rows in data["glyphs"].items()}
    profile = StationProfile(**data)
    if profile.source not in ("tomsk", "cumiana"):
        raise ValueError(f"Unsupported source in {path}: {profile.source}")
    ZoneInfo(profile.timezone)  # fail fast on an unknown zone name
    if not profile.urls or any(not url.startswith("https://") for url in profile.urls):
        raise ValueError(f"Profile {path} URLs must all be HTTPS: {profile.urls}")
    width, height = profile.reference_size
    if not (0 < width * height <= MAX_IMAGE_PIXELS):
        raise ValueError(f"Profile {path} reference_size {profile.reference_size} out of range")
    boxes = (profile.plot_bbox, profile.colorbar_bbox, profile.date_label_bbox, *profile.frame_lines, *profile.ignore_rects)
    for left, top, right, bottom in boxes:
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Profile {path} box {(left, top, right, bottom)} is outside {profile.reference_size}")
    # A day is 24 h of columns, optionally plus one trailing 24:00 column (dropped on extraction).
    day_minutes = {profile.day_width_px * profile.minutes_per_px, (profile.day_width_px - 1) * profile.minutes_per_px}
    if profile.days < 1 or profile.minutes_per_px < 1 or 24 * 60 not in day_minutes:
        raise ValueError(
            f"Profile {path} time axis is incoherent: {profile.days} day(s) of {profile.day_width_px} px "
            f"at {profile.minutes_per_px} min/px"
        )
    return profile


def format_utc_iso8601(dt: datetime) -> str:
    """Format a datetime as a canonical ISO-8601 UTC string ending with 'Z'."""
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return utc_dt.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ignore_mask(profile: StationProfile) -> NDArray[np.bool_]:
    width, height = profile.reference_size
    mask = np.zeros((height, width), dtype=bool)
    for left, top, right, bottom in profile.ignore_rects:
        mask[top:bottom, left:right] = True
    return mask


def validate_layout(rgb: NDArray[np.uint8], profile: StationProfile) -> None:
    """Fail loudly unless size and white frame lines match the profile exactly (no rescaling)."""
    height, width = rgb.shape[:2]
    if (width, height) != tuple(profile.reference_size):
        raise LayoutError(f"Image size {(width, height)} != declared {tuple(profile.reference_size)}")
    mask = _ignore_mask(profile)
    white = rgb.min(axis=-1) >= FRAME_WHITE_MIN
    for left, top, right, bottom in profile.frame_lines:
        keep = ~mask[top:bottom, left:right]
        fraction = float(white[top:bottom, left:right][keep].mean()) if keep.any() else 0.0
        if fraction < FRAME_MIN_WHITE_FRACTION:
            raise LayoutError(
                f"Frame line {(left, top, right, bottom)} is only {fraction:.0%} white; layout changed"
            )


def read_date_labels(rgb: NDArray[np.uint8], profile: StationProfile) -> list[date]:
    """Read the per-day date labels by pixel-font template matching and the profile's format."""
    left, top, right, bottom = profile.date_label_bbox
    ink = rgb[top:bottom, left:right].mean(axis=-1) >= GLYPH_INK_MIN
    edges = np.diff(np.concatenate(([0], ink.any(axis=0).astype(np.int8), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    templates = {char: np.array([[c == "#" for c in row] for row in rows]) for char, rows in profile.glyphs.items()}

    labels: list[str] = []
    previous_end: int | None = None
    for start, end in zip(starts, ends, strict=True):
        glyph = ink[:, start:end]
        best_char, best_cost, tie = "", GLYPH_MAX_MISMATCH + 1, False
        for char, template in templates.items():
            if template.shape != glyph.shape:
                continue
            cost = int(np.count_nonzero(template != glyph))
            if cost < best_cost:
                best_char, best_cost, tie = char, cost, False
            elif cost == best_cost:
                tie = True
        if not best_char or tie:
            raise LayoutError(f"Unrecognised date label glyph at x={left + int(start)}")
        if previous_end is None or start - previous_end > profile.date_label_gap_px:
            labels.append("")
        labels[-1] += best_char
        previous_end = int(end)

    if len(labels) != profile.days:
        raise LayoutError(f"Expected {profile.days} date labels, read {labels}")
    try:
        return [datetime.strptime(label, profile.date_label_format).date() for label in labels]
    except ValueError as exc:
        raise LayoutError(f"Unparseable date labels {labels}: {exc}") from exc


def validate_palette(calibration_rgb: NDArray[np.float32], profile: StationProfile) -> None:
    """The legend ends must have the lightness declared in the profile (dark bottom, light top)."""
    l_bottom, l_top = rgb_to_cielab(calibration_rgb[[0, -1]])[:, 0]
    if not (l_bottom < profile.palette_bottom_max_lstar and l_top > profile.palette_top_min_lstar):
        raise LayoutError(
            f"Colorbar ends L*=({l_bottom:.1f}, {l_top:.1f}) do not match the profile "
            f"(< {profile.palette_bottom_max_lstar}, > {profile.palette_top_min_lstar})"
        )


class SpectrogramExtractor:
    """Extracts calibrated, UTC-normalized Schumann Resonance datasets from spectrogram images."""

    def __init__(
        self,
        calibrator: ColorbarCalibrator | None = None,
        whiteout_rgb_min: int = 248,
        saturation_intensity_threshold: int = 995,
        degraded_saturation_threshold: float = 0.25,
        offline_saturation_threshold: float = 0.85,
        offline_missing_ratio: float = 0.50,
    ) -> None:
        self.calibrator = calibrator or ColorbarCalibrator(color_space="cielab")
        self.whiteout_rgb_min = whiteout_rgb_min
        self.saturation_intensity_threshold = saturation_intensity_threshold
        self.degraded_saturation_threshold = degraded_saturation_threshold
        self.offline_saturation_threshold = offline_saturation_threshold
        self.offline_missing_ratio = offline_missing_ratio

    def extract(
        self,
        image: Image.Image,
        profile: StationProfile,
        reference_utc: datetime | None = None,
        generated_at_utc: datetime | None = None,
        extract_full_canvas: bool = False,
    ) -> dict[str, Any]:
        """Validate the layout, anchor every column to an absolute time, and extract the dataset.

        Raises LayoutError / StaleSourceError instead of guessing. Data older than
        profile.max_staleness_minutes yields quality.status == "offline".
        """
        rgb_img = image.convert("RGB")
        rgb = np.asarray(rgb_img, dtype=np.uint8)
        validate_layout(rgb, profile)

        cb_left, cb_top, cb_right, cb_bottom = profile.colorbar_bbox
        trim = profile.colorbar_trim_px
        calibration = self.calibrator.calibrate_from_image(
            rgb_img, (cb_left, cb_top + trim, cb_right, cb_bottom - trim)
        )
        validate_palette(calibration.palette_rgb, profile)

        left, top, right, bottom = profile.plot_bbox
        plot_rgb = rgb[top:bottom, left:right]
        plot_masked = _ignore_mask(profile)[top:bottom, left:right]
        plot_h, plot_w, _ = plot_rgb.shape

        # 1. Columns: day index and minute of day; the 24:00 column duplicates the next 00:00.
        cols = np.arange(plot_w)
        col_day = cols // profile.day_width_px
        col_minute = (cols % profile.day_width_px) * profile.minutes_per_px
        valid_col = (col_minute < 24 * 60) & (col_day < profile.days)

        # 2. Data presence per column, ignoring overlays such as the station logo.
        unmasked = (~plot_masked).sum(axis=0)
        black = (plot_rgb.max(axis=-1) <= profile.blackout_rgb_max) & ~plot_masked
        black_fraction = black.sum(axis=0) / np.maximum(unmasked, 1)
        has_data = (black_fraction < profile.blackout_column_fraction) & valid_col & (unmasked > 0)
        data_cols = np.flatnonzero(has_data)
        if data_cols.size <= profile.trailing_partial_px:
            raise StaleSourceError("No data columns found in the spectrogram")
        # The newest columns are partially drawn / JPEG-blurred into the black future area.
        end_col = int(data_cols[-1 - profile.trailing_partial_px]) if profile.trailing_partial_px else int(data_cols[-1])

        # 3. Anchor the axis on the image: day 1 is today-(days-1) in the station zone,
        # or one day earlier when the canvas has not rolled over yet; labels must agree.
        tz = ZoneInfo(profile.timezone)
        now_utc = reference_utc or datetime.now(timezone.utc)
        local_today = now_utc.astimezone(tz).date()
        today_day1 = local_today - timedelta(days=profile.days - 1)

        def col_time(day_one: date, col: int) -> datetime:
            midnight = datetime.combine(day_one, time(0), tzinfo=tz)
            return midnight + timedelta(days=int(col_day[col]), minutes=int(col_minute[col]))

        not_rolled_over = col_time(today_day1, end_col) > now_utc + FUTURE_TOLERANCE
        day1 = today_day1 - timedelta(days=1) if not_rolled_over else today_day1
        labels = read_date_labels(rgb, profile)
        if labels != [day1 + timedelta(days=i) for i in range(profile.days)]:

            def span(first: date) -> str:
                return f"{first.isoformat()}..{(first + timedelta(days=profile.days - 1)).isoformat()}"

            raise StaleSourceError(
                f"Image date labels {span(labels[0])} do not match today's canvas {span(today_day1)}"
                f"{' (or ' + span(day1) + ' before rollover, as the data end implies)' if not_rolled_over else ''}"
                f" at {format_utc_iso8601(now_utc)}"
            )

        col_utc = [col_time(day1, c).astimezone(timezone.utc) if valid_col[c] else None for c in range(plot_w)]
        end_utc = col_time(day1, end_col).astimezone(timezone.utc)
        stale = now_utc - end_utc > timedelta(minutes=profile.max_staleness_minutes)

        # 4. Window columns (oldest -> newest), up to the data end.
        window_start = None if extract_full_canvas else end_utc - timedelta(hours=profile.window_hours)
        window_cols = np.array(
            [
                c
                for c in range(end_col + 1)
                if col_utc[c] is not None and (window_start is None or col_utc[c] >= window_start)
            ],
            dtype=np.intp,
        )
        data_window_cols = window_cols[has_data[window_cols]]
        missing_columns = int(window_cols.size - data_window_cols.size)

        # 5. Map pixels to calibrated intensities; masked overlay cells are null in the output (no data).
        sub_rgb = plot_rgb[:, data_window_cols, :]
        sub_masked = plot_masked[:, data_window_cols]
        intensities = self.calibrator.map_pixels(sub_rgb, calibration).astype(np.int16)
        whiteout = (sub_rgb.min(axis=-1) >= self.whiteout_rgb_min) & ~sub_masked
        intensities[whiteout] = INTENSITY_MAX
        intensities[sub_masked] = INTENSITY_MIN

        # 6. Frequency bins (contract: freq_min -> freq_max) to image rows.
        num_freq_bins = int(round((profile.freq_max_hz - profile.freq_min_hz) / profile.freq_step_hz)) + 1
        freq_axis = np.linspace(profile.freq_min_hz, profile.freq_max_hz, num=num_freq_bins)
        frac = (freq_axis - profile.freq_min_hz) / (profile.freq_max_hz - profile.freq_min_hz)
        if not profile.zero_hz_at_top:
            frac = 1.0 - frac
        rows = np.clip(np.rint(frac * plot_h).astype(np.int32), 0, plot_h - 1)

        grid = intensities[rows, :].T  # (time, freq)
        grid_masked = sub_masked[rows, :].T
        out_grid = grid.astype(object)  # python ints, as the contract requires
        out_grid[grid_masked] = None
        saturated = ((whiteout[rows, :].T) | (grid >= self.saturation_intensity_threshold)) & ~sub_masked[rows, :].T
        unmasked_cells = ~sub_masked[rows, :].T
        saturation_ratio = (
            round(float(saturated.sum() / unmasked_cells.sum()), 4) if unmasked_cells.any() else 0.0
        )

        status = self._classify_quality(
            total_columns=int(window_cols.size),
            missing_columns=missing_columns,
            saturation_ratio=saturation_ratio,
            stale=stale,
        )

        harmonics: dict[str, list[int | None]] = {}
        for mode_label, center_hz in HARMONIC_MODES:
            band = np.where(np.abs(freq_axis - center_hz) <= profile.harmonic_half_band_hz + 1e-6)[0]
            if band.size == 0:
                band = np.array([int(np.argmin(np.abs(freq_axis - center_hz)))])
            # null only when every cell of the band is under an overlay
            band_max = np.where(grid_masked[:, band], -1, grid[:, band]).max(axis=1)
            harmonics[mode_label] = [None if v < 0 else int(v) for v in band_max]

        dataset: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "source": profile.source,
            "station_timezone_original": profile.station_timezone_original,
            "generated_at_utc": format_utc_iso8601(generated_at_utc or now_utc),
            "frequency_axis_hz": [round(float(f), 2) for f in freq_axis],
            "timestamps_utc": [format_utc_iso8601(col_utc[c]) for c in data_window_cols],  # type: ignore[arg-type]
            "intensities": out_grid.tolist(),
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
        total_columns: int,
        missing_columns: int,
        saturation_ratio: float,
        stale: bool,
    ) -> QualityStatus:
        if stale or total_columns == 0:
            return "offline"
        missing_ratio = missing_columns / float(total_columns)
        if missing_ratio >= self.offline_missing_ratio or saturation_ratio >= self.offline_saturation_threshold:
            return "offline"
        if missing_columns > 0 or saturation_ratio >= self.degraded_saturation_threshold:
            return "degraded"
        return "ok"


def _check_intensity(val: Any) -> None:
    """Contract cell: int 0..1000, or None for a cell under an ignored overlay."""
    if val is None:
        return
    if not isinstance(val, int) or isinstance(val, bool) or not (INTENSITY_MIN <= val <= INTENSITY_MAX):
        raise ValueError(f"Intensity value out of integer bounds [0, 1000]: {val!r}")


def validate_dataset_contract(dataset: dict[str, Any]) -> None:
    """Validate that a generated dictionary strictly conforms to the payload format documented in the README."""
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
            _check_intensity(val)

    expected_harmonics = {label for label, _ in HARMONIC_MODES}
    harmonics = dataset["harmonics"]
    if not isinstance(harmonics, dict) or set(harmonics.keys()) != expected_harmonics:
        raise ValueError(f"harmonics keys must be {sorted(expected_harmonics)}, got {list(harmonics.keys())}")
    for key, series in harmonics.items():
        if len(series) != len(timestamps):
            raise ValueError(f"harmonics['{key}'] length ({len(series)}) != timestamps ({len(timestamps)})")
        for val in series:
            _check_intensity(val)

    quality = dataset["quality"]
    if quality.get("status") not in ("ok", "degraded", "offline"):
        raise ValueError(f"Invalid quality.status: {quality.get('status')}")
    if not isinstance(quality.get("missing_columns"), int) or quality["missing_columns"] < 0:
        raise ValueError("quality.missing_columns must be a non-negative integer")
    sat = quality.get("saturation_ratio")
    if not isinstance(sat, (int, float)) or not (0.0 <= float(sat) <= 1.0):
        raise ValueError(f"quality.saturation_ratio must be in [0.0, 1.0], got {sat}")
