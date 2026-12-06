"""Synthetic spectrogram generator reproducing a station profile's full layout for unit tests.

The image carries the white frame, colorbar, date labels (drawn with the profile glyphs),
the overlay logo area and a black "future" area after the last drawn column, so the
layout validation, date reading and image-anchored time axis run exactly as in production.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from io import BytesIO
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from calibrator import INTENSITY_MAX, PALETTE_LEVELS
from extractor import DEFAULT_PROFILE_PATH, StationProfile, load_profile

PROFILE: StationProfile = load_profile(DEFAULT_PROFILE_PATH)

# Multi-stop gradient (intensity 0 -> 1000): black -> navy -> cyan -> green -> yellow -> red -> white
DEFAULT_COLOR_STOPS: tuple[tuple[int, tuple[int, int, int]], ...] = (
    (0, (0, 0, 30)),
    (100, (12, 24, 120)),
    (200, (0, 150, 215)),
    (450, (40, 205, 85)),
    (700, (245, 225, 35)),
    (900, (235, 60, 25)),
    (1000, (252, 248, 242)),
)

DEFAULT_HARMONICS: dict[float, int] = {7.83: 820, 14.3: 640, 20.8: 490, 27.3: 360, 33.8: 250}


def build_synthetic_palette(
    stops: Sequence[tuple[int, tuple[int, int, int]]] = DEFAULT_COLOR_STOPS,
) -> NDArray[np.uint8]:
    """Build a (1001, 3) uint8 RGB lookup table from intensity color stops."""
    levels = np.array([s[0] for s in stops], dtype=np.float32)
    colors = np.array([s[1] for s in stops], dtype=np.float32)
    dst = np.arange(PALETTE_LEVELS, dtype=np.float32)

    lut = np.empty((PALETTE_LEVELS, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.clip(np.rint(np.interp(dst, levels, colors[:, ch])), 0, 255).astype(np.uint8)
    return lut


def plot_column(profile: StationProfile, day1: date, local_time: datetime) -> int:
    """Plot-relative column holding a naive station-local time on a canvas starting at day1."""
    day_index = (local_time.date() - day1).days
    minutes = local_time.hour * 60 + local_time.minute
    return day_index * profile.day_width_px + minutes // profile.minutes_per_px


def data_end_for(profile: StationProfile, day1: date, last_local: datetime) -> int:
    """Exclusive drawn-data end so that the extractor's last timestamp is `last_local`."""
    return plot_column(profile, day1, last_local) + profile.trailing_partial_px + 1


def _draw_label(canvas: NDArray[np.uint8], profile: StationProfile, text: str, center_x: int) -> None:
    glyphs = [np.array([[c == "#" for c in row] for row in profile.glyphs[ch]]) for ch in text]
    width = sum(g.shape[1] for g in glyphs) + len(glyphs) - 1
    x = center_x - width // 2
    top = profile.date_label_bbox[1]
    for glyph in glyphs:
        h, w = glyph.shape
        canvas[top : top + h, x : x + w][glyph] = 255
        x += w + 1


def generate_synthetic_spectrogram(
    profile: StationProfile = PROFILE,
    day1: date = date(2026, 12, 3),
    data_end_col: int | None = None,
    color_stops: Sequence[tuple[int, tuple[int, int, int]]] = DEFAULT_COLOR_STOPS,
    background_intensity: int = 120,
    harmonic_amplitudes: dict[float, int] | None = None,
    blackout_col_ranges: Sequence[tuple[int, int]] = (),
    whiteout_patch: tuple[tuple[int, int], tuple[int, int]] | None = None,
    draw_colorbar_border_ticks: bool = True,
    label_dates: Sequence[date] | None = None,
) -> Image.Image:
    """Create a synthetic spectrogram matching the profile layout.

    Args:
        day1: First canvas day (local station date) written in the date labels.
        data_end_col: Exclusive plot column where drawn data stops (black after it); None = whole plot.
        blackout_col_ranges: Plot column intervals [start, end) filled with pure black (station downtime).
        whiteout_patch: ((col0, col1), (row0, row1)) plot area saturated with pure white.
        label_dates: Override the dates written in the labels (to simulate a stale or wrong canvas).
    """
    width, height = profile.reference_size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    lut = build_synthetic_palette(color_stops)
    amplitudes = DEFAULT_HARMONICS if harmonic_amplitudes is None else harmonic_amplitudes

    # 1. Colorbar (top = 1000, bottom = 0) with optional dark border and white edge ticks
    cb_left, cb_top, cb_right, cb_bottom = profile.colorbar_bbox
    cb_levels = np.rint(np.linspace(float(INTENSITY_MAX), 0.0, num=cb_bottom - cb_top)).astype(np.int32)
    cb_rgb = np.repeat(lut[cb_levels][:, np.newaxis, :], cb_right - cb_left, axis=1)
    if draw_colorbar_border_ticks and cb_right - cb_left >= 8:
        cb_rgb[:, 0, :] = (10, 10, 10)
        cb_rgb[:, -1, :] = (10, 10, 10)
        cb_rgb[::20, :2, :] = (255, 255, 255)
        cb_rgb[::20, -2:, :] = (255, 255, 255)
    canvas[cb_top:cb_bottom, cb_left:cb_right, :] = cb_rgb

    # 2. Plot field: row r is freq_min + r * span / plot_h when 0 Hz is at the top
    p_left, p_top, p_right, p_bottom = profile.plot_bbox
    plot_h, plot_w = p_bottom - p_top, p_right - p_left
    span = profile.freq_max_hz - profile.freq_min_hz
    row_freqs = profile.freq_min_hz + np.arange(plot_h, dtype=np.float32) * span / plot_h
    if not profile.zero_hz_at_top:
        row_freqs = row_freqs[::-1]
    column = np.full(plot_h, float(background_intensity), dtype=np.float32)
    for center_hz, peak in amplitudes.items():
        ridge = float(peak - background_intensity) * np.exp(-0.5 * ((row_freqs - center_hz) / 0.35) ** 2)
        column = np.maximum(column, background_intensity + ridge)
    levels = np.clip(np.rint(column), 0, INTENSITY_MAX).astype(np.int32)
    plot_rgb = np.repeat(lut[levels][:, np.newaxis, :], plot_w, axis=1)

    for c0, c1 in blackout_col_ranges:
        plot_rgb[:, c0:c1, :] = 0
    if whiteout_patch is not None:
        (c0, c1), (r0, r1) = whiteout_patch
        plot_rgb[r0:r1, c0:c1, :] = 255
    if data_end_col is not None:
        plot_rgb[:, data_end_col:, :] = 0
    canvas[p_top:p_bottom, p_left:p_right, :] = plot_rgb

    # 3. Frame lines, date labels and the white overlay logo
    for left, top, right, bottom in profile.frame_lines:
        canvas[top:bottom, left:right, :] = 255
    dates = label_dates or [day1 + timedelta(days=i) for i in range(profile.days)]
    for i, label_date in enumerate(dates):
        center = p_left + i * profile.day_width_px + profile.day_width_px // 2
        _draw_label(canvas, profile, f"{label_date.day}.{label_date.month}.{label_date.year}", center)
    for left, top, right, bottom in profile.ignore_rects:
        canvas[top:bottom, left:right, :] = 255

    return Image.fromarray(canvas)


def image_to_png_bytes(image: Image.Image) -> bytes:
    """Encode a PIL Image as lossless PNG bytes."""
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
