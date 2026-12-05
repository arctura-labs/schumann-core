"""Synthetic Schumann Resonance spectrogram generator for deterministic unit testing."""

from __future__ import annotations

from io import BytesIO
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from calibrator import INTENSITY_MAX, PALETTE_LEVELS
from extractor import StationProfile, TOMSK_PROFILE

# Multi-stop gradient (intensity 0 -> 1000): navy -> cyan -> green -> yellow -> red -> warm white
DEFAULT_COLOR_STOPS: tuple[tuple[int, tuple[int, int, int]], ...] = (
    (0, (12, 24, 96)),
    (200, (0, 150, 215)),
    (450, (40, 205, 85)),
    (700, (245, 225, 35)),
    (900, (235, 60, 25)),
    (1000, (252, 248, 242)),
)


def build_synthetic_palette(
    stops: Sequence[tuple[int, tuple[int, int, int]]] = DEFAULT_COLOR_STOPS,
) -> NDArray[np.uint8]:
    """Build a (1001, 3) uint8 RGB lookup table from intensity color stops."""
    levels = np.array([s[0] for s in stops], dtype=np.float32)
    colors = np.array([s[1] for s in stops], dtype=np.float32)
    dst = np.arange(PALETTE_LEVELS, dtype=np.float32)

    lut = np.empty((PALETTE_LEVELS, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.clip(np.rint(np.interp(dst, levels, colors[:, ch])), 0, 255).astype(
            np.uint8
        )
    return lut


def generate_synthetic_spectrogram(
    profile: StationProfile = TOMSK_PROFILE,
    color_stops: Sequence[tuple[int, tuple[int, int, int]]] = DEFAULT_COLOR_STOPS,
    background_intensity: int = 120,
    harmonic_amplitudes: dict[float, int] | None = None,
    blackout_col_ranges: Sequence[tuple[float, float]] = (),
    whiteout_patch: tuple[tuple[float, float], tuple[float, float]] | None = None,
    draw_colorbar_border_ticks: bool = True,
) -> Image.Image:
    """Create a synthetic spectrogram PNG matching the given StationProfile geometry.

    Args:
        profile: Station geometry (plot_bbox, colorbar_bbox, reference_size, frequency bounds).
        color_stops: Gradient stops mapping [0..1000] intensities to RGB colors.
        background_intensity: Baseline noise floor intensity in [0..1000].
        harmonic_amplitudes: Mapping of frequency (Hz) -> peak intensity [0..1000].
        blackout_col_ranges: Fractional X intervals [(start_frac, end_frac), ...] filled with pure black.
        whiteout_patch: Optional ((x0_frac, x1_frac), (y0_frac, y1_frac)) saturated with pure white.
        draw_colorbar_border_ticks: Draw dark 1px border & edge ticks on colorbar to test robustness.
    """
    width, height = profile.reference_size
    canvas = np.full((height, width, 3), fill_value=28, dtype=np.uint8)
    lut = build_synthetic_palette(color_stops)

    amplitudes = (
        harmonic_amplitudes
        if harmonic_amplitudes is not None
        else {
            7.83: 820,
            14.3: 640,
            20.8: 490,
            27.3: 360,
            33.8: 250,
        }
    )

    # 1. Render vertical color legend bar (bottom = 0, top = 1000)
    cb_left, cb_top, cb_right, cb_bottom = profile.colorbar_bbox
    cb_h = cb_bottom - cb_top
    cb_w = cb_right - cb_left
    cb_levels_top_to_bottom = np.rint(
        np.linspace(float(INTENSITY_MAX), 0.0, num=cb_h)
    ).astype(np.int32)
    cb_rgb = np.repeat(lut[cb_levels_top_to_bottom][:, np.newaxis, :], cb_w, axis=1)

    if draw_colorbar_border_ticks and cb_w >= 8:
        # Left and right 1px border + tick marks on outer 2px (central 60% remains clean)
        cb_rgb[:, 0, :] = (10, 10, 10)
        cb_rgb[:, -1, :] = (10, 10, 10)
        cb_rgb[::20, :2, :] = (255, 255, 255)
        cb_rgb[::20, -2:, :] = (255, 255, 255)

    canvas[cb_top:cb_bottom, cb_left:cb_right, :] = cb_rgb

    # 2. Build Cartesian plot intensity field (0 Hz at bottom, 40 Hz at top)
    p_left, p_top, p_right, p_bottom = profile.plot_bbox
    plot_h = p_bottom - p_top
    plot_w = p_right - p_left

    # Row 0 = freq_max_hz (top), row plot_h - 1 = freq_min_hz (bottom)
    row_freqs = np.linspace(profile.freq_max_hz, profile.freq_min_hz, num=plot_h, dtype=np.float32)
    col_intensity_profile = np.full(plot_h, float(background_intensity), dtype=np.float32)

    for center_hz, peak_val in amplitudes.items():
        # Smooth Gaussian harmonic ridge (~0.35 Hz sigma)
        ridge = float(peak_val - background_intensity) * np.exp(
            -0.5 * ((row_freqs - center_hz) / 0.35) ** 2
        )
        col_intensity_profile = np.maximum(col_intensity_profile, background_intensity + ridge)

    plot_intensities = np.repeat(
        np.clip(np.rint(col_intensity_profile), 0, INTENSITY_MAX).astype(np.int32)[:, np.newaxis],
        plot_w,
        axis=1,
    )

    if profile.zero_hz_at_top:
        plot_intensities = plot_intensities[::-1, :]

    plot_rgb = lut[plot_intensities]

    # 3. Inject blackout column intervals (pure black station downtime)
    for x0_frac, x1_frac in blackout_col_ranges:
        c0 = max(0, min(plot_w, int(round(x0_frac * plot_w))))
        c1 = max(c0, min(plot_w, int(round(x1_frac * plot_w))))
        plot_rgb[:, c0:c1, :] = (0, 0, 0)

    # 4. Inject whiteout saturation burst (pure white)
    if whiteout_patch is not None:
        (x0_f, x1_f), (y0_f, y1_f) = whiteout_patch
        c0 = max(0, min(plot_w, int(round(x0_f * plot_w))))
        c1 = max(c0, min(plot_w, int(round(x1_f * plot_w))))
        r0 = max(0, min(plot_h, int(round(y0_f * plot_h))))
        r1 = max(r0, min(plot_h, int(round(y1_f * plot_h))))
        plot_rgb[r0:r1, c0:c1, :] = (255, 255, 255)

    canvas[p_top:p_bottom, p_left:p_right, :] = plot_rgb
    return Image.fromarray(canvas, mode="RGB")


def image_to_png_bytes(image: Image.Image) -> bytes:
    """Encode a PIL Image as lossless PNG bytes."""
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
