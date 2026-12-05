"""Dynamic colorbar calibration mapping spectrogram pixels to [0, 1000] intensities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

ColorSpace = Literal["cielab", "rgb"]
BoundingBox = tuple[int, int, int, int]  # (left, top, right, bottom)

INTENSITY_MIN: int = 0
INTENSITY_MAX: int = 1000
PALETTE_LEVELS: int = INTENSITY_MAX - INTENSITY_MIN + 1  # 1001 levels (0..1000)

# CIE D65 standard illuminant (2-degree observer)
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float32,
)
_LAB_EPSILON: float = 216.0 / 24389.0
_LAB_KAPPA: float = 24389.0 / 27.0


def rgb_to_cielab(rgb: NDArray[np.floating | np.integer]) -> NDArray[np.float32]:
    """Convert sRGB array (..., 3) in [0, 255] to CIE L*a*b* (D65) float32 array."""
    srgb = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    ).astype(np.float32)

    xyz = linear @ _SRGB_TO_XYZ.T
    xyz_scaled = xyz / _D65_WHITE

    f_xyz = np.where(
        xyz_scaled > _LAB_EPSILON,
        np.cbrt(xyz_scaled),
        (_LAB_KAPPA * xyz_scaled + 16.0) / 116.0,
    ).astype(np.float32)

    fx, fy, fz = f_xyz[..., 0], f_xyz[..., 1], f_xyz[..., 2]
    l_star = (116.0 * fy) - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack((l_star, a_star, b_star), axis=-1)


@dataclass(slots=True)
class ColorbarCalibration:
    """Calibrated lookup table extracted from a spectrogram legend bar."""

    palette_rgb: NDArray[np.float32]  # Shape (1001, 3), index 0 = bottom, index 1000 = top
    palette_space: NDArray[np.float32]  # Shape (1001, 3) in target color space
    palette_norm_sq: NDArray[np.float32]  # Shape (1001,) precomputed ||c||^2
    color_space: ColorSpace


class ColorbarCalibrator:
    """Extracts a vertical color legend bar and maps plot pixels to [0, 1000] intensities."""

    def __init__(
        self,
        color_space: ColorSpace = "cielab",
        chunk_size: int = 8192,
        trim_vertical_border_px: int = 0,
    ) -> None:
        if color_space not in ("cielab", "rgb"):
            raise ValueError(f"Unsupported color_space: {color_space}")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.color_space: ColorSpace = color_space
        self.chunk_size = chunk_size
        self.trim_vertical_border_px = max(0, trim_vertical_border_px)

    def _to_target_space(self, rgb: NDArray[np.floating | np.integer]) -> NDArray[np.float32]:
        if self.color_space == "cielab":
            return rgb_to_cielab(rgb)
        return rgb.astype(np.float32)

    def calibrate_from_image(
        self,
        image: Image.Image,
        colorbar_bbox: BoundingBox,
    ) -> ColorbarCalibration:
        """Crop the vertical colorbar and build a 1001-step [0..1000] lookup table.

        The bottom of the cropped legend bar maps to intensity 0 and the top maps to 1000.
        """
        left, top, right, bottom = colorbar_bbox
        width, height = image.size
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(
                f"Invalid colorbar_bbox {colorbar_bbox} for image size {(width, height)}"
            )

        rgb_img = image.convert("RGB") if image.mode != "RGB" else image
        crop_arr = np.asarray(rgb_img.crop(colorbar_bbox), dtype=np.float32)

        if self.trim_vertical_border_px > 0 and crop_arr.shape[0] > 2 * self.trim_vertical_border_px + 2:
            t = self.trim_vertical_border_px
            crop_arr = crop_arr[t:-t, :, :]

        bar_height, bar_width, _ = crop_arr.shape
        if bar_height < 2:
            raise ValueError("Cropped colorbar height must be at least 2 pixels")

        # Sample the central horizontal region of the bar to ignore border lines or tick marks
        if bar_width >= 5:
            x0 = int(bar_width * 0.2)
            x1 = max(x0 + 1, int(bar_width * 0.8))
            central_strip = crop_arr[:, x0:x1, :]
        else:
            central_strip = crop_arr

        # Median RGB per vertical row, then reverse so row index 0 = bottom (0), last = top (1000)
        row_rgb_top_to_bottom = np.median(central_strip, axis=1)  # (bar_height, 3)
        row_rgb_bottom_to_top = row_rgb_top_to_bottom[::-1]

        src_positions = np.linspace(0.0, float(INTENSITY_MAX), num=bar_height, dtype=np.float32)
        dst_positions = np.arange(PALETTE_LEVELS, dtype=np.float32)

        palette_rgb = np.empty((PALETTE_LEVELS, 3), dtype=np.float32)
        for ch in range(3):
            palette_rgb[:, ch] = np.interp(
                dst_positions,
                src_positions,
                row_rgb_bottom_to_top[:, ch],
            )

        palette_space = self._to_target_space(palette_rgb)
        palette_norm_sq = np.sum(palette_space * palette_space, axis=1).astype(np.float32)

        return ColorbarCalibration(
            palette_rgb=palette_rgb,
            palette_space=palette_space,
            palette_norm_sq=palette_norm_sq,
            color_space=self.color_space,
        )

    def _map_flat_rgb(
        self,
        flat_rgb: NDArray[np.uint8 | np.floating],
        calibration: ColorbarCalibration,
    ) -> NDArray[np.int16]:
        total_pixels = flat_rgb.shape[0]
        intensities = np.empty(total_pixels, dtype=np.int16)
        palette_t = calibration.palette_space.T  # (3, 1001)
        palette_norm_sq = calibration.palette_norm_sq[np.newaxis, :]  # (1, 1001)

        for start in range(0, total_pixels, self.chunk_size):
            end = min(start + self.chunk_size, total_pixels)
            chunk_space = self._to_target_space(flat_rgb[start:end])  # (N, 3)
            chunk_norm_sq = np.sum(chunk_space * chunk_space, axis=1, keepdims=True)  # (N, 1)
            # Squared Euclidean distance: ||p - c||^2 = ||p||^2 + ||c||^2 - 2 (p . c^T)
            dist_sq = chunk_norm_sq + palette_norm_sq - (2.0 * (chunk_space @ palette_t))
            nearest_idx = np.argmin(dist_sq, axis=1).astype(np.int16)
            intensities[start:end] = nearest_idx

        return intensities

    def map_pixels(
        self,
        rgb_pixels: NDArray[np.uint8 | np.floating],
        calibration: ColorbarCalibration,
    ) -> NDArray[np.int16]:
        """Map an (..., 3) RGB array to nearest calibrated intensities in [0, 1000]."""
        if rgb_pixels.shape[-1] != 3:
            raise ValueError(f"Expected trailing RGB dimension of 3, got {rgb_pixels.shape}")

        orig_shape = rgb_pixels.shape[:-1]
        flat_rgb = rgb_pixels.reshape(-1, 3)

        # Deduplicate 24-bit integer RGB colors when beneficial to avoid redundant CIELAB math
        if flat_rgb.dtype == np.uint8 and flat_rgb.shape[0] > 2048:
            r32 = flat_rgb[:, 0].astype(np.uint32)
            g32 = flat_rgb[:, 1].astype(np.uint32)
            b32 = flat_rgb[:, 2].astype(np.uint32)
            packed = (r32 << 16) | (g32 << 8) | b32
            unique_packed, inverse_idx = np.unique(packed, return_inverse=True)
            unique_rgb = np.stack(
                (
                    (unique_packed >> 16) & 0xFF,
                    (unique_packed >> 8) & 0xFF,
                    unique_packed & 0xFF,
                ),
                axis=-1,
            ).astype(np.uint8)
            unique_intensities = self._map_flat_rgb(unique_rgb, calibration)
            return unique_intensities[inverse_idx].reshape(orig_shape)

        return self._map_flat_rgb(flat_rgb, calibration).reshape(orig_shape)
