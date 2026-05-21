"""Color management helpers for rectified LCD captures.

The raw camera controls (exposure / WB / saturation) get the sensor close,
but they do not define how the final pixels should map onto a standard
display-referred image. This module adds that missing stage.

Two paths exist:

1. Auto normalisation:
   Estimate black/white points from the rectified LCD image itself and map
   the result into standard sRGB. This is a deterministic fallback that
   improves consistency without a one-off calibration step.

2. Chart-based calibration:
   When the user displays the generated calibration chart full-screen on the
   target LCD, we can sample known reference colours, fit a response gamma
   plus a 3x3 colour matrix, and persist that profile. Subsequent captures
   then use the calibrated profile for that camera setup.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence
from typing import Any

import cv2
import numpy as np


_EPS = 1e-6


@dataclass(frozen=True)
class ColorProfile:
    black_point: tuple[float, float, float]
    white_point: tuple[float, float, float]
    gamma: float
    gains: tuple[float, float, float]
    matrix: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    source: str = "calibrated"
    allow_mixing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ColorProfile | None":
        try:
            black = tuple(float(v) for v in data["black_point"])
            white = tuple(float(v) for v in data["white_point"])
            gamma = float(data["gamma"])
            gains = tuple(float(v) for v in data.get("gains", (1.0, 1.0, 1.0)))
            rows = tuple(tuple(float(v) for v in row) for row in data["matrix"])
            source = str(data.get("source", "calibrated"))
            allow_mixing = bool(data.get("allow_mixing", False))
        except (KeyError, TypeError, ValueError):
            return None
        if (
            len(black) != 3
            or len(white) != 3
            or len(gains) != 3
            or len(rows) != 3
            or any(len(r) != 3 for r in rows)
        ):
            return None
        return cls(
            black_point=black,
            white_point=white,
            gamma=gamma,
            gains=gains,
            matrix=rows,  # type: ignore[arg-type]
            source=source,
            allow_mixing=allow_mixing,
        )


@dataclass(frozen=True)
class CalibrationReport:
    gamma: float
    mean_abs_error: float
    max_abs_error: float
    sampled_patches: int


@dataclass(frozen=True)
class ColorSwatch:
    x: float
    y: float
    width: float
    height: float
    rgb: tuple[int, int, int]
    label: str = ""


_CHART_RGB = np.array(
    [
        [0, 0, 0],
        [32, 32, 32],
        [64, 64, 64],
        [128, 128, 128],
        [192, 192, 192],
        [255, 255, 255],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 255, 0],
        [0, 255, 255],
        [255, 0, 255],
        [192, 64, 64],
        [64, 192, 64],
        [64, 64, 192],
        [224, 160, 64],
        [64, 224, 160],
        [160, 64, 224],
        [224, 96, 96],
        [96, 224, 96],
        [96, 96, 224],
        [224, 224, 96],
        [96, 224, 224],
        [224, 96, 224],
    ],
    dtype=np.uint8,
)

_CHART_ROWS = 4
_CHART_COLS = 6
_GRAY_PATCHES = tuple(range(6))


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    return np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    return np.where(
        rgb <= 0.0031308,
        rgb * 12.92,
        1.055 * np.power(rgb, 1.0 / 2.4) - 0.055,
    )


def calibration_chart_reference() -> np.ndarray:
    return _CHART_RGB.copy()


def generate_calibration_chart(cell_size: int = 160, gutter: int = 20, border: int = 36) -> np.ndarray:
    width = _CHART_COLS * cell_size + (_CHART_COLS - 1) * gutter + border * 2
    height = _CHART_ROWS * cell_size + (_CHART_ROWS - 1) * gutter + border * 2
    rgb = np.full((height, width, 3), 18, dtype=np.uint8)
    idx = 0
    for row in range(_CHART_ROWS):
        for col in range(_CHART_COLS):
            y0 = border + row * (cell_size + gutter)
            x0 = border + col * (cell_size + gutter)
            rgb[y0 : y0 + cell_size, x0 : x0 + cell_size] = _CHART_RGB[idx]
            idx += 1
    return rgb[..., ::-1].copy()


def _interior_mask(shape: tuple[int, int], border_ratio: float = 0.03) -> np.ndarray:
    h, w = shape
    by = min(max(int(round(h * border_ratio)), 1), max(h // 4, 1))
    bx = min(max(int(round(w * border_ratio)), 1), max(w // 4, 1))
    mask = np.zeros((h, w), dtype=bool)
    mask[by : h - by, bx : w - bx] = True
    return mask


def estimate_auto_profile(image_bgr: np.ndarray) -> ColorProfile:
    """Estimate per-channel black/white points from the rectified LCD image.

    Per-channel rather than luma-only: a UVC camera's
    `white_balance_temperature` only controls the R/B gain ratio, so a
    residual green cast (G under-/over-represented relative to R≈B) is
    physically impossible to remove with WB. Sampling the brightest and
    darkest percentile of each channel independently and using those as
    the normalisation anchors means the rectified-image stage can absorb
    that residual without needing extra V4L2 controls — the brightest
    surface in the LCD content becomes neutral white whatever colour the
    sensor reported it as.

    Falls back to a small synthetic span on any channel with nearly no
    dynamic range so a uniform patch doesn't divide by ~0 downstream.
    """
    rgb = image_bgr[..., ::-1].astype(np.float32) / 255.0
    lin = srgb_to_linear(rgb)
    mask = _interior_mask(image_bgr.shape[:2])
    samples = lin[mask].reshape(-1, 3)

    blacks = np.percentile(samples, 0.5, axis=0)
    whites = np.percentile(samples, 99.5, axis=0)
    for ch in range(3):
        if whites[ch] - blacks[ch] < 0.08:
            whites[ch] = blacks[ch] + 0.08

    return ColorProfile(
        black_point=(float(blacks[0]), float(blacks[1]), float(blacks[2])),
        white_point=(float(whites[0]), float(whites[1]), float(whites[2])),
        gamma=1.0,
        gains=(1.0, 1.0, 1.0),
        matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        source="auto",
        allow_mixing=False,
    )


def apply_color_profile(image_bgr: np.ndarray, profile: ColorProfile) -> np.ndarray:
    rgb = image_bgr[..., ::-1].astype(np.float32) / 255.0
    black = np.asarray(profile.black_point, dtype=np.float32)
    white = np.asarray(profile.white_point, dtype=np.float32)
    gains = np.asarray(profile.gains, dtype=np.float32)
    matrix = np.asarray(profile.matrix, dtype=np.float32)

    if profile.source == "auto":
        lin = srgb_to_linear(rgb)
        corrected_lin = (lin - black) / np.maximum(white - black, _EPS)
    else:
        corrected = (rgb - black) / np.maximum(white - black, _EPS)
        corrected = np.clip(corrected, 0.0, 1.0)
        corrected_lin = np.power(corrected, max(profile.gamma, _EPS))

    corrected_lin = corrected_lin * gains
    if profile.allow_mixing:
        corrected_lin = corrected_lin @ matrix
    corrected_lin = np.clip(corrected_lin, 0.0, 1.0)
    out_rgb = linear_to_srgb(corrected_lin)
    return np.clip(out_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)[..., ::-1]


def color_correct_screen(image_bgr: np.ndarray, calibrated: ColorProfile | None = None) -> np.ndarray:
    profile = calibrated or estimate_auto_profile(image_bgr)
    return apply_color_profile(image_bgr, profile)


def sample_chart_colors(image_bgr: np.ndarray, inset_ratio: float = 0.22) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    rgb = image_bgr[..., ::-1].astype(np.float32) / 255.0
    samples: list[np.ndarray] = []
    for row in range(_CHART_ROWS):
        y0 = row * h / _CHART_ROWS
        y1 = (row + 1) * h / _CHART_ROWS
        for col in range(_CHART_COLS):
            x0 = col * w / _CHART_COLS
            x1 = (col + 1) * w / _CHART_COLS
            iy0 = int(round(y0 + (y1 - y0) * inset_ratio))
            iy1 = int(round(y1 - (y1 - y0) * inset_ratio))
            ix0 = int(round(x0 + (x1 - x0) * inset_ratio))
            ix1 = int(round(x1 - (x1 - x0) * inset_ratio))
            patch = rgb[iy0:iy1, ix0:ix1]
            if patch.size == 0:
                raise ValueError("sampled calibration patch is empty")
            samples.append(patch.reshape(-1, 3).mean(axis=0))
    return np.asarray(samples, dtype=np.float32)


def sample_swatch_colors(
    image_bgr: np.ndarray,
    swatches: Sequence[ColorSwatch],
    inset_ratio: float = 0.18,
) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    rgb = image_bgr[..., ::-1].astype(np.float32) / 255.0
    observed: list[np.ndarray] = []
    for sw in swatches:
        x0 = int(round((sw.x + sw.width * inset_ratio) * w))
        y0 = int(round((sw.y + sw.height * inset_ratio) * h))
        x1 = int(round((sw.x + sw.width * (1.0 - inset_ratio)) * w))
        y1 = int(round((sw.y + sw.height * (1.0 - inset_ratio)) * h))
        x0 = max(0, min(x0, w - 1))
        y0 = max(0, min(y0, h - 1))
        x1 = max(x0 + 1, min(x1, w))
        y1 = max(y0 + 1, min(y1, h))
        patch = rgb[y0:y1, x0:x1]
        if patch.size == 0:
            raise ValueError(f"sampled swatch {sw.label or len(observed)} is empty")
        observed.append(patch.reshape(-1, 3).mean(axis=0))
    return np.asarray(observed, dtype=np.float32)


def _fit_profile_from_pairs(
    observed: np.ndarray,
    reference: np.ndarray,
    source: str,
    allow_mixing: bool = False,
) -> tuple[ColorProfile, CalibrationReport]:
    ref_lin = srgb_to_linear(reference)
    ref_luma = ref_lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    dark_idx = ref_luma <= np.percentile(ref_luma, 10)
    bright_idx = ref_luma >= np.percentile(ref_luma, 90)

    black = np.median(observed[dark_idx], axis=0) if int(dark_idx.sum()) else observed.min(axis=0)
    white = np.median(observed[bright_idx], axis=0) if int(bright_idx.sum()) else observed.max(axis=0)
    white = np.maximum(white, black + 0.10)
    norm = np.clip((observed - black) / np.maximum(white - black, _EPS), 0.0, 1.0)

    neutral_idx = np.std(reference, axis=1) < 0.02
    gray_obs = norm[neutral_idx].mean(axis=1)
    gray_ref_lin = ref_lin[neutral_idx].mean(axis=1)
    valid = (gray_obs > 0.01) & (gray_obs < 0.99) & (gray_ref_lin > 0.01) & (gray_ref_lin < 0.99)
    if int(valid.sum()) < 2:
        mid_idx = (ref_luma > 0.02) & (ref_luma < 0.98)
        obs_luma = norm[mid_idx] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        ref_mid = ref_luma[mid_idx]
        valid = (obs_luma > 0.01) & (obs_luma < 0.99) & (ref_mid > 0.01) & (ref_mid < 0.99)
        if int(valid.sum()) < 2:
            gamma = 1.0
        else:
            xo = np.log(obs_luma[valid])
            yt = np.log(ref_mid[valid])
            gamma = float(np.clip(np.dot(xo, yt) / np.maximum(np.dot(xo, xo), _EPS), 0.35, 3.0))
    else:
        xo = np.log(gray_obs[valid])
        yt = np.log(gray_ref_lin[valid])
        gamma = float(np.clip(np.dot(xo, yt) / np.maximum(np.dot(xo, xo), _EPS), 0.35, 3.0))

    observed_lin = np.power(norm, gamma)
    gains = np.ones(3, dtype=np.float32)
    for chan in range(3):
        den = float(np.dot(observed_lin[:, chan], observed_lin[:, chan]))
        if den > _EPS:
            gains[chan] = float(
                np.clip(
                    np.dot(observed_lin[:, chan], ref_lin[:, chan]) / den,
                    0.5,
                    1.5,
                )
            )
    corrected = np.clip(observed_lin * gains, 0.0, 1.0)
    matrix = np.eye(3, dtype=np.float32)
    if allow_mixing:
        mix, _, _, _ = np.linalg.lstsq(corrected, ref_lin, rcond=None)
        corrected = np.clip(corrected @ mix, 0.0, 1.0)
        matrix = mix.astype(np.float32)
    err = np.abs(corrected - ref_lin)
    return (
        ColorProfile(
            black_point=tuple(float(v) for v in black),
            white_point=tuple(float(v) for v in white),
            gamma=gamma,
            gains=tuple(float(v) for v in gains),
            matrix=tuple(tuple(float(v) for v in row) for row in matrix),
            source=source,
            allow_mixing=allow_mixing,
        ),
        CalibrationReport(
            gamma=gamma,
            mean_abs_error=float(err.mean()),
            max_abs_error=float(err.max()),
            sampled_patches=int(observed.shape[0]),
        ),
    )


def fit_color_profile(
    image_bgr: np.ndarray,
    allow_mixing: bool = False,
) -> tuple[ColorProfile, CalibrationReport]:
    observed = sample_chart_colors(image_bgr)
    reference = calibration_chart_reference().astype(np.float32) / 255.0
    return _fit_profile_from_pairs(
        observed,
        reference,
        source="calibrated-chart",
        allow_mixing=allow_mixing,
    )


def fit_color_profile_from_swatches(
    image_bgr: np.ndarray,
    swatches: Sequence[ColorSwatch],
    allow_mixing: bool = False,
) -> tuple[ColorProfile, CalibrationReport]:
    if len(swatches) < 3:
        raise ValueError("at least 3 swatches are required")
    observed = sample_swatch_colors(image_bgr, swatches)
    reference = np.asarray([sw.rgb for sw in swatches], dtype=np.float32) / 255.0
    return _fit_profile_from_pairs(
        observed,
        reference,
        source="calibrated-swatches",
        allow_mixing=allow_mixing,
    )
