from __future__ import annotations

import numpy as np

from mcp_camera4screen.color import (
    ColorSwatch,
    apply_color_profile,
    calibration_chart_reference,
    fit_color_profile,
    fit_color_profile_from_swatches,
    generate_calibration_chart,
)


def _distort_reference(rgb: np.ndarray) -> np.ndarray:
    black = np.array([0.03, 0.04, 0.02], dtype=np.float32)
    white = np.array([0.88, 0.91, 0.86], dtype=np.float32)
    gamma = 1.35
    matrix_inv = np.array(
        [
            [1.10, 0.04, 0.02],
            [0.03, 0.93, 0.05],
            [0.05, 0.03, 1.08],
        ],
        dtype=np.float32,
    )
    lin = np.clip(rgb @ matrix_inv, 0.0, 1.0)
    code = np.power(lin, 1.0 / gamma)
    observed = black + code * (white - black)
    return np.clip(observed, 0.0, 1.0)


def _render_chart_from_reference(reference: np.ndarray) -> np.ndarray:
    chart = generate_calibration_chart(cell_size=48, gutter=8, border=12)
    ref_flat = calibration_chart_reference().astype(np.uint8)
    observed_flat = np.clip(reference * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rendered = chart[..., ::-1].copy()
    for ref, obs in zip(ref_flat, observed_flat):
        mask = np.all(chart[..., ::-1] == ref, axis=2)
        rendered[mask] = obs[::-1]
    return rendered


def test_chart_profile_recovers_synthetic_distortion() -> None:
    reference = calibration_chart_reference().astype(np.float32) / 255.0
    observed = _render_chart_from_reference(_distort_reference(reference))
    profile, report = fit_color_profile(observed)
    corrected = apply_color_profile(observed, profile)
    delta = np.abs(corrected.astype(np.int16) - generate_calibration_chart(cell_size=48, gutter=8, border=12).astype(np.int16))
    assert report.mean_abs_error < 0.06
    assert float(delta.mean()) < 18.0


def test_swatch_profile_recovers_expected_colors() -> None:
    reference = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    observed = _distort_reference(reference)
    image = np.zeros((240, 360, 3), dtype=np.uint8)
    swatches = [
        ColorSwatch(0.00, 0.00, 1 / 3, 0.5, (0, 0, 0), "black"),
        ColorSwatch(1 / 3, 0.00, 1 / 3, 0.5, (255, 255, 255), "white"),
        ColorSwatch(2 / 3, 0.00, 1 / 3, 0.5, (255, 0, 0), "red"),
        ColorSwatch(0.00, 0.50, 1 / 3, 0.5, (0, 255, 0), "green"),
        ColorSwatch(1 / 3, 0.50, 1 / 3, 0.5, (0, 0, 255), "blue"),
        ColorSwatch(2 / 3, 0.50, 1 / 3, 0.5, (128, 128, 128), "gray"),
    ]
    for idx, sw in enumerate(swatches):
        row = 0 if idx < 3 else 1
        col = idx % 3
        y0 = row * 120
        y1 = y0 + 120
        x0 = col * 120
        x1 = x0 + 120
        image[y0:y1, x0:x1] = np.clip(observed[idx] * 255.0 + 0.5, 0, 255).astype(np.uint8)[::-1]

    profile, report = fit_color_profile_from_swatches(image, swatches)
    corrected = apply_color_profile(image, profile)[60::120, 60::120][:2, :3].reshape(-1, 3)[:, ::-1]
    expected = np.array([sw.rgb for sw in swatches], dtype=np.uint8)
    assert report.mean_abs_error < 0.10
    assert np.abs(corrected.astype(np.int16) - expected.astype(np.int16)).mean() < 30.0
    assert corrected[2, 0] > corrected[2, 1] + 80 and corrected[2, 0] > corrected[2, 2] + 80
    assert corrected[3, 1] > corrected[3, 0] + 80 and corrected[3, 1] > corrected[3, 2] + 80
    assert corrected[4, 2] > corrected[4, 0] + 80 and corrected[4, 2] > corrected[4, 1] + 80
