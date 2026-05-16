"""Auto-tune camera exposure and focus for capturing a backlit LCD.

The criteria for a good exposure are quantifiable, so this lives inside the
MCP server rather than asking the AI to inspect a JPEG and call set_exposure
in a loop. The closed-loop converges in well under a second per camera.

Exposure target:
  - clipping (pixels at 255 in grayscale) <= clip_target (default 1%)
  - 99th percentile luminance >= bright_target_lo (default 180)
  We run a small binary search over exposure_time_absolute.

Focus target:
  - maximize variance of the Laplacian over the centre region (sharpness).
  We sweep focus_absolute across its range and pick the peak.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from typing import Callable

from .camera import capture_frame
from .controls import (
    ControlError,
    Control,
    get_value,
    list_controls,
    set_value,
)

FrameGetter = Callable[[], np.ndarray]


@dataclass
class TuneResult:
    exposure: int | None
    focus: int | None
    clipping_pct: float
    bright_p99: int
    sharpness: float
    iterations: int
    notes: list[str]


def _percentile(gray: np.ndarray, q: float) -> int:
    return int(np.percentile(gray, q))


def _clipping_pct(gray: np.ndarray) -> float:
    return float((gray >= 254).sum()) / float(gray.size) * 100.0


def _laplacian_var(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _ctrl_by_name(ctrls: list[Control], name: str) -> Control | None:
    return next((c for c in ctrls if c.name == name), None)


def _tune_exposure(
    camera_index: int,
    get_frame: FrameGetter,
    bright_target_lo: int,
    clip_target: float,
    max_iters: int,
) -> tuple[int | None, np.ndarray, list[str]]:
    notes: list[str] = []
    ctrls = list_controls(camera_index)
    exp_ctrl = _ctrl_by_name(ctrls, "exposure_time_absolute")
    if exp_ctrl is None or exp_ctrl.minimum is None or exp_ctrl.maximum is None:
        notes.append("exposure_time_absolute not supported on this camera")
        return None, get_frame(), notes
    try:
        set_value(camera_index, "auto_exposure", 1)
    except ControlError as e:
        notes.append(f"could not enter manual exposure: {e}")
    lo, hi = exp_ctrl.minimum, exp_ctrl.maximum
    last_frame: np.ndarray | None = None
    chosen = None
    for i in range(max_iters):
        mid = (lo + hi) // 2
        try:
            set_value(camera_index, "exposure_time_absolute", mid)
        except ControlError as e:
            notes.append(f"set exposure {mid} failed: {e}")
            break
        frame = get_frame()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clip = _clipping_pct(gray)
        p99 = _percentile(gray, 99)
        notes.append(f"iter{i} exp={mid} clip={clip:.2f}% p99={p99}")
        last_frame = frame
        if clip > clip_target:
            hi = mid - 1
        elif p99 < bright_target_lo:
            lo = mid + 1
        else:
            chosen = mid
            break
        if lo > hi:
            chosen = mid
            break
    if chosen is None:
        try:
            chosen = get_value(camera_index, "exposure_time_absolute")
        except ControlError:
            chosen = None
    assert last_frame is not None
    return chosen, last_frame, notes


def _tune_focus(
    camera_index: int, get_frame: FrameGetter, samples: int
) -> tuple[int | None, float, list[str]]:
    notes: list[str] = []
    ctrls = list_controls(camera_index)
    f_ctrl = _ctrl_by_name(ctrls, "focus_absolute")
    if f_ctrl is None or f_ctrl.minimum is None or f_ctrl.maximum is None:
        notes.append("focus_absolute not supported on this camera")
        return None, 0.0, notes
    try:
        set_value(camera_index, "focus_automatic_continuous", 0)
    except ControlError as e:
        notes.append(f"could not disable autofocus: {e}")
    lo, hi = f_ctrl.minimum, f_ctrl.maximum
    step = max(1, (hi - lo) // max(1, samples - 1))
    best_value: int | None = None
    best_sharp = -1.0
    for v in range(lo, hi + 1, step):
        try:
            set_value(camera_index, "focus_absolute", v)
        except ControlError as e:
            notes.append(f"set focus {v} failed: {e}")
            continue
        frame = get_frame()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        roi = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        sharp = _laplacian_var(roi)
        notes.append(f"focus={v} sharpness={sharp:.1f}")
        if sharp > best_sharp:
            best_sharp = sharp
            best_value = v
    if best_value is not None:
        try:
            set_value(camera_index, "focus_absolute", best_value)
        except ControlError as e:
            notes.append(f"could not pin best focus: {e}")
    return best_value, best_sharp, notes


def auto_tune(
    camera_index: int,
    get_frame: FrameGetter | None = None,
    bright_target_lo: int = 180,
    clip_target_pct: float = 1.0,
    exposure_iters: int = 8,
    focus_samples: int = 8,
    tune_focus: bool = True,
) -> TuneResult:
    """Run the exposure search, then the focus sweep. Returns final metrics.

    `get_frame` is a zero-arg callable that returns the latest fresh frame from
    the camera. When omitted (e.g. when called from a test), we fall back to
    opening the device directly each time.
    """
    if get_frame is None:
        get_frame = lambda: capture_frame(camera_index, warmup_frames=2)
    notes: list[str] = []
    chosen_exp, frame, exp_notes = _tune_exposure(
        camera_index, get_frame, bright_target_lo, clip_target_pct, exposure_iters
    )
    notes.extend(exp_notes)

    chosen_focus: int | None = None
    sharp = 0.0
    if tune_focus:
        chosen_focus, sharp, focus_notes = _tune_focus(camera_index, get_frame, focus_samples)
        notes.extend(focus_notes)
        frame = get_frame()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return TuneResult(
        exposure=chosen_exp,
        focus=chosen_focus,
        clipping_pct=_clipping_pct(gray),
        bright_p99=_percentile(gray, 99),
        sharpness=_laplacian_var(gray),
        iterations=exposure_iters + (focus_samples if tune_focus else 0),
        notes=notes,
    )
