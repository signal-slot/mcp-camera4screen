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

import time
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


def _value_channel(frame: np.ndarray) -> np.ndarray:
    """HSV V plane — i.e. max(R, G, B). Used as our brightness metric so a
    saturated single-channel colour like pure red (R=255, G=0, B=0) registers
    as bright, which grayscale luminance would not."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2]


def _percentile(v: np.ndarray, q: float) -> int:
    return int(np.percentile(v, q))


def _clipping_pct(v: np.ndarray) -> float:
    """Percentage of pixels at V=255 (saturated)."""
    return float((v >= 254).sum()) / float(v.size) * 100.0


def _lcd_metrics(
    frame: np.ndarray, lcd_mask: np.ndarray | None = None
) -> tuple[int, float]:
    """Return (V_p99 within LCD region, clip% within LCD region).

    When `lcd_mask` is given (a uint8 mask with non-zero pixels = LCD), the
    metric is computed exactly over those pixels. This is the robust path:
    the caller has already detected the LCD, so we can measure brightness
    on the actual screen content without guessing.

    When `lcd_mask` is None we fall back to an OTSU-based proxy (anything
    brighter than half the OTSU threshold). Less accurate when the LCD has
    dark content, but used pre-detection or when detection is skipped.

    We use V_p99 (top-1% of LCD brightness) so the search drives exposure to
    "brightest LCD content is just below clipping" — the visually correct
    target regardless of whether the LCD shows white (V_p99 saturates with
    most content) or saturated colour (V_p99 reflects the dominant channel
    of the most saturated stripe).
    """
    v = _value_channel(frame)
    if lcd_mask is not None and int((lcd_mask > 0).sum()) >= 500:
        pixels = v[lcd_mask > 0]
    else:
        otsu_thresh, _ = cv2.threshold(
            v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        lcd_thresh = max(20, int(otsu_thresh * 0.5))
        pixels = v[v >= lcd_thresh]
        if pixels.size < 1000:
            pixels = v
    p99 = int(np.percentile(pixels, 99))
    clip = float((pixels >= 254).sum()) / float(pixels.size) * 100.0
    return p99, clip


def _laplacian_var(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _ctrl_by_name(ctrls: list[Control], name: str) -> Control | None:
    return next((c for c in ctrls if c.name == name), None)


def _lcd_top_brightness(
    frame: np.ndarray, lcd_mask: np.ndarray | None = None
) -> int:
    """99th-percentile of per-pixel max(R, G, B) within the LCD region.

    Photography's ETTR (Expose To The Right) principle: this number tells us
    the brightest 1% of LCD pixels' actual sensor reading. The 99th
    percentile (not max) gives 1% slack for noise / micro-reflections.
    """
    b, g, r = cv2.split(frame)
    mx = np.maximum(np.maximum(r, g), b)
    if lcd_mask is not None and int((lcd_mask > 0).sum()) >= 500:
        sample = mx[lcd_mask > 0]
    else:
        v = _value_channel(frame)
        otsu_thresh, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        sample = mx[v >= max(20, int(otsu_thresh * 0.5))]
        if sample.size < 1000:
            sample = mx
    return int(np.percentile(sample, 99))


def _tune_exposure(
    camera_index: int,
    get_frame: FrameGetter,
    max_iters: int,
    lcd_mask: np.ndarray | None = None,
) -> tuple[int | None, np.ndarray, list[str]]:
    """ETTR exposure search: drive the LCD region's top-1% brightness into
    the [248, 254] band — the brightest stable position before clipping.

    This is parameterless and content-agnostic:
      - White-content LCD: search stops when whites approach 254.
      - Pure-red LCD: search stops when red channel approaches 254
        (other channels still low, hue preserved).
      - Dark-content LCD: search pushes exposure to the camera max trying
        to reach 248; clipping ceiling is never hit, so brightness is just
        whatever the LCD can give.
    """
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
        time.sleep(0.2)
        for _ in range(6):
            get_frame()
        frame = get_frame()
        last_frame = frame
        top = _lcd_top_brightness(frame, lcd_mask)
        notes.append(f"iter{i} exp={mid} LCD_top1%_max(R,G,B)={top}")
        if top >= 255:
            hi = mid - 1
        elif top < 248:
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


def _achromatic_rgb_means(
    frame: np.ndarray, exclude_mask: np.ndarray | None = None
) -> tuple[float, float, float, int] | None:
    """Mean R, G, B of the least-saturated pixels in the frame.

    Used as the white-balance reference. We pick the LOWEST-chroma 20% of
    usable pixels (mid-brightness, not clipped) so the algorithm always has a
    reference even when the LCD fills most of the view with saturated colours.

    When `exclude_mask` is provided (e.g. the detected LCD region), those
    pixels are excluded from the WB reference. This is the robust path: an
    LCD displaying coloured content can throw the WB algorithm off because
    its pixels aren't actually neutral even when low-chroma; excluding them
    forces the calibration to use the bezel/background/room only.
    """
    b, g, r = cv2.split(frame)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    chroma = (mx.astype(np.int32) - mn.astype(np.int32))
    usable = (mx >= 40) & (mx <= 240)
    if exclude_mask is not None:
        usable = usable & (exclude_mask == 0)
    n_usable = int(usable.sum())
    if n_usable < 500:
        return None
    chroma_usable = chroma[usable]
    threshold = int(np.percentile(chroma_usable, 20))
    mask = usable & (chroma <= threshold)
    n = int(mask.sum())
    if n < 200:
        return None
    rm = float(r[mask].mean())
    gm = float(g[mask].mean())
    bm = float(b[mask].mean())
    return rm, gm, bm, n


def _tune_white_balance(
    camera_index: int,
    get_frame: FrameGetter,
    lcd_mask: np.ndarray | None = None,
) -> tuple[int | None, list[str]]:
    """Adjust white_balance_temperature so achromatic scene pixels render neutral.

    Strategy: find pixels in the *whole frame* that are roughly grey (low
    chroma), measure their R/G/B means, and binary-search WB temperature
    until R ≈ G ≈ B for those pixels. Doing this on the whole frame (not
    just the LCD) lets us calibrate even when the LCD itself is showing
    saturated colours — we still have bezel/table/board to lean on.

    Returns (chosen temp, notes). If the scene has no neutral pixels at all
    (rare — e.g. a solid-colour close-up filling the frame), returns
    (None, ...) so the caller leaves WB at its current value.
    """
    notes: list[str] = []
    ctrls = list_controls(camera_index)
    wb_ctrl = _ctrl_by_name(ctrls, "white_balance_temperature")
    if wb_ctrl is None or wb_ctrl.minimum is None or wb_ctrl.maximum is None:
        notes.append("white_balance_temperature not supported")
        return None, notes
    lo, hi = wb_ctrl.minimum, wb_ctrl.maximum
    chosen: int | None = None
    for i in range(7):
        mid = (lo + hi) // 2
        try:
            set_value(camera_index, "white_balance_temperature", mid)
        except ControlError as e:
            notes.append(f"set WB {mid} failed: {e}")
            break
        # Same V4L2 settling delay as the exposure search.
        for _ in range(3):
            get_frame()
        frame = get_frame()
        sample = _achromatic_rgb_means(frame, exclude_mask=lcd_mask)
        if sample is None:
            notes.append(f"WB iter{i} temp={mid}: no neutral pixels in frame")
            return None, notes
        r, g, b, n = sample
        # See note in caller: higher WB-temp value = camera assumes scene is
        # cooler → boosts R, attenuates B. So R - B should rise with mid.
        imbalance = (r - b) / max(g, 1.0)
        notes.append(
            f"WB iter{i} temp={mid} R={r:.0f} G={g:.0f} B={b:.0f} "
            f"(R-B)/G={imbalance:+.3f} ref_px={n}"
        )
        # Tight convergence: |R - B| within 2% of G ≈ visually neutral.
        if abs(imbalance) < 0.02:
            chosen = mid
            notes.append(f"WB converged at {mid}")
            break
        if imbalance > 0:
            hi = mid - 1
        else:
            lo = mid + 1
        if lo > hi:
            chosen = mid
            notes.append(f"WB search exhausted; last={mid} imbalance={imbalance:+.3f}")
            break
    return chosen, notes


def _lcd_chroma_mean(
    frame: np.ndarray, lcd_mask: np.ndarray | None = None
) -> float:
    """Mean chroma (max channel − min channel) over LCD-region pixels."""
    if lcd_mask is not None and int((lcd_mask > 0).sum()) >= 500:
        mask = lcd_mask > 0
    else:
        v = _value_channel(frame)
        thresh, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        lcd_thresh = max(20, int(thresh * 0.5))
        mask = v >= lcd_thresh
        if int(mask.sum()) < 500:
            return 0.0
    b, g, r = cv2.split(frame)
    mx = np.maximum(np.maximum(r, g), b).astype(np.int16)
    mn = np.minimum(np.minimum(r, g), b).astype(np.int16)
    chroma = (mx - mn)[mask]
    return float(chroma.mean())


def _tune_saturation(
    camera_index: int,
    get_frame: FrameGetter,
    lcd_mask: np.ndarray | None = None,
) -> list[str]:
    """Sweep the camera's saturation control and pick the value that
    maximises mean chroma in the LCD region (peak vibrancy).

    Capped at the camera's reported max so we never push past the device's
    valid range.
    """
    notes: list[str] = []
    ctrls = list_controls(camera_index)
    sat_ctrl = _ctrl_by_name(ctrls, "saturation")
    if sat_ctrl is None or sat_ctrl.minimum is None or sat_ctrl.maximum is None:
        notes.append("saturation control not supported")
        return notes
    lo, hi = sat_ctrl.minimum, sat_ctrl.maximum
    # Sweep 5 points from default upward. We only go higher than default
    # because lower saturation can only desaturate further.
    default = sat_ctrl.default or ((lo + hi) // 2)
    start = max(default, lo)
    samples = sorted({start, (start + hi) // 2, hi})
    best_value: int | None = None
    best_chroma = -1.0
    for v in samples:
        try:
            set_value(camera_index, "saturation", int(v))
        except ControlError as e:
            notes.append(f"set saturation {v} failed: {e}")
            continue
        time.sleep(0.15)
        for _ in range(4):
            get_frame()
        frame = get_frame()
        chroma = _lcd_chroma_mean(frame, lcd_mask)
        notes.append(f"saturation={v} LCD chroma_mean={chroma:.1f}")
        if chroma > best_chroma:
            best_chroma = chroma
            best_value = int(v)
    if best_value is not None:
        try:
            set_value(camera_index, "saturation", best_value)
            notes.append(f"saturation picked={best_value} chroma={best_chroma:.1f}")
        except ControlError as e:
            notes.append(f"could not pin best saturation: {e}")
    return notes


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
    exposure_iters: int = 12,
    focus_samples: int = 8,
    tune_focus: bool = True,
    lcd_mask: np.ndarray | None = None,
) -> TuneResult:
    """Run the exposure search, then the focus sweep. Returns final metrics.

    `get_frame` is a zero-arg callable that returns the latest fresh frame from
    the camera. When omitted (e.g. when called from a test), we fall back to
    opening the device directly each time.
    """
    if get_frame is None:
        get_frame = lambda: capture_frame(camera_index, warmup_frames=2)
    notes: list[str] = []

    # Step 1: disable AWB so manual control sticks.
    try:
        set_value(camera_index, "white_balance_automatic", 0)
        notes.append("AWB disabled (manual WB will be tuned)")
    except ControlError as e:
        notes.append(f"could not disable AWB: {e}")

    # Step 2: WB calibration first, at a moderate exposure that gives the
    # surroundings (bezel/table/board) usable mid-tones to use as the neutral
    # reference. The LCD-content exposure search below will then pull the
    # exposure down to its proper value while keeping the calibrated WB.
    try:
        set_value(camera_index, "exposure_time_absolute", 200)
        # Drain stale frames so the WB tuning sees the moderate exposure
        # rather than whatever was in the pipeline beforehand.
        time.sleep(0.2)
        for _ in range(6):
            get_frame()
        notes.append("set exposure=200 for WB calibration")
    except ControlError as e:
        notes.append(f"could not set WB-calibration exposure: {e}")
    chosen_wb, wb_notes = _tune_white_balance(camera_index, get_frame, lcd_mask=lcd_mask)
    notes.extend(wb_notes)

    # Step 3: ETTR exposure search — push exposure as high as possible
    # while keeping the brightest 1% of LCD pixels below clipping.
    chosen_exp, frame, exp_notes = _tune_exposure(
        camera_index, get_frame, exposure_iters, lcd_mask=lcd_mask,
    )
    notes.extend(exp_notes)

    # Step 4: push saturation closed-loop toward maximum colour vibrancy.
    sat_notes = _tune_saturation(camera_index, get_frame, lcd_mask=lcd_mask)
    notes.extend(sat_notes)
    frame = get_frame()

    chosen_focus: int | None = None
    sharp = 0.0
    if tune_focus:
        chosen_focus, sharp, focus_notes = _tune_focus(camera_index, get_frame, focus_samples)
        notes.extend(focus_notes)
        frame = get_frame()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    v = _value_channel(frame)
    return TuneResult(
        exposure=chosen_exp,
        focus=chosen_focus,
        clipping_pct=_clipping_pct(v),
        bright_p99=_percentile(v, 99),
        sharpness=_laplacian_var(gray),
        iterations=exposure_iters + (focus_samples if tune_focus else 0),
        notes=notes,
    )
