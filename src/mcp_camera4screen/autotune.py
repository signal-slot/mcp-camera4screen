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


def _wb_should_include_lcd(
    frame: np.ndarray,
    lcd_mask: np.ndarray | None,
    neutral_chroma_thresh: int = 20,
    neutral_frac_thresh: float = 0.40,
) -> bool:
    """Decide whether the LCD interior is a trustworthy WB reference.

    True iff a meaningful fraction (default 40 %) of the LCD's pixels have
    very low chroma — i.e. the screen is showing white or gray. In that
    case the LCD's emissive output is the best possible neutral reference,
    because unlike a painted bezel it isn't tinted by ambient lighting.

    False when the LCD is mostly saturated colour, in which case the LCD
    pixels are *not* neutral and would bias WB toward over-correction; we
    fall back to bezel / background pixels.

    Note on range: this is a *classification* of the LCD's content (white
    vs colourful), not the WB measurement itself, so we deliberately do
    not gate on mid-brightness. A white-background LCD captured near ETTR
    has its entire white area above 240 — gating on `mx <= 240` made the
    heuristic see "almost no usable pixels" and default to False, sending
    WB back to the bezel reference. The actual WB measurement in
    `_select_wb_reference_pixels` keeps its tighter brightness band; this
    classifier just needs to recognise that the LCD is showing neutral
    content.
    """
    if lcd_mask is None:
        return False
    lcd_total = int((lcd_mask > 0).sum())
    if lcd_total < 500:
        return False
    b, g, r = cv2.split(frame)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    chroma = (mx.astype(np.int32) - mn.astype(np.int32))
    inside_lcd = lcd_mask > 0
    # Drop only the bottom of the histogram (true black, where RGB ratios
    # are noise). Clipped whites stay in: they still report low chroma and
    # that's exactly the "screen shows white" signal we're looking for.
    bright_enough = mx >= 30
    usable = inside_lcd & bright_enough
    n_usable = int(usable.sum())
    if n_usable < 200:
        return False
    neutral = usable & (chroma < neutral_chroma_thresh)
    n_neutral = int(neutral.sum())
    return (n_neutral / n_usable) >= neutral_frac_thresh


def _select_wb_reference_pixels(
    frame: np.ndarray, exclude_mask: np.ndarray | None
) -> np.ndarray | None:
    """Return a (N, 2) array of (y, x) pixel coordinates to use as WB reference.

    The set is selected ONCE from the current frame: the lowest-chroma 20% of
    pixels whose brightness is in the usable mid-band. Returning explicit
    coordinates instead of a chroma threshold guarantees the search loop
    measures the *same* pixels at every WB temperature, which is the
    invariant the binary search needs. If we re-selected pixels at each
    iteration (the previous approach) the chroma ranking would shift as the
    camera gain changes, the picked set would drift, and search would
    diverge.
    """
    b, g, r = cv2.split(frame)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    chroma = (mx.astype(np.int32) - mn.astype(np.int32))
    usable = (mx >= 40) & (mx <= 252)
    if exclude_mask is not None:
        usable = usable & (exclude_mask == 0)
    if int(usable.sum()) < 500:
        return None
    threshold = int(np.percentile(chroma[usable], 20))
    mask = usable & (chroma <= threshold)
    if int(mask.sum()) < 200:
        return None
    ys, xs = np.where(mask)
    return np.stack([ys, xs], axis=1)


def _measure_rgb_at(
    frame: np.ndarray, coords: np.ndarray
) -> tuple[float, float, float, int]:
    """Mean B, G, R of `frame` at the given (y, x) coordinates. Returns (R, G, B, n)."""
    b, g, r = cv2.split(frame)
    ys, xs = coords[:, 0], coords[:, 1]
    return float(r[ys, xs].mean()), float(g[ys, xs].mean()), float(b[ys, xs].mean()), int(coords.shape[0])


def _tune_white_balance(
    camera_index: int,
    get_frame: FrameGetter,
    lcd_mask: np.ndarray | None = None,
) -> tuple[int | None, list[str]]:
    """Adjust white_balance_temperature so achromatic scene pixels render neutral.

    Algorithm: bracket-and-narrow on a FIXED reference pixel set.

    1. Sample the lowest-chroma pixels of the current frame and remember
       their coordinates. This is the WB reference and it does not change
       across iterations — that's how we avoid the drift bug where each
       binary-search step picked a different set of "low-chroma" pixels and
       therefore measured something different each time.
    2. Probe (R - B) at the minimum and maximum supported WB temperatures
       to establish the camera's response polarity for this device.
    3. If the two endpoints bracket zero, linearly interpolate to the
       crossing temp, set it, verify; if the verification still isn't
       balanced, recurse on the narrower bracket. Five probes is enough to
       converge to within the camera's quantisation noise.
    4. If the endpoints have the same sign, no temp in range fixes it;
       return whichever was closer to zero.

    The reference pixel selection itself uses `_wb_should_include_lcd` so a
    white-base LCD acts as the reference (its emissive output is the most
    reliable neutral surface) and a colourful LCD does not (the bezel /
    background takes over).
    """
    notes: list[str] = []
    ctrls = list_controls(camera_index)
    wb_ctrl = _ctrl_by_name(ctrls, "white_balance_temperature")
    if wb_ctrl is None or wb_ctrl.minimum is None or wb_ctrl.maximum is None:
        notes.append("white_balance_temperature not supported")
        return None, notes
    temp_min, temp_max = wb_ctrl.minimum, wb_ctrl.maximum

    # Step 1: capture reference frame at a midpoint WB and pick fixed pixels.
    mid_init = (temp_min + temp_max) // 2
    try:
        set_value(camera_index, "white_balance_temperature", mid_init)
    except ControlError as e:
        notes.append(f"set WB {mid_init} failed: {e}")
        return None, notes
    for _ in range(3):
        get_frame()
    seed_frame = get_frame()
    include_lcd = _wb_should_include_lcd(seed_frame, lcd_mask)
    notes.append(
        f"WB reference: {'including' if include_lcd else 'excluding'} LCD interior"
    )
    coords = _select_wb_reference_pixels(
        seed_frame, exclude_mask=None if include_lcd else lcd_mask
    )
    if coords is None:
        notes.append("WB: no usable neutral reference pixels")
        return None, notes
    notes.append(f"WB reference set: {coords.shape[0]} pixels (locked across search)")

    def imbalance_at(temp: int) -> tuple[float, float, float, float]:
        """Set temp and return (R, G, B, (R-B)/G) measured on the fixed coords."""
        try:
            set_value(camera_index, "white_balance_temperature", temp)
        except ControlError:
            pass
        for _ in range(3):
            get_frame()
        frame = get_frame()
        r, g, b, _ = _measure_rgb_at(frame, coords)
        imb = (r - b) / max(g, 1.0)
        return r, g, b, imb

    # Step 2: probe endpoints. Camera's response polarity is established by
    # the sign of (imbalance(hi) - imbalance(lo)).
    r_lo, g_lo, b_lo, imb_lo = imbalance_at(temp_min)
    notes.append(
        f"WB probe lo temp={temp_min} R={r_lo:.0f} G={g_lo:.0f} B={b_lo:.0f} (R-B)/G={imb_lo:+.3f}"
    )
    r_hi, g_hi, b_hi, imb_hi = imbalance_at(temp_max)
    notes.append(
        f"WB probe hi temp={temp_max} R={r_hi:.0f} G={g_hi:.0f} B={b_hi:.0f} (R-B)/G={imb_hi:+.3f}"
    )

    # Track the smallest |imbalance| observed across all probes — at the end
    # we'll commit whichever temp got us closest to neutral. This is the
    # robust fallback when endpoints don't bracket zero.
    best_temp = temp_min if abs(imb_lo) <= abs(imb_hi) else temp_max
    best_abs = min(abs(imb_lo), abs(imb_hi))

    lo_temp, lo_imb = temp_min, imb_lo
    hi_temp, hi_imb = temp_max, imb_hi

    if lo_imb * hi_imb > 0:
        # No zero-crossing in range: the camera can't fully neutralise this
        # scene at any supported WB temp. Pick the endpoint with the smaller
        # |imbalance|. That's the best we can do — anything further is a
        # tinting limitation of the sensor / WB control range, not an
        # algorithm bug.
        chosen = best_temp
        notes.append(
            f"WB: endpoints same sign ({imb_lo:+.3f}, {imb_hi:+.3f}); "
            f"picking closer-to-neutral endpoint temp={chosen}"
        )
    else:
        # Step 3: bracket-and-narrow with linear interpolation. Each probe
        # roughly halves the remaining error, so 4 iterations bring us to
        # well below quantisation noise.
        chosen = best_temp
        for i in range(4):
            # Linear interpolation: assume imbalance is roughly linear in temp.
            if hi_imb == lo_imb:
                break
            t = lo_temp + (hi_temp - lo_temp) * (-lo_imb) / (hi_imb - lo_imb)
            t = int(round(max(temp_min, min(temp_max, t))))
            # Don't reprobe the same temp.
            if t == lo_temp or t == hi_temp:
                break
            r, g, b, imb = imbalance_at(t)
            notes.append(
                f"WB iter{i} temp={t} R={r:.0f} G={g:.0f} B={b:.0f} (R-B)/G={imb:+.3f}"
            )
            if abs(imb) < best_abs:
                best_abs = abs(imb)
                best_temp = t
            if abs(imb) < 0.02:
                chosen = t
                notes.append(f"WB converged at {t}")
                break
            # Shrink the bracket toward the side that still has a sign change.
            if imb * lo_imb < 0:
                hi_temp, hi_imb = t, imb
            else:
                lo_temp, lo_imb = t, imb
        else:
            # Loop finished without converging — commit the best we saw.
            chosen = best_temp
            notes.append(
                f"WB did not converge inside loop; using best |imbalance|={best_abs:.3f} at temp={chosen}"
            )

    try:
        set_value(camera_index, "white_balance_temperature", chosen)
    except ControlError as e:
        notes.append(f"could not pin WB {chosen}: {e}")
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


def _focus_sharpness_at(
    camera_index: int,
    get_frame: FrameGetter,
    value: int,
    roi: tuple[slice, slice] | None,
) -> tuple[int, float]:
    """Set focus_absolute, drain stale buffers, return (value, sharpness).

    The drain count matches the WB / exposure / saturation tuners — V4L2
    control changes take 2-3 frames to propagate, and skipping the drain
    makes adjacent focus samples measure stale frames so the peak detection
    converges on garbage.
    """
    try:
        set_value(camera_index, "focus_absolute", value)
    except ControlError:
        pass
    time.sleep(0.2)
    for _ in range(4):
        get_frame()
    frame = get_frame()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if roi is not None:
        region = gray[roi]
    else:
        h, w = gray.shape
        region = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    if region.size == 0:
        region = gray
    return value, _laplacian_var(region)


def _tune_focus(
    camera_index: int,
    get_frame: FrameGetter,
    samples: int,
    roi: tuple[slice, slice] | None = None,
) -> tuple[int | None, float, list[str]]:
    """Full focus-range sweep — peak Laplacian variance wins."""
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
        v, sharp = _focus_sharpness_at(camera_index, get_frame, v, roi)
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


def _validate_focus(
    camera_index: int,
    get_frame: FrameGetter,
    roi: tuple[slice, slice] | None = None,
    full_sweep_samples: int = 9,
) -> tuple[int | None, float, list[str]]:
    """3-point hill-climb around the current focus value (~1 s when stable).

    Replaces "tune focus once then trust it forever" with "verify every
    capture is at a local sharpness maximum". If the current value is a
    local max, the cost is the 3 sample measurements (~1 s). If a neighbour
    wins we move there and re-check; if hill-climbing fails to find any
    meaningful sharpness, we fall back to a full sweep — that's the recovery
    path when the previous calibration was for a different scene or distance.
    """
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
    step = max(1, (hi - lo) // 8)
    try:
        current = int(get_value(camera_index, "focus_absolute") or ((lo + hi) // 2))
    except ControlError:
        current = (lo + hi) // 2

    cur_v, cur_sharp = _focus_sharpness_at(camera_index, get_frame, current, roi)
    notes.append(f"focus-check at {cur_v} sharp={cur_sharp:.1f} step={step}")

    # Centre measurement essentially zero → no detectable detail at this
    # focus, so don't trust 3-point hill-climb. Run a full sweep instead.
    if cur_sharp < 5.0:
        notes.append("centre sharpness very low; running full sweep")
        return _tune_focus(camera_index, get_frame, full_sweep_samples, roi=roi)

    best_v, best_sharp = cur_v, cur_sharp
    for _ in range(4):
        neighbours: list[tuple[int, float]] = []
        if best_v - step >= lo:
            v, s = _focus_sharpness_at(camera_index, get_frame, best_v - step, roi)
            notes.append(f"focus={v} sharp={s:.1f}")
            neighbours.append((v, s))
        if best_v + step <= hi:
            v, s = _focus_sharpness_at(camera_index, get_frame, best_v + step, roi)
            notes.append(f"focus={v} sharp={s:.1f}")
            neighbours.append((v, s))
        better = [(v, s) for v, s in neighbours if s > best_sharp * 1.10]
        if not better:
            break
        nv, ns = max(better, key=lambda t: t[1])
        best_v, best_sharp = nv, ns
        notes.append(f"moved to focus={best_v} sharp={best_sharp:.1f}")
    try:
        set_value(camera_index, "focus_absolute", best_v)
    except ControlError as e:
        notes.append(f"could not pin focus {best_v}: {e}")
    # If we never found anything meaningfully sharp, fall back to full sweep.
    if best_sharp < 30.0 and best_sharp < cur_sharp * 2.0:
        notes.append(f"hill-climb peak {best_sharp:.1f} still poor; running full sweep")
        return _tune_focus(camera_index, get_frame, full_sweep_samples, roi=roi)
    return best_v, best_sharp, notes


def _manual_exposure_works(
    camera_index: int, get_frame: FrameGetter, lcd_mask: np.ndarray | None
) -> tuple[bool, int, list[str]]:
    """Probe whether the camera produces usable frames in manual-exposure mode.

    Some UVC devices (observed: Sunplus "Document Camera" 04fc:2680) return
    near-black frames in manual-exposure mode (`auto_exposure=1`) no matter
    what `exposure_time_absolute` is set to — even the maximum. The whole
    manual-control tuning chain (manual WB calibration + ETTR) then operates
    on black frames and yields a black capture.

    We compare aperture-priority auto against manual-at-max on this scene:
    if auto sees plenty of light but manual-at-max stays near-black, manual
    control is non-functional. Returns (works, auto_top, notes); also leaves
    the camera in auto-exposure mode when it reports broken, so the caller
    can fall straight through to a full-auto capture.
    """
    notes: list[str] = []

    def settle() -> np.ndarray:
        time.sleep(0.2)
        for _ in range(6):
            get_frame()
        return get_frame()

    exp_ctrl = _ctrl_by_name(list_controls(camera_index), "exposure_time_absolute")
    if exp_ctrl is None or exp_ctrl.maximum is None:
        return True, 0, notes  # no manual control to probe; assume normal path
    hi = exp_ctrl.maximum
    try:
        set_value(camera_index, "auto_exposure", 3)
    except ControlError:
        pass
    auto_top = _lcd_top_brightness(settle(), lcd_mask)
    try:
        set_value(camera_index, "auto_exposure", 1)
        set_value(camera_index, "exposure_time_absolute", hi)
    except ControlError as e:
        notes.append(f"manual-exposure probe could not set manual mode: {e}")
        return True, auto_top, notes
    manual_top = _lcd_top_brightness(settle(), lcd_mask)
    works = not (auto_top >= 60 and manual_top < max(30, int(auto_top * 0.3)))
    if works:
        notes.append(
            f"manual-exposure probe OK (auto_top={auto_top}, manual@{hi}_top={manual_top})"
        )
    else:
        notes.append(
            f"manual exposure non-functional on this camera "
            f"(auto_top={auto_top}, manual@{hi}_top={manual_top}); using full-auto"
        )
        try:
            set_value(camera_index, "auto_exposure", 3)
        except ControlError:
            pass
    return works, auto_top, notes


def auto_tune(
    camera_index: int,
    get_frame: FrameGetter | None = None,
    exposure_iters: int = 12,
    focus_samples: int = 8,
    tune_focus: bool = True,
    full_focus_sweep: bool = False,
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

    # Step 0: does manual exposure control actually work on this camera? The
    # whole manual chain (disable-AWB → manual WB → manual ETTR) assumes it
    # does; on cameras where it doesn't, that chain operates on black frames
    # and produces a black capture. Probe up front and, if broken, run a
    # full-auto capture instead (camera auto-exposure + auto-WB), which is the
    # only thing those cameras render correctly.
    manual_ok, _auto_top, probe_notes = _manual_exposure_works(
        camera_index, get_frame, lcd_mask
    )
    notes.extend(probe_notes)

    if not manual_ok:
        # Full-auto path: let the camera drive exposure and white balance.
        try:
            set_value(camera_index, "auto_exposure", 3)
            set_value(camera_index, "white_balance_automatic", 1)
        except ControlError as e:
            notes.append(f"could not enable full-auto: {e}")
        time.sleep(0.2)
        for _ in range(6):
            get_frame()
        frame = get_frame()
        chosen_exp = None
        chosen_wb = None
    else:
        # Step 1: disable AWB so manual control sticks.
        try:
            set_value(camera_index, "white_balance_automatic", 0)
            notes.append("AWB disabled (manual WB will be tuned)")
        except ControlError as e:
            notes.append(f"could not disable AWB: {e}")

        # Step 2: WB calibration first, at a moderate exposure that gives the
        # surroundings (bezel/table/board) usable mid-tones to use as the
        # neutral reference. The LCD-content exposure search below then pulls
        # the exposure down to its proper value while keeping the calibrated WB.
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
        # Build an ROI from the lcd_mask so focus is measured on what we
        # actually care about (the LCD content) rather than the cluttered
        # surroundings. Fall back to the central-crop heuristic when no mask
        # is available (bootstrap pass before detection).
        focus_roi: tuple[slice, slice] | None = None
        if lcd_mask is not None and lcd_mask.any():
            ys, xs = np.where(lcd_mask > 0)
            focus_roi = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        if full_focus_sweep:
            chosen_focus, sharp, focus_notes = _tune_focus(
                camera_index, get_frame, focus_samples, roi=focus_roi
            )
        else:
            chosen_focus, sharp, focus_notes = _validate_focus(
                camera_index, get_frame, roi=focus_roi, full_sweep_samples=focus_samples
            )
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
