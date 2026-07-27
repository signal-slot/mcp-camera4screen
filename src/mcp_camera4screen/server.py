"""MCP server: capture a USB camera, isolate the LCD, return it as an image.

The live camera thread continuously pulls frames from the active V4L2 device
and pushes them to the preview store, so the browser preview updates in real
time. The most recent detection (corners + warp parameters) is cached and
re-applied to every live frame, so the rectified preview also tracks live.
The "detected corners" image stays pinned at the frame from which the
corners were originally identified.

Tools exposed:
- capture_screen: detect screen, rectify, cache the warp, return as MCP image
- capture_raw: latest live frame
- capture_debug: latest frame with detected quad drawn on top
- list_cameras / select_camera / auto_select_camera
- get_camera_controls / set_camera_control / set_exposure / set_focus / set_brightness
- auto_tune_camera / apply_lcd_preset
- preview_url
"""

from __future__ import annotations

import os
import time
import threading
import tempfile
from dataclasses import dataclass
from typing import Annotated, Any

import cv2
import numpy as np
from mcp.server.fastmcp import FastMCP, Image
from pydantic import BaseModel, Field

# Bound OpenCV's parallel thread pool. By default OpenCV sizes its pool to the
# CPU count; on a many-core host (e.g. 64 cores) that means ~130 OS threads per
# process and a correspondingly large baseline RSS, for no benefit — our
# per-frame ops (MJPG decode, cvtColor, warpPerspective, resize) on a single
# 3264x2448 frame saturate well before that, and the live decode loop is
# throttled to ~10 fps. Cap it so each server process stays lean.
try:
    cv2.setNumThreads(int(os.environ.get("MCP_CAMERA4SCREEN_CV_THREADS", "4")))
except Exception:
    pass

from . import __version__
from .autotune import auto_tune as _autotune_run
from .camera import CameraError, capture_frame, list_video_devices
from .color import (
    ColorSwatch,
    ColorProfile,
    apply_color_profile,
    color_correct_screen,
    estimate_auto_profile,
    fit_color_profile,
    fit_color_profile_from_swatches,
    generate_calibration_chart,
)
from .controls import (
    ControlError,
    LCD_PRESET,
    get_value,
    list_controls,
    set_many,
    set_value,
)
from .detector import DetectionError, annotate, detect_screen, frame_looks_blanked, score_screen
from .live import LiveStream
from .preview import PreviewServer, find_free_port
from .state import (
    clear_color_profile,
    get_color_profile,
    get_remembered_camera,
    remember_camera,
    remember_color_profile,
)

mcp = FastMCP("mcp-camera4screen")

_preview: PreviewServer | None = None
_active_camera_index: int | None = None
_live = LiveStream()
_warp_cache: dict[str, Any] | None = None
_warp_lock = threading.Lock()

# Cap how often the live thread pushes to the preview HTTP server. At
# native res (e.g. 3264x2448 @ 30 fps) doing a JPEG encode + warp on every
# frame burns hundreds of % CPU. The browser only polls at ~7 fps anyway,
# so anything faster is wasted work.
_PREVIEW_FPS = 10.0
_PREVIEW_MIN_INTERVAL = 1.0 / _PREVIEW_FPS
_PREVIEW_MAX_WIDTH = 1280
_last_preview_push: float = 0.0

# A browser viewing the preview polls images + status every ~150 ms. If we
# haven't been polled within this window, nobody is watching and the live
# thread should stop decoding (it keeps the camera open + buffers drained, so
# the next capture is still fast). Generous enough to ride out a tab switch or
# a brief network hiccup without flapping.
_PREVIEW_IDLE_TIMEOUT = 3.0


def _downscale_for_preview(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= _PREVIEW_MAX_WIDTH:
        return frame
    scale = _PREVIEW_MAX_WIDTH / float(w)
    return cv2.resize(
        frame,
        (_PREVIEW_MAX_WIDTH, max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _current_color_profile() -> ColorProfile | None:
    saved = get_color_profile()
    if saved is None:
        return None
    return ColorProfile.from_dict(saved)


def _render_screen_for_output(warped: np.ndarray) -> np.ndarray:
    return color_correct_screen(warped, _current_color_profile())


def _render_screen_for_preview(warped: np.ndarray, cached_profile: ColorProfile | None) -> np.ndarray:
    """Apply a *pre-computed* profile to a live-preview warped frame.

    The live thread runs at _DECODE_FPS so this is called ~10 Hz on a multi-MP
    image. `color_correct_screen` falls back to `estimate_auto_profile` when no
    profile is supplied, which runs `numpy.percentile` over the whole image —
    that's the bottleneck py-spy flagged. By reusing the profile that
    `capture_screen` computed once, we cut the per-frame work to the cheap
    `apply_color_profile` path (no quantile / sort).
    """
    if cached_profile is None:
        return warped
    return apply_color_profile(warped, cached_profile)


def _ensure_preview() -> PreviewServer:
    global _preview
    if _preview is not None:
        return _preview
    requested_port = int(os.environ.get("MCP_CAMERA4SCREEN_PORT", "8765"))
    host = os.environ.get("MCP_CAMERA4SCREEN_HOST", "127.0.0.1")
    try:
        _preview = PreviewServer(host=host, port=requested_port)
        _preview.start()
    except RuntimeError:
        port = find_free_port(requested_port + 1, requested_port + 50)
        _preview = PreviewServer(host=host, port=port)
        _preview.start()
    _preview.store.set_status(f"preview ready at {_preview.url}")
    return _preview


def _encode(image, fmt: str = "png", quality: int = 90) -> Image:
    ext = ".png" if fmt == "png" else ".jpg"
    params: list[int] = []
    if fmt == "jpeg":
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    ok, buf = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError("failed to encode image")
    mime = "png" if fmt == "png" else "jpeg"
    return Image(data=buf.tobytes(), format=mime)


def _on_live_frame(frame: np.ndarray) -> None:
    """Live thread callback: push raw, re-apply cached warp for rectified.

    Throttled to _PREVIEW_FPS and downscaled to _PREVIEW_MAX_WIDTH before
    encoding — the live thread runs at the camera's native rate (e.g. 30 fps
    at 3264x2448) which would otherwise burn hundreds of % CPU on JPEG encode
    and warp work that the browser never sees.

    Intentionally does NOT touch the "debug" slot — the detected-corners image
    is pinned to whichever frame was used when the corners were last identified.
    """
    global _last_preview_push
    if _preview is None:
        return
    now = time.monotonic()
    if now - _last_preview_push < _PREVIEW_MIN_INTERVAL:
        return
    _last_preview_push = now

    _preview.store.set("raw", _downscale_for_preview(frame))
    with _warp_lock:
        cache = _warp_cache
    if cache is None:
        return
    try:
        det = detect_screen(
            frame,
            manual_corners=cache["corners"],
            output_width=cache["output_width"],
            output_height=cache["output_height"],
            margin_ratio=cache["margin_ratio"],
            rotation_degrees=cache["rotation_degrees"],
            flip_horizontal=cache["flip_horizontal"],
            flip_vertical=cache["flip_vertical"],
        )
        _preview.store.set(
            "warped",
            _downscale_for_preview(
                _render_screen_for_preview(det.warped, cache.get("color_profile"))
            ),
        )
    except DetectionError:
        pass


def _preview_viewer_active() -> bool:
    """True while a browser is actively polling the preview page.

    Drives the live thread's decode gate: when no one is watching (and no
    capture is requesting fresh frames), the thread stops decoding MJPG so an
    idle, unwatched server doesn't burn CPU continuously decoding + encoding.
    """
    if _preview is None:
        return False
    return _preview.store.seconds_since_access() < _PREVIEW_IDLE_TIMEOUT


def _ensure_live(idx: int) -> bool:
    _ensure_preview()
    _live.set_on_frame(_on_live_frame)
    _live.set_want_decode(_preview_viewer_active)
    return _live.switch_to(idx)


def _release_live() -> None:
    _live.stop()
    if _preview is not None:
        _preview.store.set_status("camera closed")


def _grab(idx: int, fresh: bool = False) -> np.ndarray:
    """Return a frame from the live stream, switching if needed."""
    if _live.index != idx:
        if not _ensure_live(idx):
            raise CameraError(
                f"could not start live stream on /dev/video{idx} "
                f"({_live.last_error or 'unknown error'})"
            )
    if fresh:
        f = _live.next_fresh_frame(timeout=2.0)
    else:
        # The decode gate may have idled the loop, leaving `latest()` stale.
        # Pull a fresh frame unless the cached one is genuinely recent.
        if _live.latest() is None or _live.latest_age() > 1.0:
            f = _live.next_fresh_frame(timeout=2.0)
        else:
            f = _live.latest()
    if f is None:
        raise CameraError(
            f"live stream has no frames from /dev/video{idx} "
            f"({_live.last_error or 'no error'})"
        )
    return f


@dataclass
class _Score:
    index: int
    name: str
    device: str
    streamable: bool
    score: float
    detail: str


def _probe_all() -> list[_Score]:
    """Open every /dev/video* and score the frame for screen-likeness.

    Stops the live stream first so the per-device probes don't race against it,
    and leaves the live stream stopped — the caller restarts it for the winner.
    """
    _live.stop()
    infos = list_video_devices(probe=True)
    results: list[_Score] = []
    for info in infos:
        if not info.streamable:
            results.append(
                _Score(
                    index=info.index,
                    name=info.name,
                    device=info.device,
                    streamable=False,
                    score=0.0,
                    detail=info.error or "no frames",
                )
            )
            continue
        try:
            frame = capture_frame(info.index)
            score = score_screen(frame)
            results.append(
                _Score(
                    index=info.index,
                    name=info.name,
                    device=info.device,
                    streamable=True,
                    score=score,
                    detail=f"{frame.shape[1]}x{frame.shape[0]}",
                )
            )
        except CameraError as exc:
            results.append(
                _Score(
                    index=info.index,
                    name=info.name,
                    device=info.device,
                    streamable=False,
                    score=0.0,
                    detail=f"capture error: {exc}",
                )
            )
    return results


def _restore_persisted_camera() -> int | None:
    """Try to restore the last-used camera from on-disk state.

    Prefer matching by friendly name (stable across replug / renumbering);
    fall back to the saved index only if no current device matches the name.
    Returns the resolved index, or None if no usable match.
    """
    saved_idx, saved_name = get_remembered_camera()
    if saved_idx is None and saved_name is None:
        return None
    infos = list_video_devices(probe=True)
    if saved_name:
        for info in infos:
            if info.streamable and info.name == saved_name:
                return info.index
    if saved_idx is not None:
        for info in infos:
            if info.streamable and info.index == saved_idx:
                return info.index
    return None


def _remember_active(idx: int) -> None:
    """Persist the active camera, looking up its friendly name first."""
    name = ""
    for info in list_video_devices(probe=False):
        if info.index == idx:
            name = info.name
            break
    try:
        remember_camera(idx, name)
    except Exception:
        pass


def _live_frame_is_blanked(timeout: float = 1.0) -> bool:
    """True if the current live frame is from a blanked sensor.

    Used to detect the "shutter closed / lens cap on / unpowered" case so
    we can auto-fall-through to a different camera. Waits briefly because
    the live thread may not have decoded its first frame yet.
    """
    _live.wait_for_frame(timeout=timeout)
    sample = _live.latest()
    if sample is None:
        return True
    return frame_looks_blanked(sample)


def _resolve_camera_index(camera_index: int | None) -> int:
    """Pick which camera to use this call, and make sure live is running for it.

    Cascade: explicit arg → in-memory cache → on-disk state → `_probe_all()`
    winner → 0. Crucially: after the live stream is up, we sample a frame
    and check if the sensor is blanked (shuttered / capped / unpowered). If
    so, we fall through to `_probe_all()` and switch to a non-blanked
    camera. This is what stops the server from silently spending minutes
    on a useless dark feed when there's another working camera attached.
    The auto-switch only fires when the caller did NOT pin a specific
    `camera_index` — explicit selection wins.
    """
    global _active_camera_index, _warp_cache
    target: int
    if camera_index is not None:
        target = camera_index
    elif _active_camera_index is not None:
        target = _active_camera_index
    else:
        restored = _restore_persisted_camera()
        if restored is not None:
            target = restored
            _active_camera_index = target
        else:
            scored = _probe_all()
            streamable = [s for s in scored if s.streamable and s.score > 0.0]
            if not streamable:
                _active_camera_index = 0
                target = 0
            else:
                streamable.sort(key=lambda s: (s.score, -s.index), reverse=True)
                target = streamable[0].index
                _active_camera_index = target

    if _live.index != target:
        with _warp_lock:
            _warp_cache = None
        _ensure_live(target)

    # Auto-fall-through for the "shutter closed" / blanked-sensor case. Only
    # when the caller didn't pin a camera explicitly — an explicit pick
    # always wins even if it's dark (the caller may be debugging).
    if camera_index is None and _live_frame_is_blanked():
        if _preview is not None:
            _preview.store.set_status(
                f"camera{target} appears blanked (shutter/cap?); probing alternatives"
            )
        scored = _probe_all()
        candidates = [
            s for s in scored
            if s.streamable and s.score > 0.0 and s.index != target
        ]
        if candidates:
            candidates.sort(key=lambda s: (s.score, -s.index), reverse=True)
            target = candidates[0].index
            _active_camera_index = target
            with _warp_lock:
                _warp_cache = None
            _ensure_live(target)
            if _preview is not None:
                _preview.store.set_status(
                    f"auto-switched to camera{target} ({candidates[0].name!r}) "
                    f"score={candidates[0].score:.3f}"
                )

    changed = _active_camera_index != target
    _active_camera_index = target
    if changed:
        _remember_active(target)
    return target


@dataclass
class _CaptureResult:
    index: int
    frame: np.ndarray
    detection_frame: np.ndarray
    det: Any


def _detect_screen_capture(
    camera_index: CameraIndex,
    output_width: int | None,
    output_height: int | None,
    margin_ratio: float,
    rotation_degrees: int,
    flip_horizontal: bool,
    flip_vertical: bool,
    min_area_ratio: float,
    manual_corners: Corners,
    auto_tune: bool,
) -> _CaptureResult:
    preview = _ensure_preview()
    idx = _resolve_camera_index(camera_index)

    if auto_tune and manual_corners is None:
        try:
            _autotune_run(
                idx,
                get_frame=lambda: _grab(idx, fresh=True),
                tune_focus=False,
                exposure_iters=10,
            )
        except (CameraError, ControlError) as exc:
            preview.store.set_status(f"camera{idx} bootstrap-tune skipped: {exc}")

    frame = _grab(idx, fresh=True)
    det = detect_screen(
        frame,
        min_area_ratio=min_area_ratio,
        output_width=output_width,
        output_height=output_height,
        manual_corners=manual_corners,
        margin_ratio=margin_ratio,
        rotation_degrees=rotation_degrees,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
    )
    detection_frame = frame

    if auto_tune and manual_corners is None:
        h, w = frame.shape[:2]
        lcd_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(lcd_mask, det.corners.astype(np.int32), 255)
        try:
            # ROI pass also revalidates focus on the *actual* LCD area so a
            # stale calibration (different distance/scene) gets corrected on
            # every capture. _validate_focus is the cheap path (~1 s when
            # already in focus, falls back to a full sweep otherwise).
            _autotune_run(
                idx,
                get_frame=lambda: _grab(idx, fresh=True),
                tune_focus=True,
                exposure_iters=10,
                lcd_mask=lcd_mask,
            )
        except (CameraError, ControlError) as exc:
            preview.store.set_status(f"camera{idx} ROI-tune skipped: {exc}")
        try:
            frame = _grab(idx, fresh=True)
        except CameraError:
            pass
        try:
            det = detect_screen(
                frame,
                min_area_ratio=min_area_ratio,
                output_width=output_width,
                output_height=output_height,
                manual_corners=None,
                margin_ratio=margin_ratio,
                rotation_degrees=rotation_degrees,
                flip_horizontal=flip_horizontal,
                flip_vertical=flip_vertical,
            )
            detection_frame = frame
        except DetectionError:
            pass

    return _CaptureResult(index=idx, frame=frame, detection_frame=detection_frame, det=det)


def _cached_capture_matches(
    idx: int,
    output_width: int | None,
    output_height: int | None,
    margin_ratio: float,
    rotation_degrees: int,
    flip_horizontal: bool,
    flip_vertical: bool,
    manual_corners: Corners,
) -> bool:
    if manual_corners is not None:
        return False
    with _warp_lock:
        cache = _warp_cache
    if cache is None or cache.get("camera_index") != idx:
        return False
    return (
        cache.get("requested_output_width") == output_width
        and cache.get("requested_output_height") == output_height
        and cache.get("requested_margin_ratio") == margin_ratio
        and cache.get("rotation_degrees") == rotation_degrees
        and cache.get("flip_horizontal") == flip_horizontal
        and cache.get("flip_vertical") == flip_vertical
    )


def _capture_with_cached_warp(idx: int) -> tuple[np.ndarray, np.ndarray]:
    with _warp_lock:
        cache = None if _warp_cache is None else dict(_warp_cache)
    if cache is None:
        raise DetectionError("no cached screen detection")
    frame = _grab(idx, fresh=True)
    det = detect_screen(
        frame,
        manual_corners=cache["corners"],
        output_width=cache["output_width"],
        output_height=cache["output_height"],
        margin_ratio=0.0,
        rotation_degrees=cache["rotation_degrees"],
        flip_horizontal=cache["flip_horizontal"],
        flip_vertical=cache["flip_vertical"],
    )
    return frame, det.warped


def _establish_warp(
    idx: int,
    output_width: int | None,
    output_height: int | None,
    margin_ratio: float,
    rotation_degrees: int,
    flip_horizontal: bool,
    flip_vertical: bool,
    min_area_ratio: float,
    manual_corners,
    auto_tune: bool,
) -> _CaptureResult:
    """Detect (+ optionally autotune) once and populate `_warp_cache`.

    Shared by `capture_screen` and `capture_burst`. Drops the previous warp
    first so the live thread doesn't keep re-applying a stale warp + colour
    profile to every decoded frame during autotune (that work starves
    autotune's fresh-frame requests). Leaves the cache populated so
    subsequent `_capture_with_cached_warp` calls are cheap.
    """
    global _warp_cache
    with _warp_lock:
        _warp_cache = None
    res = _detect_screen_capture(
        camera_index=idx,
        output_width=output_width,
        output_height=output_height,
        margin_ratio=margin_ratio,
        rotation_degrees=rotation_degrees,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
        min_area_ratio=min_area_ratio,
        manual_corners=manual_corners,
        auto_tune=auto_tune,
    )
    det = res.det
    cached_profile = _current_color_profile()
    if cached_profile is None:
        cached_profile = estimate_auto_profile(det.warped)
    with _warp_lock:
        _warp_cache = {
            "camera_index": idx,
            "corners": det.corners.tolist(),
            "output_width": det.output_size[0],
            "output_height": det.output_size[1],
            "margin_ratio": 0.0,
            "requested_output_width": output_width,
            "requested_output_height": output_height,
            "requested_margin_ratio": margin_ratio,
            "rotation_degrees": rotation_degrees,
            "flip_horizontal": flip_horizontal,
            "flip_vertical": flip_vertical,
            "color_profile": cached_profile,
        }
    return res


class ColorSwatchInput(BaseModel):
    x: float = Field(ge=0.0, le=1.0, description="Left edge in rectified-image normalized coordinates")
    y: float = Field(ge=0.0, le=1.0, description="Top edge in rectified-image normalized coordinates")
    width: float = Field(gt=0.0, le=1.0, description="Width in rectified-image normalized coordinates")
    height: float = Field(gt=0.0, le=1.0, description="Height in rectified-image normalized coordinates")
    rgb: list[int] = Field(min_length=3, max_length=3, description="Expected sRGB color as [R, G, B] in 0..255")
    label: str = Field(default="", description="Optional label for logging")


CameraIndex = Annotated[
    int | None,
    Field(
        default=None,
        ge=0,
        description=(
            "USB camera index, e.g. 0 for /dev/video0. "
            "Omit to use the current active camera (auto-selected on first use)."
        ),
    ),
]
Corners = Annotated[
    list[list[float]] | None,
    Field(
        default=None,
        description=(
            "Optional 4x2 manual corners [[x,y], ...] in raw-frame pixel space. "
            "Overrides auto-detection. Order does not matter — they are re-sorted "
            "to TL, TR, BR, BL."
        ),
    ),
]


@mcp.tool()
def capture_screen(
    camera_index: CameraIndex = None,
    output_width: Annotated[int | None, Field(ge=16, le=8192, description="Force output width in pixels")] = None,
    output_height: Annotated[int | None, Field(ge=16, le=8192, description="Force output height in pixels")] = None,
    margin_ratio: Annotated[float, Field(ge=-0.5, le=0.5, description="Crop inside (positive) or extend beyond (negative) the detected quad, as a fraction toward the centroid")] = 0.0,
    rotation_degrees: Annotated[int, Field(description="Rotate result. Multiples of 90 are exact; other values use affine rotation.")] = 0,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    min_area_ratio: Annotated[float, Field(ge=0.0, le=1.0, description="Minimum detected quad area as a fraction of the frame")] = 0.05,
    manual_corners: Corners = None,
    image_format: Annotated[str, Field(pattern="^(png|jpeg)$")] = "png",
    jpeg_quality: Annotated[int, Field(ge=1, le=100)] = 90,
    auto_tune: Annotated[bool, Field(description="Closed-loop tune exposure, WB and saturation before detection. Adds ~1s. Set False to use whatever the camera is currently configured for.")] = True,
    refresh_detection: Annotated[bool, Field(description="Re-detect the screen and refresh the cached warp. Default false: reuse the last detection if available.")] = False,
) -> Image:
    """Detect the LCD screen, rectify it, cache the warp for live preview, and
    return the rectified image. Subsequent live frames will be rectified with
    the same warp until the camera changes or this tool is called again.

    With auto_tune=True (default) the tuner runs a parameterless ETTR
    exposure search (push to the brightest value that doesn't clip),
    closed-loop white-balance, and closed-loop saturation peak — no
    "brightness target" knob to set; the optimum is determined by the
    scene. If the result is wrong the right fix is the algorithm, not a
    different number.
    """
    global _warp_cache
    preview = _ensure_preview()
    idx = _resolve_camera_index(camera_index)
    if not refresh_detection and _cached_capture_matches(
        idx=idx,
        output_width=output_width,
        output_height=output_height,
        margin_ratio=margin_ratio,
        rotation_degrees=rotation_degrees,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
        manual_corners=manual_corners,
    ):
        try:
            frame, warped = _capture_with_cached_warp(idx)
        except (CameraError, DetectionError) as exc:
            preview.store.set_status(f"camera{idx} cached capture failed: {exc}")
            raise
        corrected = _render_screen_for_output(warped)
        preview.store.set("warped", corrected)
        preview.store.set_status(f"camera{idx} OK cached warp")
        return _encode(corrected, image_format, jpeg_quality)

    try:
        res = _establish_warp(
            idx=idx,
            output_width=output_width,
            output_height=output_height,
            margin_ratio=margin_ratio,
            rotation_degrees=rotation_degrees,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical,
            min_area_ratio=min_area_ratio,
            manual_corners=manual_corners,
            auto_tune=auto_tune,
        )
    except CameraError as exc:
        preview.store.set_status(f"camera error: {exc}")
        raise
    except DetectionError as exc:
        preview.store.set_status(f"detection failed: {exc}")
        raise

    det = res.det
    detection_frame = res.detection_frame

    corrected = _render_screen_for_output(det.warped)
    preview.store.set("warped", corrected)
    # Debug overlay shows corners on the detection-time frame (which is the
    # bright "easy-to-detect" exposure) so it's obvious where the algorithm
    # found the LCD edge.
    preview.store.set("debug", annotate(detection_frame, det))
    preview.store.set_status(
        f"camera{idx} OK {det.source} {det.output_size[0]}x{det.output_size[1]} "
        f"rot={rotation_degrees} margin={margin_ratio}"
    )
    return _encode(corrected, image_format, jpeg_quality)


@mcp.tool()
def capture_burst(
    camera_index: CameraIndex = None,
    count: Annotated[int, Field(ge=2, le=30, description="Number of rectified frames to capture in the burst")] = 5,
    interval_ms: Annotated[int, Field(ge=0, le=10000, description="Delay between consecutive frames in milliseconds. 0 = as fast as the decode loop delivers fresh frames.")] = 200,
    output_width: Annotated[int | None, Field(ge=16, le=8192, description="Force output width in pixels")] = None,
    output_height: Annotated[int | None, Field(ge=16, le=8192, description="Force output height in pixels")] = None,
    margin_ratio: Annotated[float, Field(ge=-0.5, le=0.5, description="Crop inside (positive) or extend beyond (negative) the detected quad, as a fraction toward the centroid")] = 0.0,
    rotation_degrees: Annotated[int, Field(description="Rotate result. Multiples of 90 are exact; other values use affine rotation.")] = 0,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    min_area_ratio: Annotated[float, Field(ge=0.0, le=1.0, description="Minimum detected quad area as a fraction of the frame")] = 0.05,
    manual_corners: Corners = None,
    image_format: Annotated[str, Field(pattern="^(png|jpeg)$")] = "jpeg",
    jpeg_quality: Annotated[int, Field(ge=1, le=100)] = 85,
    auto_tune: Annotated[bool, Field(description="Run the closed-loop exposure/WB/saturation/focus tune once before the burst. The same tuned settings and warp are reused for every frame.")] = True,
    refresh_detection: Annotated[bool, Field(description="Re-detect the screen and refresh the cached warp before bursting. Default false: reuse the last detection if available.")] = False,
):
    """Capture a rapid burst of `count` rectified screen images.

    Detection (and the auto-tune, if enabled) runs ONCE up front to fix the
    perspective warp and camera settings; then the cached warp is re-applied
    to `count` successive fresh frames spaced `interval_ms` apart. This is the
    way to capture motion / transitions / animation on the LCD without paying
    the ~1 s detect+tune cost per frame.

    Returns the frames as a list of images (JPEG by default to keep the
    response small). Defaults to jpeg quality 85; raise `count` with care —
    every frame is embedded in the response.
    """
    preview = _ensure_preview()
    idx = _resolve_camera_index(camera_index)

    if refresh_detection or not _cached_capture_matches(
        idx=idx,
        output_width=output_width,
        output_height=output_height,
        margin_ratio=margin_ratio,
        rotation_degrees=rotation_degrees,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
        manual_corners=manual_corners,
    ):
        try:
            _establish_warp(
                idx=idx,
                output_width=output_width,
                output_height=output_height,
                margin_ratio=margin_ratio,
                rotation_degrees=rotation_degrees,
                flip_horizontal=flip_horizontal,
                flip_vertical=flip_vertical,
                min_area_ratio=min_area_ratio,
                manual_corners=manual_corners,
                auto_tune=auto_tune,
            )
        except CameraError as exc:
            preview.store.set_status(f"camera{idx} burst setup failed: {exc}")
            raise
        except DetectionError as exc:
            preview.store.set_status(f"burst detection failed: {exc}")
            raise

    images: list[Image] = []
    last_corrected = None
    for i in range(count):
        if i > 0 and interval_ms > 0:
            time.sleep(interval_ms / 1000.0)
        try:
            _, warped = _capture_with_cached_warp(idx)
        except (CameraError, DetectionError) as exc:
            preview.store.set_status(f"camera{idx} burst stopped at {i}/{count}: {exc}")
            break
        last_corrected = _render_screen_for_output(warped)
        images.append(_encode(last_corrected, image_format, jpeg_quality))

    if not images:
        raise CameraError(f"camera{idx} burst produced no frames")
    if last_corrected is not None:
        preview.store.set("warped", last_corrected)
    preview.store.set_status(
        f"camera{idx} burst {len(images)}/{count} interval={interval_ms}ms"
    )
    return images


@mcp.tool()
def capture_raw(
    camera_index: CameraIndex = None,
    image_format: Annotated[str, Field(pattern="^(png|jpeg)$")] = "jpeg",
    jpeg_quality: Annotated[int, Field(ge=1, le=100)] = 85,
) -> Image:
    """Return the most recent live frame without detection or warping."""
    preview = _ensure_preview()
    idx = _resolve_camera_index(camera_index)
    frame = _grab(idx, fresh=False)
    preview.store.set_status(f"camera{idx} raw capture")
    return _encode(frame, image_format, jpeg_quality)


@mcp.tool()
def open_camera(
    camera_index: CameraIndex = None,
) -> str:
    """Open the selected camera and keep it owned by this server."""
    idx = _resolve_camera_index(camera_index)
    if _live.index == idx and _live.latest() is not None:
        frame = _live.latest()
        return (
            f"camera{idx} already open; live "
            f"{frame.shape[1]}x{frame.shape[0]}" if frame is not None else f"camera{idx} already open"
        )
    ok = _ensure_live(idx)
    if not ok:
        return f"camera{idx} open failed: {_live.last_error or 'no frames'}"
    preview = _ensure_preview()
    preview.store.set_status(f"camera{idx} opened")
    frame = _live.latest()
    return (
        f"camera{idx} opened; live "
        f"{frame.shape[1]}x{frame.shape[0]}" if frame is not None else f"camera{idx} opened"
    )


@mcp.tool()
def close_camera() -> str:
    """Release the currently open camera so other processes can use it."""
    idx = _live.index if _live.index is not None else _active_camera_index
    if _live.index is None:
        return "camera already closed"
    _release_live()
    return f"camera{idx} closed"


@mcp.tool()
def capture_debug(
    camera_index: CameraIndex = None,
    min_area_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.05,
    manual_corners: Corners = None,
) -> Image:
    """Return a freshly captured frame with the detected quad drawn on top."""
    preview = _ensure_preview()
    idx = _resolve_camera_index(camera_index)
    frame = _grab(idx, fresh=True)
    try:
        det = detect_screen(
            frame,
            min_area_ratio=min_area_ratio,
            manual_corners=manual_corners,
        )
    except DetectionError as exc:
        preview.store.set_status(f"camera{idx} debug: {exc}")
        return _encode(frame, "jpeg", 85)
    debug = annotate(frame, det)
    preview.store.set("debug", debug)
    preview.store.set_status(f"camera{idx} debug {det.source}")
    return _encode(debug, "jpeg", 85)


@mcp.tool()
def list_cameras() -> str:
    """List /dev/video* devices with friendly names and stream status.

    The active (last-selected or auto-picked) camera is marked with [*].
    Calling this stops the live thread to probe devices, then resumes it.
    """
    scored = _probe_all()
    if _active_camera_index is not None:
        _ensure_live(_active_camera_index)
    if not scored:
        return "(no /dev/video* nodes found)"
    lines: list[str] = []
    for s in scored:
        active = " [*]" if _active_camera_index == s.index else ""
        if s.streamable:
            lines.append(
                f"index={s.index}{active} {s.name!r} {s.device} "
                f"{s.detail} score={s.score:.3f} STREAMABLE"
            )
        else:
            lines.append(
                f"index={s.index}{active} {s.name!r} {s.device} "
                f"UNUSABLE ({s.detail})"
            )
    return "\n".join(lines)


@mcp.tool()
def select_camera(
    camera_index: Annotated[int, Field(ge=0, description="Pin this index as the active camera")],
) -> str:
    """Pin a camera index as the active one for subsequent capture_* calls."""
    global _active_camera_index, _warp_cache
    with _warp_lock:
        _warp_cache = None
    ok = _ensure_live(camera_index)
    if not ok:
        return f"camera{camera_index} not usable: {_live.last_error or 'no frames'}"
    _active_camera_index = camera_index
    _remember_active(camera_index)
    preview = _ensure_preview()
    preview.store.set_status(f"camera{camera_index} selected")
    f = _live.latest()
    return (
        f"camera{camera_index} selected; live "
        f"{f.shape[1]}x{f.shape[0]}" if f is not None else f"camera{camera_index} selected"
    )


@mcp.tool()
def auto_select_camera() -> str:
    """Probe every streamable USB camera, score for screen-likeness, pin the winner."""
    global _active_camera_index, _warp_cache
    with _warp_lock:
        _warp_cache = None
    scored = _probe_all()
    if not scored:
        return "(no /dev/video* nodes found)"
    streamable = [s for s in scored if s.streamable]
    if not streamable:
        return "no streamable cameras\n" + "\n".join(
            f"  index={s.index} {s.name!r} {s.detail}" for s in scored
        )
    streamable.sort(key=lambda s: (s.score, -s.index), reverse=True)
    winner = streamable[0]
    _active_camera_index = winner.index
    _ensure_live(winner.index)
    _remember_active(winner.index)

    preview = _ensure_preview()
    preview.store.set_status(
        f"auto-selected camera{winner.index} ({winner.name!r}) score={winner.score:.3f}"
    )
    lines = [f"selected camera{winner.index} {winner.name!r} score={winner.score:.3f}", "scores:"]
    for s in scored:
        tag = " <- picked" if s.index == winner.index else ""
        if s.streamable:
            lines.append(f"  index={s.index} {s.name!r} score={s.score:.3f} {s.detail}{tag}")
        else:
            lines.append(f"  index={s.index} {s.name!r} unstreamable: {s.detail}")
    return "\n".join(lines)


@mcp.tool()
def get_camera_controls(camera_index: CameraIndex = None) -> str:
    """Show current values of all V4L2 controls for the camera."""
    idx = _resolve_camera_index(camera_index)
    try:
        ctrls = list_controls(idx)
    except ControlError as exc:
        return f"camera{idx}: {exc}"
    lines = [f"camera{idx} controls:"]
    for c in ctrls:
        rng = f"[{c.minimum}..{c.maximum}]" if c.minimum is not None else ""
        flags = f" {c.flags}" if c.flags else ""
        lines.append(f"  {c.name:36s} = {c.value} default={c.default} {rng}{flags}")
    return "\n".join(lines)


@mcp.tool()
def set_camera_control(
    name: Annotated[str, Field(description="V4L2 control name, e.g. exposure_time_absolute, focus_absolute, brightness, contrast, white_balance_automatic, sharpness")],
    value: int,
    camera_index: CameraIndex = None,
) -> str:
    """Set one V4L2 camera control. See get_camera_controls() for available names."""
    idx = _resolve_camera_index(camera_index)
    try:
        set_value(idx, name, value)
        actual = get_value(idx, name)
    except ControlError as exc:
        return f"camera{idx} {name} set failed: {exc}"
    return f"camera{idx} {name} = {actual}"


@mcp.tool()
def set_exposure(
    exposure: Annotated[int | None, Field(ge=1, description="Manual exposure time (raw v4l2 units). Higher = brighter. Pass null to enable auto.")] = None,
    camera_index: CameraIndex = None,
) -> str:
    """Lock exposure to a manual value, or pass exposure=null to re-enable auto."""
    idx = _resolve_camera_index(camera_index)
    try:
        if exposure is None:
            set_value(idx, "auto_exposure", 3)
            return f"camera{idx} auto_exposure on"
        set_many(idx, {"auto_exposure": 1, "exposure_time_absolute": int(exposure)})
        actual = get_value(idx, "exposure_time_absolute")
        return f"camera{idx} exposure (manual) = {actual}"
    except ControlError as exc:
        return f"camera{idx} set_exposure failed: {exc}"


@mcp.tool()
def set_focus(
    focus: Annotated[int | None, Field(ge=0, description="Manual focus distance (camera-specific units, often 0–24 or 0–255). Pass null to re-enable autofocus.")] = None,
    camera_index: CameraIndex = None,
) -> str:
    """Lock focus to a manual value, or pass focus=null to re-enable autofocus."""
    idx = _resolve_camera_index(camera_index)
    try:
        if focus is None:
            set_value(idx, "focus_automatic_continuous", 1)
            return f"camera{idx} autofocus on"
        set_many(idx, {"focus_automatic_continuous": 0, "focus_absolute": int(focus)})
        actual = get_value(idx, "focus_absolute")
        return f"camera{idx} focus (manual) = {actual}"
    except ControlError as exc:
        return f"camera{idx} set_focus failed: {exc}"


@mcp.tool()
def set_brightness(
    brightness: Annotated[int, Field(description="Camera brightness control, signed (e.g. -64..64 on UVC).")] = 0,
    camera_index: CameraIndex = None,
) -> str:
    """Adjust the camera's brightness control."""
    idx = _resolve_camera_index(camera_index)
    try:
        set_value(idx, "brightness", int(brightness))
        actual = get_value(idx, "brightness")
        return f"camera{idx} brightness = {actual}"
    except ControlError as exc:
        return f"camera{idx} set_brightness failed: {exc}"


@mcp.tool()
def auto_tune_camera(
    camera_index: CameraIndex = None,
    tune_focus: bool = True,
) -> str:
    """Closed-loop tune exposure (ETTR), white balance and saturation for the
    active camera. Parameterless: the optimum is determined by the scene.
    """
    idx = _resolve_camera_index(camera_index)
    get_frame = lambda: _grab(idx, fresh=True)
    try:
        res = _autotune_run(
            idx,
            get_frame=get_frame,
            tune_focus=tune_focus,
        )
    except ControlError as exc:
        return f"camera{idx} auto-tune failed: {exc}"
    preview = _ensure_preview()
    preview.store.set_status(
        f"camera{idx} auto-tuned exp={res.exposure} focus={res.focus} "
        f"clip={res.clipping_pct:.2f}% p99={res.bright_p99} sharp={res.sharpness:.0f}"
    )
    lines = [
        f"camera{idx} tuned: exposure={res.exposure} focus={res.focus} "
        f"clipping={res.clipping_pct:.2f}% p99={res.bright_p99} "
        f"sharpness={res.sharpness:.0f}",
        "trace:",
    ]
    lines.extend(f"  {n}" for n in res.notes)
    return "\n".join(lines)


@mcp.tool()
def apply_lcd_preset(camera_index: CameraIndex = None) -> str:
    """Apply a sensible static preset for capturing a backlit LCD."""
    idx = _resolve_camera_index(camera_index)
    try:
        actual = set_many(idx, dict(LCD_PRESET))
    except ControlError as exc:
        return f"camera{idx} preset failed: {exc}"
    return f"camera{idx} preset applied:\n" + "\n".join(
        f"  {k} = {v}" for k, v in actual.items()
    )


@mcp.tool()
def preview_url() -> str:
    """Return the URL of the live preview page. Open it in a browser to watch."""
    preview = _ensure_preview()
    return (
        f"{preview.url}\n"
        "Open this in a browser. Raw and rectified panels update live; "
        "the detected-corners panel stays pinned to the frame from which "
        "the corners were last identified."
    )


@mcp.tool()
def generate_color_calibration_chart_file(
    output_path: Annotated[str | None, Field(description="Where to write the PNG chart. Omit to create a temp file.")] = None,
    cell_size: Annotated[int, Field(ge=64, le=512, description="Patch size in pixels")] = 160,
) -> str:
    """Write a full-screen calibration chart PNG for one-off colour profiling."""
    chart = generate_calibration_chart(cell_size=cell_size)
    if output_path is None:
        fd, output_path = tempfile.mkstemp(prefix="mcp-camera4screen-chart-", suffix=".png")
        os.close(fd)
    ok = cv2.imwrite(output_path, chart)
    if not ok:
        raise RuntimeError(f"failed to write calibration chart to {output_path}")
    return (
        f"{output_path}\n"
        "Open this PNG full-screen on the target display, then run calibrate_color_profile(). "
        "The chart must fill the LCD area that the camera sees."
    )


@mcp.tool()
def calibrate_color_profile(
    camera_index: CameraIndex = None,
    auto_tune: bool = True,
    min_area_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.05,
    allow_mixing: bool = False,
) -> str:
    """Capture a full-screen chart, fit a colour profile, and persist it."""
    preview = _ensure_preview()
    try:
        res = _detect_screen_capture(
            camera_index=camera_index,
            output_width=None,
            output_height=None,
            margin_ratio=0.0,
            rotation_degrees=0,
            flip_horizontal=False,
            flip_vertical=False,
            min_area_ratio=min_area_ratio,
            manual_corners=None,
            auto_tune=auto_tune,
        )
    except (CameraError, DetectionError) as exc:
        return f"color calibration failed: {exc}"

    try:
        profile, report = fit_color_profile(res.det.warped, allow_mixing=allow_mixing)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return f"color calibration failed while fitting chart: {exc}"

    remember_color_profile(profile.to_dict())
    corrected = _render_screen_for_output(res.det.warped)
    preview.store.set("warped", corrected)
    preview.store.set("debug", annotate(res.detection_frame, res.det))
    preview.store.set_status(
        f"camera{res.index} color calibrated gamma={report.gamma:.3f} "
        f"mae={report.mean_abs_error:.4f}"
    )
    return (
        f"camera{res.index} color profile saved\n"
        f"gamma={report.gamma:.3f} mean_abs_error={report.mean_abs_error:.4f} "
        f"max_abs_error={report.max_abs_error:.4f} patches={report.sampled_patches}"
    )


@mcp.tool()
def calibrate_color_from_swatches(
    swatches: list[ColorSwatchInput],
    camera_index: CameraIndex = None,
    auto_tune: bool = True,
    output_width: Annotated[int | None, Field(ge=16, le=8192)] = None,
    output_height: Annotated[int | None, Field(ge=16, le=8192)] = None,
    margin_ratio: Annotated[float, Field(ge=-0.5, le=0.5)] = 0.0,
    rotation_degrees: int = 0,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    min_area_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.05,
    manual_corners: Corners = None,
    allow_mixing: bool = False,
) -> str:
    """Fit a colour profile from caller-provided expected swatches.

    Each swatch is a rectangle in the *rectified* screen image, expressed in
    normalized coordinates (0..1). The caller also provides the expected sRGB
    colour for that rectangle, which lets an agent calibrate against UI it is
    already rendering.
    """
    preview = _ensure_preview()
    try:
        res = _detect_screen_capture(
            camera_index=camera_index,
            output_width=output_width,
            output_height=output_height,
            margin_ratio=margin_ratio,
            rotation_degrees=rotation_degrees,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical,
            min_area_ratio=min_area_ratio,
            manual_corners=manual_corners,
            auto_tune=auto_tune,
        )
    except (CameraError, DetectionError) as exc:
        return f"swatch calibration failed: {exc}"

    fit_swatches = [
        ColorSwatch(
            x=s.x,
            y=s.y,
            width=s.width,
            height=s.height,
            rgb=(int(s.rgb[0]), int(s.rgb[1]), int(s.rgb[2])),
            label=s.label,
        )
        for s in swatches
    ]
    try:
        profile, report = fit_color_profile_from_swatches(
            res.det.warped,
            fit_swatches,
            allow_mixing=allow_mixing,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        return f"swatch calibration failed while fitting profile: {exc}"

    remember_color_profile(profile.to_dict())
    corrected = _render_screen_for_output(res.det.warped)
    preview.store.set("warped", corrected)
    preview.store.set("debug", annotate(res.detection_frame, res.det))
    preview.store.set_status(
        f"camera{res.index} swatch-calibrated gamma={report.gamma:.3f} "
        f"mae={report.mean_abs_error:.4f}"
    )
    labels = ", ".join(s.label for s in swatches if s.label) or f"{len(swatches)} swatches"
    return (
        f"camera{res.index} swatch color profile saved from {labels}\n"
        f"gamma={report.gamma:.3f} mean_abs_error={report.mean_abs_error:.4f} "
        f"max_abs_error={report.max_abs_error:.4f} patches={report.sampled_patches}"
    )


@mcp.tool()
def color_profile_status() -> str:
    """Describe the currently stored colour profile, if any."""
    profile = _current_color_profile()
    if profile is None:
        return "no persisted color profile; capture_screen() is using automatic screen normalization"
    return (
        f"source={profile.source} gamma={profile.gamma:.3f} "
        f"gains={tuple(round(v, 4) for v in profile.gains)} "
        f"allow_mixing={profile.allow_mixing} "
        f"black={tuple(round(v, 4) for v in profile.black_point)} "
        f"white={tuple(round(v, 4) for v in profile.white_point)}"
    )


@mcp.tool()
def clear_color_profile_state() -> str:
    """Delete the persisted colour profile and fall back to automatic normalisation."""
    clear_color_profile()
    return "persisted color profile cleared"


def serve() -> None:
    _ensure_preview()
    mcp.run()


__all__ = ["mcp", "serve", "__version__"]
