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
from dataclasses import dataclass
from typing import Annotated, Any

import cv2
import numpy as np
from mcp.server.fastmcp import FastMCP, Image
from pydantic import Field

from . import __version__
from .autotune import auto_tune as _autotune_run
from .camera import CameraError, capture_frame, list_video_devices
from .controls import (
    ControlError,
    LCD_PRESET,
    get_value,
    list_controls,
    set_many,
    set_value,
)
from .detector import DetectionError, annotate, detect_screen, score_screen
from .live import LiveStream
from .preview import PreviewServer, find_free_port
from .state import get_remembered_camera, remember_camera

mcp = FastMCP("mcp-camera4screen")

_preview: PreviewServer | None = None
_active_camera_index: int | None = None
_live = LiveStream()
_warp_cache: dict[str, Any] | None = None
_warp_lock = threading.Lock()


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

    Intentionally does NOT touch the "debug" slot — the detected-corners image
    is pinned to whichever frame was used when the corners were last identified.
    """
    if _preview is None:
        return
    _preview.store.set("raw", frame)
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
        _preview.store.set("warped", det.warped)
    except DetectionError:
        pass


def _ensure_live(idx: int) -> bool:
    _ensure_preview()
    _live.set_on_frame(_on_live_frame)
    return _live.switch_to(idx)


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
        if _live.latest() is None:
            _live.wait_for_frame(timeout=2.0)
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


def _resolve_camera_index(camera_index: int | None) -> int:
    """Pick which camera to use this call, and make sure live is running for it."""
    global _active_camera_index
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
            streamable = [s for s in scored if s.streamable]
            if not streamable:
                _active_camera_index = 0
                target = 0
            else:
                streamable.sort(key=lambda s: (s.score, -s.index), reverse=True)
                target = streamable[0].index
                _active_camera_index = target
    if _live.index != target:
        global _warp_cache
        with _warp_lock:
            _warp_cache = None
        _ensure_live(target)
    changed = _active_camera_index != target
    _active_camera_index = target
    if changed:
        _remember_active(target)
    return target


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

    # Single-exposure flow:
    #   1. Quick "bootstrap" tune at the default target so the frame is in
    #      a sane brightness range for detection.
    #   2. Detect the LCD → we now know exactly where it is.
    #   3. Re-tune using that LCD region as the metric mask. WB uses pixels
    #      OUTSIDE the LCD (no contamination from coloured LCD content);
    #      exposure & saturation use pixels INSIDE.
    #   4. Re-detect on the final tuned frame in case the lighting helps
    #      tighten the corners; fall back to step 2's corners if it fails.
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

    try:
        frame = _grab(idx, fresh=True)
    except CameraError as exc:
        preview.store.set_status(f"camera{idx} error: {exc}")
        raise

    try:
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
    except DetectionError as exc:
        preview.store.set_status(f"camera{idx} detection failed: {exc}")
        raise

    detection_frame = frame

    # Step 3: re-tune with the actual LCD region as the metric mask.
    if auto_tune and manual_corners is None:
        h, w = frame.shape[:2]
        lcd_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(lcd_mask, det.corners.astype(np.int32), 255)
        try:
            _autotune_run(
                idx,
                get_frame=lambda: _grab(idx, fresh=True),
                tune_focus=False,
                exposure_iters=10,
                lcd_mask=lcd_mask,
            )
        except (CameraError, ControlError) as exc:
            preview.store.set_status(f"camera{idx} ROI-tune skipped: {exc}")
        try:
            frame = _grab(idx, fresh=True)
        except CameraError:
            pass
        # Step 4: re-detect on the final tuned frame; keep the new corners
        # if the detector still finds something plausible.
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

    # Cache the detected corners as the manual basis for re-warp on each live
    # frame. We store the *pre-margin* corners (det.corners is already
    # post-margin) so re-applying margin_ratio doesn't compound.
    with _warp_lock:
        _warp_cache = {
            "corners": det.corners.tolist(),
            "output_width": det.output_size[0],
            "output_height": det.output_size[1],
            "margin_ratio": 0.0,
            "rotation_degrees": rotation_degrees,
            "flip_horizontal": flip_horizontal,
            "flip_vertical": flip_vertical,
        }

    preview.store.set("warped", det.warped)
    # Debug overlay shows corners on the detection-time frame (which is the
    # bright "easy-to-detect" exposure) so it's obvious where the algorithm
    # found the LCD edge.
    preview.store.set("debug", annotate(detection_frame, det))
    preview.store.set_status(
        f"camera{idx} OK {det.source} {det.output_size[0]}x{det.output_size[1]} "
        f"rot={rotation_degrees} margin={margin_ratio}"
    )
    return _encode(det.warped, image_format, jpeg_quality)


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


def serve() -> None:
    _ensure_preview()
    mcp.run()


__all__ = ["mcp", "serve", "__version__"]
