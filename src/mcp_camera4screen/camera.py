"""USB camera I/O helpers."""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass

import cv2
import numpy as np


_MJPG = cv2.VideoWriter_fourcc(*"MJPG")

_V4L2_CTL = shutil.which("v4l2-ctl")

_FMT_HEADER_RE = re.compile(r"^\s*\[\d+\]:\s*'(?P<fourcc>\w+)'", re.MULTILINE)
_SIZE_RE = re.compile(r"Size:\s*Discrete\s+(\d+)x(\d+)")


def max_mjpg_size(index: int) -> tuple[int, int] | None:
    """Return the largest MJPG (W, H) the device advertises, or None.

    Cameras typically default to a small mode (often 640x480) when OpenCV
    opens them without an explicit size. Querying the driver's advertised
    format list lets us pick the camera's native max instead.
    """
    if _V4L2_CTL is None:
        return None
    try:
        res = subprocess.run(
            [_V4L2_CTL, "-d", f"/dev/video{index}", "--list-formats-ext"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    out = res.stdout

    blocks: list[tuple[str, str]] = []
    matches = list(_FMT_HEADER_RE.finditer(out))
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(out)
        blocks.append((m.group("fourcc"), out[start:end]))

    best: tuple[int, int] | None = None
    for fourcc, body in blocks:
        if fourcc != "MJPG":
            continue
        for sm in _SIZE_RE.finditer(body):
            w, h = int(sm.group(1)), int(sm.group(2))
            if best is None or w * h > best[0] * best[1]:
                best = (w, h)
    return best


@dataclass(frozen=True)
class CameraInfo:
    index: int
    device: str
    name: str  # friendly name from /sys/class/video4linux/videoN/name
    width: int
    height: int
    streamable: bool  # whether we could actually pull a frame
    error: str | None = None


class CameraError(RuntimeError):
    pass


def _friendly_name(idx: int) -> str:
    path = f"/sys/class/video4linux/video{idx}/name"
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return ""


@contextmanager
def open_camera(
    index: int,
    width: int | None = None,
    height: int | None = None,
    fourcc: int | None = _MJPG,
):
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise CameraError(f"could not open /dev/video{index}")
    try:
        # MJPG first — most UVC cameras need this for HD modes and it minimises
        # USB isochronous bandwidth, which matters when several cameras share
        # one USB 2.0 hub.
        if fourcc is not None:
            cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        yield cap
    finally:
        cap.release()


def _try_read(cap: cv2.VideoCapture, warmup: int) -> np.ndarray | None:
    frame: np.ndarray | None = None
    for _ in range(max(1, warmup)):
        try:
            ok, f = cap.read()
        except cv2.error:
            # Some UVC cameras return empty MJPG buffers when the device is
            # contended or the format is mid-negotiation; OpenCV raises
            # rather than returning False. Treat as a failed read.
            continue
        if ok and f is not None:
            frame = f
    return frame


def capture_frame(
    index: int,
    width: int | None = None,
    height: int | None = None,
    warmup_frames: int = 3,
) -> np.ndarray:
    """Grab a single frame. Tries MJPG first, falls back to default codec."""
    if width is None and height is None:
        best = max_mjpg_size(index)
        if best is not None:
            width, height = best
    # First attempt: MJPG with requested size
    try:
        with open_camera(index, width, height, fourcc=_MJPG) as cap:
            frame = _try_read(cap, warmup_frames)
    except CameraError:
        raise
    if frame is not None:
        return frame
    # Second attempt: no fourcc override, no size override
    with open_camera(index, None, None, fourcc=None) as cap:
        frame = _try_read(cap, warmup_frames + 2)
    if frame is None:
        raise CameraError(
            f"failed to read frame from /dev/video{index} "
            f"(opened OK but stream did not deliver frames — "
            f"likely USB bandwidth contention or device in use)"
        )
    return frame


def list_video_devices(probe: bool = True) -> list[CameraInfo]:
    """Enumerate /dev/video* with friendly names.

    If probe=True we also attempt a single MJPG read to mark each as streamable.
    Streamability can change at runtime (USB isoch contention etc.) so callers
    should treat this as a snapshot.
    """
    infos: list[CameraInfo] = []
    for path in sorted(glob.glob("/dev/video*")):
        try:
            idx = int(os.path.basename(path).removeprefix("video"))
        except ValueError:
            continue
        name = _friendly_name(idx)
        if not probe:
            infos.append(
                CameraInfo(index=idx, device=path, name=name, width=0, height=0, streamable=False)
            )
            continue
        err: str | None = None
        w = h = 0
        streamable = False
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            err = "open failed"
        else:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, _MJPG)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                frame = _try_read(cap, warmup=3)
                if frame is not None:
                    streamable = True
                    h, w = frame.shape[:2]
                else:
                    err = "no frames (USB bandwidth / device busy?)"
            finally:
                cap.release()
        infos.append(
            CameraInfo(
                index=idx,
                device=path,
                name=name,
                width=w,
                height=h,
                streamable=streamable,
                error=err,
            )
        )
    return infos
