"""USB camera I/O helpers."""

from __future__ import annotations

import glob
import os
from contextlib import contextmanager
from dataclasses import dataclass

import cv2
import numpy as np


_MJPG = cv2.VideoWriter_fourcc(*"MJPG")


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
