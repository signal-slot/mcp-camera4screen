"""Background continuous capture so the browser preview updates in real time.

A single LiveStream owns the V4L2 device. Other parts of the server read the
latest frame from it instead of opening the device themselves — that way
nothing fights over the device, frames pushed to the preview HTTP server
are always fresh, and v4l2 control changes (exposure/focus) take effect
within a couple of frames without re-opening anything.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import cv2
import numpy as np

from .camera import _MJPG, max_mjpg_size  # type: ignore[attr-defined]


# Cap how often the live thread decodes MJPG. At 3264x2448 every frame is a
# multi-megabyte JPEG and decoding it eats whole cores; `cap.grab()` discards
# the buffer cheaply (no decode), and we only call `cap.retrieve()` at the
# configured rate. 10 Hz is enough for the browser preview, which polls at
# ~7 Hz, and for autotune which sleeps >100 ms between control changes.
_DECODE_FPS = 10.0
_DECODE_MIN_INTERVAL = 1.0 / _DECODE_FPS

# How long an on-demand decode request (a capture asking for a fresh frame)
# keeps the loop decoding. Long enough to cover a capture's fresh-frame wait
# plus the autotune control settle, after which the loop falls back to the
# viewer-driven gate.
_DECODE_REQUEST_WINDOW = 2.5


class LiveStream:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = None
        self._index: int | None = None
        self._frame: np.ndarray | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._on_frame: Callable[[np.ndarray], None] | None = None
        self._last_error: str | None = None
        self._frame_ts: float = 0.0
        # Viewer-driven decode gate. `_want_decode` is supplied by the server
        # and returns True while a browser is actively watching the preview;
        # `_decode_until` is a monotonic deadline bumped by `request_decode`
        # whenever a capture needs fresh frames. When neither says "decode",
        # the loop only grabs (drains buffers) and skips the costly MJPG decode.
        self._want_decode: Callable[[], bool] | None = None
        self._decode_until: float = 0.0

    @property
    def index(self) -> int | None:
        return self._index

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def set_on_frame(self, cb: Callable[[np.ndarray], None] | None) -> None:
        self._on_frame = cb

    def set_want_decode(self, predicate: Callable[[], bool] | None) -> None:
        """Install the viewer-active predicate that gates continuous decode.

        When set, the loop only decodes MJPG (the expensive step) while the
        predicate returns True or an on-demand request is in flight. When
        unset (None), decode is always on — preserving the original behavior.
        """
        self._want_decode = predicate

    def request_decode(self, window: float = _DECODE_REQUEST_WINDOW) -> None:
        """Force the loop to decode frames for the next `window` seconds.

        Called by any consumer that needs a fresh decoded frame (captures,
        autotune) so on-demand reads still work even when no browser is
        watching the preview.
        """
        self._decode_until = time.monotonic() + window

    def _should_decode(self, now: float) -> bool:
        if now < self._decode_until:
            return True
        pred = self._want_decode
        if pred is None:
            return True
        try:
            return bool(pred())
        except Exception:
            return True

    def switch_to(
        self,
        index: int,
        width: int | None = None,
        height: int | None = None,
    ) -> bool:
        """Switch to /dev/videoN. Returns True if the new device delivers frames."""
        if self._index == index and self._cap is not None and self._thread is not None:
            return self._frame is not None
        self.stop()
        if width is None and height is None:
            best = max_mjpg_size(index)
            if best is not None:
                width, height = best
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            self._last_error = f"could not open /dev/video{index}"
            return False
        try:
            cap.set(cv2.CAP_PROP_FOURCC, _MJPG)
            if width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
            if height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        except cv2.error:
            pass
        with self._lock:
            self._cap = cap
            self._index = index
            self._frame = None
            self._last_error = None
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name=f"live-camera-{index}",
            daemon=True,
        )
        self._thread.start()
        return self.wait_for_frame(timeout=2.0)

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=2.0)
        with self._lock:
            self._thread = None
            cap = self._cap
            self._cap = None
            self._frame = None
            self._index = None
        if cap is not None:
            cap.release()

    def _loop(self) -> None:
        cap = self._cap
        if cap is None:
            return
        consecutive_failures = 0
        last_decode = 0.0
        while not self._stop.is_set():
            # Pull the next buffer from the driver without decoding it.
            # On V4L2 this is a DQBUF + immediate QBUF, so old MJPG buffers
            # are recycled fast and we don't fall behind.
            try:
                grabbed = cap.grab()
            except cv2.error as exc:
                self._last_error = f"grab error: {exc}"
                consecutive_failures += 1
                time.sleep(0.05)
                if consecutive_failures > 20:
                    break
                continue
            if not grabbed:
                consecutive_failures += 1
                time.sleep(0.05)
                if consecutive_failures > 40:
                    self._last_error = "stream stopped delivering frames"
                    break
                continue
            consecutive_failures = 0

            now = time.monotonic()
            if now - last_decode < _DECODE_MIN_INTERVAL:
                continue

            # Skip the costly MJPG decode unless someone actually wants frames
            # (a browser watching the preview, or a capture in flight). The
            # grab() above already recycled the buffer, so staying here keeps
            # the stream drained without burning a core on decode+encode.
            if not self._should_decode(now):
                continue
            last_decode = now

            try:
                ok, frame = cap.retrieve()
            except cv2.error as exc:
                self._last_error = f"retrieve error: {exc}"
                continue
            if not ok or frame is None:
                continue
            self._last_error = None
            with self._lock:
                self._frame = frame
                self._frame_ts = time.monotonic()
            cb = self._on_frame
            if cb is not None:
                try:
                    cb(frame)
                except Exception:
                    pass

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def latest_age(self) -> float:
        """Seconds since the current frame was decoded (inf if none yet)."""
        with self._lock:
            if self._frame is None:
                return float("inf")
            return time.monotonic() - self._frame_ts

    def wait_for_frame(self, timeout: float = 1.0) -> bool:
        """Block until a frame is available, up to `timeout` seconds."""
        # A waiter wants a decoded frame even if no browser is watching, so
        # nudge the loop out of its idle (grab-only) state.
        self.request_decode(timeout + 0.5)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._frame is not None:
                    return True
            time.sleep(0.02)
        return False

    def next_fresh_frame(self, timeout: float = 1.0) -> np.ndarray | None:
        """Wait until the live thread delivers a frame newer than the current one."""
        self.request_decode(timeout + 0.5)
        with self._lock:
            current = self._frame
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                f = self._frame
                if f is not None and f is not current:
                    return f.copy()
            time.sleep(0.02)
        return self.latest()
