"""Lightweight HTTP preview so a human can watch the rectified output
and direct the AI to make adjustments.

The MCP server runs in a separate process (stdio transport), so we can't
just open a cv2.imshow window in the AI's terminal. Instead we serve the
latest captured frames over HTTP on localhost. The user opens
http://localhost:<port>/ in a browser and the page polls for updates.
"""

from __future__ import annotations

import http.server
import socket
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class _Slot:
    data: bytes = b""
    updated_at: float = 0.0


class PreviewStore:
    """Thread-safe holder for the most recent warped / raw / debug frames."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slots: dict[str, _Slot] = {
            "warped": _Slot(),
            "raw": _Slot(),
            "debug": _Slot(),
        }
        self._last_status: str = "waiting for first capture"
        # Monotonic timestamp of the last browser request. Lets the live
        # thread tell whether anyone is actually watching the preview, so it
        # can skip the expensive continuous decode when nobody is.
        self._last_access: float = 0.0

    def set(self, kind: str, image: np.ndarray, jpeg_quality: int = 85) -> None:
        if kind not in self._slots:
            raise KeyError(kind)
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        if not ok:
            return
        with self._lock:
            self._slots[kind] = _Slot(data=buf.tobytes(), updated_at=time.time())

    def get(self, kind: str) -> _Slot:
        with self._lock:
            return self._slots[kind]

    def set_status(self, message: str) -> None:
        with self._lock:
            self._last_status = message

    def status(self) -> str:
        with self._lock:
            return self._last_status

    def note_access(self) -> None:
        """Record that a browser just fetched a preview resource."""
        with self._lock:
            self._last_access = time.monotonic()

    def seconds_since_access(self) -> float:
        """Seconds since the last browser request (inf if never accessed)."""
        with self._lock:
            if self._last_access == 0.0:
                return float("inf")
            return time.monotonic() - self._last_access


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>mcp-camera4screen preview</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #111; color: #eee; }
  header { padding: 8px 16px; background: #222; display: flex; gap: 16px; align-items: center; }
  header h1 { font-size: 14px; margin: 0; font-weight: 600; }
  #status { font-size: 12px; opacity: 0.8; }
  main { display: grid; grid-template-columns: 2fr 1fr; gap: 8px; padding: 8px; }
  .panel { background: #1a1a1a; border-radius: 6px; padding: 8px; display: flex; flex-direction: column; }
  .panel h2 { font-size: 12px; margin: 0 0 6px; opacity: 0.7; text-transform: uppercase; letter-spacing: 0.06em; }
  .panel img { max-width: 100%; max-height: 80vh; background: #000; object-fit: contain; }
  .stack { display: flex; flex-direction: column; gap: 8px; }
  .stack .panel img { max-height: 38vh; }
</style>
</head>
<body>
<header>
  <h1>mcp-camera4screen</h1>
  <span id="status">--</span>
</header>
<main>
  <section class="panel">
    <h2>Rectified screen (sent to AI)</h2>
    <img id="warped" alt="warped">
  </section>
  <section class="stack">
    <div class="panel">
      <h2>Raw camera</h2>
      <img id="raw" alt="raw">
    </div>
    <div class="panel">
      <h2>Detected corners</h2>
      <img id="debug" alt="debug">
    </div>
  </section>
</main>
<script>
  const imgs = ["warped", "raw", "debug"];
  function refresh() {
    const t = Date.now();
    for (const k of imgs) {
      document.getElementById(k).src = "/" + k + ".jpg?ts=" + t;
    }
    fetch("/status").then(r => r.text()).then(s => {
      document.getElementById("status").textContent = s;
    }).catch(() => {});
  }
  setInterval(refresh, 150);
  refresh();
</script>
</body>
</html>
"""


def _make_handler(store: PreviewStore) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # silence access log
            return

        def _send_jpeg(self, kind: str) -> None:
            store.note_access()
            slot = store.get(kind)
            if not slot.data:
                self.send_response(204)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(slot.data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(slot.data)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = _INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/status":
                store.note_access()
                body = store.status().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if path in ("/warped.jpg", "/raw.jpg", "/debug.jpg"):
                self._send_jpeg(path[1:-4])
                return
            self.send_response(404)
            self.end_headers()

    return Handler


class PreviewServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self.store = PreviewStore()
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def start(self) -> None:
        handler = _make_handler(self.store)
        try:
            self._server = http.server.ThreadingHTTPServer((self.host, self.port), handler)
        except OSError as exc:
            raise RuntimeError(
                f"could not bind preview server on {self.host}:{self.port}: {exc}"
            ) from exc
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="mcp-camera4screen-preview",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def find_free_port(start: int = 8765, end: int = 8800) -> int:
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free port in [{start}, {end}]")
