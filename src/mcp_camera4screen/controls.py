"""V4L2 camera control helpers (exposure, focus, brightness, ...).

We shell out to `v4l2-ctl` because OpenCV's CAP_PROP_* coverage is uneven
and resets when the device is reopened, whereas v4l2 controls stick to the
device until explicitly changed (or unplugged).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass


class ControlError(RuntimeError):
    pass


_V4L2_CTL = shutil.which("v4l2-ctl")


def _device(index: int) -> str:
    return f"/dev/video{index}"


def _run(args: list[str]) -> str:
    if _V4L2_CTL is None:
        raise ControlError("v4l2-ctl not found in PATH (install v4l-utils)")
    res = subprocess.run(
        [_V4L2_CTL, *args],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if res.returncode != 0:
        msg = (res.stderr or res.stdout).strip()
        raise ControlError(f"v4l2-ctl {' '.join(args)} failed: {msg}")
    return res.stdout


@dataclass(frozen=True)
class Control:
    name: str
    kind: str  # "int", "bool", "menu"
    minimum: int | None
    maximum: int | None
    default: int | None
    value: int | None
    flags: str  # raw flags (e.g. "inactive")


_CTRL_RE = re.compile(
    r"^\s*(?P<name>[a-z_]+)\s+0x[0-9a-f]+\s+\((?P<kind>\w+)\)\s*:\s*(?P<rest>.*)$",
    re.MULTILINE,
)


def list_controls(camera_index: int) -> list[Control]:
    out = _run(["-d", _device(camera_index), "--list-ctrls"])
    controls: list[Control] = []
    for m in _CTRL_RE.finditer(out):
        name = m.group("name")
        kind = m.group("kind")
        rest = m.group("rest")
        kv: dict[str, str] = {}
        for part in rest.split():
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k] = v
        flags = ""
        if "flags" in rest:
            idx = rest.find("flags=")
            flags = rest[idx + len("flags=") :].strip()
        controls.append(
            Control(
                name=name,
                kind=kind,
                minimum=int(kv["min"]) if "min" in kv else None,
                maximum=int(kv["max"]) if "max" in kv else None,
                default=int(kv["default"]) if "default" in kv else None,
                value=int(kv["value"]) if "value" in kv else None,
                flags=flags,
            )
        )
    return controls


def get_value(camera_index: int, name: str) -> int:
    out = _run(["-d", _device(camera_index), f"--get-ctrl={name}"])
    head = out.strip().split(":", 1)[1].strip().split()[0]
    return int(head)


def set_value(camera_index: int, name: str, value: int) -> None:
    _run(["-d", _device(camera_index), "-c", f"{name}={int(value)}"])


def set_many(camera_index: int, settings: dict[str, int]) -> dict[str, int | str]:
    """Apply controls in order. Some controls (exposure_time, focus_absolute)
    are inactive until the auto-mode toggle that gates them is flipped, so we
    run two passes. Returns the actual values reported by the device after."""
    for _ in range(2):
        for name, value in settings.items():
            try:
                set_value(camera_index, name, value)
            except ControlError:
                pass
    actual: dict[str, int | str] = {}
    for name in settings:
        try:
            actual[name] = get_value(camera_index, name)
        except ControlError as exc:
            actual[name] = f"<read error: {exc}>"
    return actual


# Sane preset for capturing a backlit LCD in a normal room — a starting
# point. auto_tune_camera then closed-loop-tunes exposure, focus, and WB
# from these defaults so the result matches the actual scene rather than
# any hardcoded illuminant assumption.
LCD_PRESET: dict[str, int] = {
    "auto_exposure": 1,             # 1 = Manual on UVC
    "exposure_time_absolute": 80,
    "brightness": 0,
    "backlight_compensation": 0,
    "focus_automatic_continuous": 0,
    "focus_absolute": 8,
    "white_balance_automatic": 0,   # auto_tune will pick the right value
}
