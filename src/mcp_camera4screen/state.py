"""Persistent server state.

Stored as JSON at ~/.config/mcp-camera4screen/state.json (overridable via the
MCP_CAMERA4SCREEN_STATE env var). Currently records the most recently active
camera (index + friendly name) so the next MCP restart picks the same one.
Friendly name is preferred for restoration because /dev/videoN numbering
shifts when other cameras are plugged or unplugged — the name is stable
across reboots and replugs of the same physical device.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def _state_path() -> Path:
    env = os.environ.get("MCP_CAMERA4SCREEN_STATE")
    if env:
        return Path(env).expanduser()
    config_home = Path(
        os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")
    ).expanduser()
    return config_home / "mcp-camera4screen" / "state.json"


def load() -> dict[str, Any]:
    path = _state_path()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def save(state: dict[str, Any]) -> None:
    path = _state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    try:
        fd, tmpname = tempfile.mkstemp(
            prefix=".state-", suffix=".json", dir=path.parent
        )
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, sort_keys=True)
        os.replace(tmpname, path)
    except OSError:
        return


def remember_camera(index: int, name: str) -> None:
    state = load()
    state["active_camera"] = {"index": int(index), "name": name}
    save(state)


def get_remembered_camera() -> tuple[int | None, str | None]:
    state = load()
    cam = state.get("active_camera") or {}
    if not isinstance(cam, dict):
        return None, None
    idx = cam.get("index")
    name = cam.get("name")
    return (
        int(idx) if isinstance(idx, int) else None,
        name if isinstance(name, str) else None,
    )


def remember_color_profile(profile: dict[str, Any]) -> None:
    state = load()
    state["color_profile"] = profile
    save(state)


def get_color_profile() -> dict[str, Any] | None:
    state = load()
    profile = state.get("color_profile")
    return profile if isinstance(profile, dict) else None


def clear_color_profile() -> None:
    state = load()
    if "color_profile" in state:
        state.pop("color_profile", None)
        save(state)
