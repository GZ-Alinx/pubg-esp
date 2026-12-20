"""Configuration profile persistence (JSON save/load).

Profiles capture the full Config + AimConfig + CLI args needed to reproduce a
run. Stored in ~/.config/aipubg/profiles/ by default, or any user-chosen path.

Usage:
    from .profiles import ProfileManager
    pm = ProfileManager()
    pm.save("M416腰射", cfg_dict)
    data = pm.load("M416腰射")
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, fields
from pathlib import Path

from .config import Config


def _default_profile_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config"))
    return Path(base) / "aipubg" / "profiles"


class ProfileManager:
    """Save/load named JSON profiles for the GUI control panel."""

    def __init__(self, directory: str | Path | None = None):
        self.dir = Path(directory) if directory else _default_profile_dir()
        self.dir.mkdir(parents=True, exist_ok=True)

    # --- listing -----------------------------------------------------------

    def list_profiles(self) -> list[str]:
        """Return sorted profile names (without .json extension)."""
        if not self.dir.exists():
            return []
        return sorted(f.stem for f in self.dir.glob("*.json"))

    # --- save / load --------------------------------------------------------

    def _path(self, name: str) -> Path:
        safe = name.replace("/", "_").replace("\\", "_")
        return self.dir / f"{safe}.json"

    def exists(self, name: str) -> bool:
        return self._path(name).exists()

    def save(self, name: str, data: dict) -> Path:
        """Save a profile dict. Adds metadata (timestamp, version)."""
        from . import __version__
        payload = {
            "_meta": {
                "name": name,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "version": __version__,
            },
            **data,
        }
        p = self._path(name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return p

    def load(self, name: str) -> dict | None:
        """Load a profile by name. Returns None if missing."""
        p = self._path(name)
        if not p.exists():
            return None
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def delete(self, name: str) -> bool:
        p = self._path(name)
        if p.exists():
            p.unlink()
            return True
        return False


# --- Config <-> dict helpers ------------------------------------------------

def config_to_dict(cfg: Config) -> dict:
    """Serialize a Config dataclass to a JSON-safe dict."""
    d = asdict(cfg)
    # tuple -> list for JSON
    if "person_class_ids" in d:
        d["person_class_ids"] = list(d["person_class_ids"])
    return d


def config_from_dict(data: dict) -> Config:
    """Reconstruct a Config from a profile dict (ignores _meta)."""
    valid_fields = {f.name for f in fields(Config)}
    kwargs = {}
    for k, v in data.items():
        if k.startswith("_"):
            continue
        if k == "person_class_ids" and isinstance(v, list):
            v = tuple(v)
        if k in valid_fields:
            kwargs[k] = v
    return Config(**kwargs)


def args_from_profile(data: dict) -> dict:
    """Extract CLI-style args from a profile for pipeline.run()."""
    # These are the non-Config fields that live in argparse Namespace
    return {
        "source": data.get("source", "screen"),
        "image": data.get("image"),
        "video": data.get("video"),
        "monitor": data.get("monitor", 1),
        "audio": data.get("audio", False),
        "audio_device": data.get("audio_device"),
        "aim": data.get("aim", False),
        "aim_strategy": data.get("aim_strategy", "nearest"),
        "sens_x": data.get("sens_x", 1.0),
        "sens_y": data.get("sens_y", 1.0),
        "scope_zoom": data.get("scope_zoom", 1.0),
        "aim_inject": data.get("aim_inject", False),
        "recoil": data.get("recoil", False),
        "recoil_inject": data.get("recoil_inject", False),
        "trigger_key": data.get("trigger_key"),
        "spray": data.get("spray_pattern", "none"),
        "spray_blend": data.get("spray_blend", 0.5),
        "weapon_detect": data.get("weapon_detect", True),
        "preview": data.get("preview", True),
        "overlay": data.get("overlay", False),
        "headless": data.get("headless", False),
        "save": data.get("save"),
    }