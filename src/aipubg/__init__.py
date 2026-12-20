"""aipubg: YOLO vision ESP + stereo sound bearing overlay for PUBG."""

__version__ = "0.2.0"

__all__ = [
    "Config",
    "Detection",
    "PlayerDetector",
    "BboxSmoother",
    "AudioBearingAnalyzer",
    "SoundEvent",
    "AimController",
    "AimConfig",
    "RecoilCompensator",
    "WeaponDetector",
    "WeaponDetectConfig",
    "ProfileManager",
]

_LAZY_MAP = {
    "Config": ("aipubg.config", "Config"),
    "Detection": ("aipubg.detector", "Detection"),
    "PlayerDetector": ("aipubg.detector", "PlayerDetector"),
    "BboxSmoother": ("aipubg.detector", "BboxSmoother"),
    "AudioBearingAnalyzer": ("aipubg.audio_bearing", "AudioBearingAnalyzer"),
    "SoundEvent": ("aipubg.audio_bearing", "SoundEvent"),
    "AimController": ("aipubg.aim", "AimController"),
    "AimConfig": ("aipubg.aim", "AimConfig"),
    "RecoilCompensator": ("aipubg.recoil", "RecoilCompensator"),
    "WeaponDetector": ("aipubg.weapon_detect", "WeaponDetector"),
    "WeaponDetectConfig": ("aipubg.weapon_detect", "WeaponDetectConfig"),
    "ProfileManager": ("aipubg.profiles", "ProfileManager"),
}


def __getattr__(name: str):
    """Lazy imports — avoids pulling heavy deps at package import time."""
    if name in _LAZY_MAP:
        mod_name, attr = _LAZY_MAP[name]
        import importlib
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr)
    raise AttributeError(f"module 'aipubg' has no attribute {name!r}")


def __dir__():
    return sorted(__all__)