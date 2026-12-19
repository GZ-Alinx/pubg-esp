"""pubg-esp: YOLO vision ESP + stereo sound bearing overlay for PUBG."""

__version__ = "0.3.0"

from .config import Config
from .detector import Detection, PlayerDetector
from .audio_bearing import AudioBearingAnalyzer, SoundEvent

__all__ = [
    "Config",
    "Detection",
    "PlayerDetector",
    "AudioBearingAnalyzer",
    "SoundEvent",
    "AimController",
    "AimConfig",
    "RecoilCompensator",
    "WeaponDetector",
    "WeaponDetectConfig",
    "ProfileManager",
]


def __getattr__(name: str):  # lazy heavy imports
    if name in ("AimController", "AimConfig"):
        from .aim import AimController, AimConfig
        return {"AimController": AimController, "AimConfig": AimConfig}[name]
    if name == "RecoilCompensator":
        from .recoil import RecoilCompensator
        return RecoilCompensator
    if name in ("WeaponDetector", "WeaponDetectConfig"):
        from .weapon_detect import WeaponDetector, WeaponDetectConfig
        return {"WeaponDetector": WeaponDetector, "WeaponDetectConfig": WeaponDetectConfig}[name]
    if name == "ProfileManager":
        from .profiles import ProfileManager
        return ProfileManager
    raise AttributeError(name)