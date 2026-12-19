"""Recoil compensation (压枪): vertical pull-down while firing.

v1 method: crosshair drift tracking. While the weapon is firing, sample the
frame region around the screen center; if the bright target/crosshair area
drifts UP relative to its recent baseline (the classic "gun climbs" pattern),
pull the mouse DOWN proportionally. Works with any gun without a spray-pattern
database because it reacts to observed drift, not a preset curve.

v2: per-weapon spray patterns (M416/AKM/Beryl M762...) applied as open-loop
compensation curves synced to trigger time, blended with the closed-loop
drift tracker above.

Input: mouse control is injected via Windows SendInput / Interop (see README);
this module only decides *how much* to pull per tick.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class RecoilState:
    firing: bool = False
    baseline_y: float | None = None     # EMA of crosshair-region centroid y
    pull_px: float = 0.0                # accumulated downward pull for this tick
    last_fire_t: float = 0.0


class RecoilCompensator:
    """Feed center-crop frames + firing flag; get pixels-to-pull-down."""

    def __init__(self, crop_frac: float = 0.12, ema_alpha: float = 0.3,
                 max_pull_per_tick: float = 6.0, deadzone_px: float = 2.0):
        self.crop_frac = crop_frac      # center crop as fraction of frame size
        self.ema_alpha = ema_alpha
        self.max_pull = max_pull_per_tick
        self.deadzone = deadzone_px
        self.st = RecoilState()

    def _crosshair_y(self, frame_bgr: np.ndarray) -> float | None:
        """Brightness-weighted centroid Y of the center crop.

        PUBG's crosshair + hit flash sit near center; when the gun climbs,
        the world (and crosshair-relative scene) shifts — we track the bright
        blob centroid as a proxy for aim point drift.
        """
        h, w = frame_bgr.shape[:2]
        cw, ch = int(w * self.crop_frac), int(h * self.crop_frac)
        cx, cy = w // 2, h // 2
        crop = frame_bgr[cy - ch: cy + ch, cx - cw: cx + cw]
        if crop.size == 0:
            return None
        gray = cv2_gray(crop)
        # keep the brighter half of pixels (crosshair/hit markers pop out)
        thr = np.percentile(gray, 50)
        ys, xs = np.where(gray > thr)
        if len(ys) == 0:
            return None
        return float(np.mean(ys)) + (cy - ch)   # back to full-frame coords

    def update(self, frame_bgr: np.ndarray, firing: bool) -> float:
        """Returns pixels to pull the mouse DOWN this tick."""
        st = self.st
        y = self._crosshair_y(frame_bgr)

        if not firing:
            # reset while not shooting; re-baseline when fire resumes
            st.firing = False
            st.baseline_y = None
            st.pull_px = 0.0
            return 0.0

        st.firing = True
        st.last_fire_t = time.time()
        if y is None:
            return st.pull_px

        if st.baseline_y is None:
            st.baseline_y = y
            return 0.0

        # drift = how far the aim point moved UP vs baseline (up => pull down)
        drift = st.baseline_y - y
        a = self.ema_alpha
        st.pull_px = max(0.0, min(self.max_pull,
                                  a * abs(drift) if drift > 0 else 0.0))

        # slow baseline follow so sustained climb keeps producing pull
        st.baseline_y = (1 - 0.02) * st.baseline_y + 0.02 * y

        if st.pull_px < self.deadzone:
            return 0.0
        return st.pull_px


def cv2_gray(img_bgr: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)


# ------------------------------------------------------------- injection ----

class WindowsMouseInjector:
    """SendInput mouse-move wrapper (Windows only; no-op elsewhere).

    dx/dy in physical pixels. Positive dy = move DOWN (recoil pull).
    """

    def __init__(self) -> None:
        self._send = None
        try:
            import ctypes
            from ctypes import wintypes, Structure, byref  # noqa: F401

            user32 = ctypes.windll.user32

            class MOUSEINPUT(Structure):
                _fields_ = [
                    ("dx", wintypes.LONG), ("dy", wintypes.LONG),
                    ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                    ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
                ]

            class INPUT(Structure):
                _fields_ = [("mi", MOUSEINPUT)]

            self._user32 = user32
            self._INPUT, self._MOUSEINPUT = INPUT, MOUSEINPUT
        except Exception:
            pass  # non-Windows dev box

    def move(self, dx: int, dy: int) -> None:
        if self._INPUT is None:
            return
        mi = self._MOUSEINPUT(dx, dy, 0, 0x0001, 0, None)  # MOUSEEVENTF_MOVE
        inp = self._INPUT()
        inp.mi = mi
        self._user32.SendInput(1, byref(inp), ctypes.sizeof(self._INPUT))


def simulate_recoil(frames: list[np.ndarray], comp: RecoilCompensator,
                    firing_flags: list[bool]) -> list[float]:
    """Offline helper/test: run a frame sequence, return pull per tick."""
    return [comp.update(f, fl) for f, fl in zip(frames, firing_flags)]