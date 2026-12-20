"""Recoil compensation (压枪): vertical pull-down while firing.

v1 method: crosshair drift tracking. While the weapon is firing, sample the
frame region around the screen center; if the bright target/crosshair area
drifts UP relative to its recent baseline (the classic "gun climbs" pattern),
pull the mouse DOWN proportionally. Works with any gun without a spray-pattern
database because it reacts to observed drift, not a preset curve.

v2: per-weapon spray patterns applied as an open-loop compensation curve synced
to trigger time, blended with the closed-loop drift tracker above:

    pull = (1 - blend) * closed_loop + blend * open_loop(shot_no)

The shot counter advances on each firing rising edge (one tap = one shot at
typical PUBG fire rates), so a burst walks down the weapon's curve while the
closed loop keeps correcting whatever the curve misses. `spray_blend` trades
curve confidence against drift feedback; 0 = pure v1, 1 = pure open loop.

Pattern values are px/tick at 60fps — PUBG's recoil is roughly linear in time
per shot for the first ~10 shots then plateaus/sideways-drifts; these curves
encode that shape per weapon (M416 gentle S, AKM steep climb, Beryl M762
steepest with a late kick). Tune against real footage before trusting them.

Input: mouse control is injected via Windows SendInput / Interop (see README);
this module only decides *how much* to pull per tick.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np


# ------------------------------------------------------------- spray patterns ---

def _curve(peak: float, shots: int = 30, rise: int = 8) -> list[float]:
    """Synthesize a px/tick curve: linear ramp over `rise` shots to `peak`,
    then hold with slight decay (recoil plateaus as the pattern settles)."""
    out: list[float] = []
    for i in range(shots):
        if i < rise:
            v = peak * (i + 1) / rise
        else:
            # gentle settle after the ramp: -2% per shot, floor at 60% of peak
            v = max(peak * 0.6, peak * (1.0 - 0.02 * (i - rise)))
        out.append(round(v, 2))
    return out


#: px/tick @60fps per shot index. M416: moderate climb, easy to control.
SPRAY_M416 = _curve(peak=3.2)
#: AKM: steeper early climb (7.62 kick), settles harder.
SPRAY_AKM = _curve(peak=4.6, rise=6)
#: Beryl M762: highest rate + steep climb with a late sideways-ish kick.
SPRAY_BERYL762 = _curve(peak=5.2, rise=5)

SPRAY_PATTERNS: dict[str, list[float]] = {
    "none": [],
    "m416": SPRAY_M416,
    "akm": SPRAY_AKM,
    "beryl762": SPRAY_BERYL762,
}


@dataclass
class RecoilState:
    firing: bool = False
    baseline_y: float | None = None     # EMA of crosshair-region centroid y
    pull_px: float = 0.0                # accumulated downward pull for this tick
    last_fire_t: float = 0.0
    shot_idx: int = 0                   # open-loop spray curve position


class RecoilCompensator:
    """Feed center-crop frames + firing flag; get pixels-to-pull-down."""

    def __init__(self, crop_frac: float = 0.12, ema_alpha: float = 0.3,
                 max_pull_per_tick: float = 6.0, deadzone_px: float = 2.0,
                 spray_pattern: str = "none", spray_blend: float = 0.5):
        self.crop_frac = crop_frac      # center crop as fraction of frame size
        self.ema_alpha = ema_alpha
        self.max_pull = max_pull_per_tick
        self.deadzone = deadzone_px
        self.spray_pattern_key = spray_pattern
        self.spray = SPRAY_PATTERNS.get(spray_pattern, [])
        self.blend = float(np.clip(spray_blend, 0.0, 1.0)) if self.spray else 0.0
        self.st = RecoilState()

    def set_spray(self, pattern_key: str, blend: float | None = None) -> None:
        """Switch spray pattern at runtime (e.g. weapon auto-detect changed)."""
        self.spray_pattern_key = pattern_key
        self.spray = SPRAY_PATTERNS.get(pattern_key, [])
        if blend is not None:
            self.blend = float(np.clip(blend, 0.0, 1.0)) if self.spray else 0.0
        elif not self.spray:
            self.blend = 0.0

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

    def _open_loop(self) -> float:
        """px/tick from the weapon curve at the current shot index."""
        if not self.spray or self.blend <= 0.0:
            return 0.0
        i = min(self.st.shot_idx, len(self.spray) - 1)
        return self.spray[i] * self.blend

    def update(self, frame_bgr: np.ndarray, firing: bool) -> float:
        """Returns pixels to pull the mouse DOWN this tick."""
        st = self.st
        y = self._crosshair_y(frame_bgr)

        if not firing:
            # reset while not shooting; re-baseline when fire resumes
            was_firing = st.firing
            st.firing = False
            st.baseline_y = None
            st.pull_px = 0.0
            if was_firing:
                st.shot_idx = 0          # next burst restarts the curve
            return 0.0

        # rising edge => one more shot down the spray curve
        if not st.firing:
            st.shot_idx += 1
        st.firing = True
        st.last_fire_t = time.time()

        open_loop = self._open_loop()

        if y is None:
            return max(st.pull_px, open_loop)

        if st.baseline_y is None:
            st.baseline_y = y
            # first tick of a burst still gets the curve's pull
            st.pull_px = open_loop
            return st.pull_px

        # drift = how far the aim point moved UP vs baseline (up => pull down)
        drift = st.baseline_y - y
        a = self.ema_alpha
        closed = max(0.0, min(self.max_pull,
                              a * abs(drift) if drift > 0 else 0.0))

        # blend: curve carries the known part, drift corrects the rest
        st.pull_px = (1.0 - self.blend) * closed + open_loop
        st.pull_px = min(st.pull_px, self.max_pull)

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
        self._INPUT = None
        self._MOUSEINPUT = None
        self._byref = None
        self._ctypes = None
        try:
            import ctypes
            from ctypes import wintypes, Structure, byref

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
            self._byref = byref
            self._ctypes = ctypes
        except Exception:
            pass  # non-Windows dev box

    def move(self, dx: int, dy: int) -> None:
        if self._INPUT is None:
            return
        mi = self._MOUSEINPUT(dx, dy, 0, 0x0001, 0, None)  # MOUSEEVENTF_MOVE
        inp = self._INPUT()
        inp.mi = mi
        self._user32.SendInput(1, self._byref(inp), self._ctypes.sizeof(self._INPUT))


def simulate_recoil(frames: list[np.ndarray], comp: RecoilCompensator,
                    firing_flags: list[bool]) -> list[float]:
    """Offline helper/test: run a frame sequence, return pull per tick."""
    return [comp.update(f, fl) for f, fl in zip(frames, firing_flags)]