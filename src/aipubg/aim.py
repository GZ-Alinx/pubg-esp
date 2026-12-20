"""Aim assist: person boxes -> target selection -> mouse move toward aim point.

Pipeline position: detector gives Detection[] each tick; the AimController
picks ONE target, computes the pixel delta from screen center to that
target's aim point (upper-box centroid = chest/head area), converts it to a
mouse displacement via sensitivity calibration, and hands it to an injector
(SendInput on Windows).

Calibration notes:
  * sens_x / sens_y: counts-per-360deg style game sensitivity factors.
    delta_px -> mouse_counts is `delta / (sens * dpi_scale)`. Calibrate once
    in-game: move mouse N counts, measure crosshair pixel shift, solve.
  * scope_zoom: hipfire=1.0, red dot ~1.0-1.25, 2x~1.6, 4x~3.5, 8x~7 (approx;
    vertical FOV shrinks with zoom so the same world angle covers more pixels).
  * smoothing: EMA on the mouse delta to avoid overshoot jitter.

Target selection strategies:
  * "nearest"   - closest to screen center (classic aim assist feel)
  * "largest"   - biggest box = nearest in world space
  * "lowest"    - lowest foot y (closest on ground plane, PUBG-ish heuristic)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Sequence

from .detector import Detection


@dataclass
class AimConfig:
    strategy: str = "nearest"        # nearest | largest | lowest
    aim_point_ratio: float = 0.35    # fraction down from box top (chest/head)
    sens_x: float = 1.0              # px-per-count horizontal calibration
    sens_y: float = 1.0              # px-per-count vertical calibration
    scope_zoom: float = 1.0          # multiply vertical delta by this / zoom
    smoothing_alpha: float = 0.45    # EMA on mouse counts (lower=smoother)
    max_counts_per_tick: float = 60.0  # clamp to avoid huge flicks
    deadzone_px: float = 12.0        # ignore deltas smaller than this
    lock_ttl_s: float = 0.35         # keep target this long after it vanishes


@dataclass
class AimState:
    target_tid: int | None = None
    last_seen_t: float = 0.0
    ema_dx: float = 0.0
    ema_dy: float = 0.0
    ticks: int = 0


class AimController:
    """Feed detections + frame size; get (dx_counts, dy_counts) mouse move."""

    def __init__(self, cfg: AimConfig | None = None):
        self.cfg = cfg or AimConfig()
        self.st = AimState()

    # --- target selection ---------------------------------------------------

    def aim_point(self, d: Detection) -> tuple[int, int]:
        """Chest/head area: horizontally centered, `aim_point_ratio` down."""
        cx = (d.x1 + d.x2) // 2
        cy = d.y1 + int(d.height * self.cfg.aim_point_ratio)
        return cx, cy

    def select_target(self, dets: Sequence[Detection], frame_w: int,
                      frame_h: int) -> Detection | None:
        if not dets:
            # brief lock retention while target is occluded/missed a tick
            now = time.time()
            if (self.st.target_tid is not None
                    and now - self.st.last_seen_t <= self.cfg.lock_ttl_s):
                return None  # keep state, no move this tick
            self.st.target_tid = None
            return None

        cx, cy = frame_w // 2, frame_h // 2
        s = self.cfg.strategy
        if s == "largest":
            best = max(dets, key=lambda d: d.width * d.height)
        elif s == "lowest":
            best = min(dets, key=lambda d: d.y2)
        else:  # nearest to crosshair
            def dist(d: Detection) -> float:
                ax, ay = self.aim_point(d)
                return math.hypot(ax - cx, ay - cy)
            best = min(dets, key=dist)

        if best.tid is not None and best.tid != self.st.target_tid:
            # small hysteresis: only switch if clearly better or old lost
            pass
        self.st.target_tid = best.tid
        self.st.last_seen_t = time.time()
        return best

    # --- delta -> mouse counts ----------------------------------------------

    def update(self, dets: Sequence[Detection], frame_w: int,
               frame_h: int) -> tuple[float, float]:
        """Returns (dx, dy) in mouse counts to move DOWN-RIGHT positive."""
        self.st.ticks += 1
        target = self.select_target(dets, frame_w, frame_h)
        if target is None:
            # decay EMA while no target
            a = self.cfg.smoothing_alpha
            self.st.ema_dx *= (1 - a)
            self.st.ema_dy *= (1 - a)
            return 0.0, 0.0

        cx, cy = frame_w // 2, frame_h // 2
        ax, ay = self.aim_point(target)
        dx_px = float(ax - cx)
        dy_px = float(ay - cy)

        if abs(dx_px) < self.cfg.deadzone_px and abs(dy_px) < self.cfg.deadzone_px:
            return 0.0, 0.0

        # px -> counts; vertical scaled by scope zoom (zoomed scopes need
        # less physical movement per degree... actually more px per degree,
        # so divide by zoom for the count conversion)
        dx = dx_px / self.cfg.sens_x
        dy = (dy_px / self.cfg.scope_zoom) / self.cfg.sens_y

        # clamp flick size
        m = self.cfg.max_counts_per_tick
        dx = max(-m, min(m, dx))
        dy = max(-m, min(m, dy))

        # EMA smoothing to kill jitter
        a = self.cfg.smoothing_alpha
        self.st.ema_dx = a * dx + (1 - a) * self.st.ema_dx
        self.st.ema_dy = a * dy + (1 - a) * self.st.ema_dy

        return round(self.st.ema_dx, 2), round(self.st.ema_dy, 2)


class MouseInjector:
    """Windows SendInput mouse-move; no-op on other platforms (dev box)."""

    def __init__(self) -> None:
        self._INPUT = None
        try:
            import ctypes
            from ctypes import Structure, byref, wintypes

            class MOUSEINPUT(Structure):
                _fields_ = [
                    ("dx", wintypes.LONG), ("dy", wintypes.LONG),
                    ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                    ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
                ]

            class INPUT(Structure):
                _fields_ = [("mi", MOUSEINPUT)]

            self._ctypes = ctypes
            self._byref = byref
            self._user32 = ctypes.windll.user32
            self._INPUT, self._MOUSEINPUT = INPUT, MOUSEINPUT
        except Exception:
            pass

    def move(self, dx_counts: float, dy_counts: float) -> None:
        if self._INPUT is None:
            return
        dx, dy = int(round(dx_counts)), int(round(dy_counts))
        if dx == 0 and dy == 0:
            return
        mi = self._MOUSEINPUT(dx, dy, 0, 0x0001, 0, None)  # MOUSEEVENTF_MOVE
        inp = self._INPUT()
        inp.mi = mi
        self._user32.SendInput(1, self._byref(inp), self._ctypes.sizeof(self._INPUT))


def calibrate_sens(frame_w: int, frame_h: int, known_px_move: float,
                   known_counts: int) -> tuple[float, float]:
    """One-shot calibration helper.

    In game: note crosshair pixel shift for a measured mouse move (e.g. move
    500 counts with raw input off, crosshair moved `known_px_move` px on the
    captured frame). Returns (sens_x, sens_y) = px per count.
    """
    return known_px_move / known_counts, known_px_move / known_counts