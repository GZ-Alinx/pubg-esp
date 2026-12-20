"""Weapon auto-detection: identify current gun from HUD/pixel cues.

PUBG weapons have distinct recoil signatures and HUD indicators. This module
provides two detection strategies (OR-ed, first confident hit wins):

1. **Ammo count fingerprint** — the ammo display in bottom-right HUD shows
   magazine size per weapon. Crop that region, OCR-like digit recognition or
   template match against known mag sizes:
     M416=30/40, AKM=30/40, Beryl M762=30/40, SCAR-L=30/40,
    UMP45=25, Vector=19/33, MP5K=30/40, M762=30/40,
     Kar98k=5, M24=5, AWm=5/7, SKS=10/20, Mini14=20, SLR=10/20,
     DP-28=47, M249=75/100/150.

2. **Recoil signature matching** — while firing, the center-crop drift pattern
   (vertical climb rate + horizontal wobble) is characteristic per weapon class:
     - AR (M416/SCAR/Beryl): moderate vertical, Beryl has late sideways kick
     - DMr/SR: single-shot, no sustained pull needed
     - SMG: low vertical, fast fire rate
     - LMG: high vertical, long burst

3. **Fire-rate estimation** — shots per second from firing-detector rising edges:
     M416≈0.092s, AKM≈0.100s, Beryl≈0.086s, UMP45≈0.067s, Vector≈0.053s

Usage in pipeline:
    wd = WeaponDetector(cfg)
    weapon = wd.detect(frame, firing_history)  # -> "m416" | "akm" | ... | None
    if weapon and weapon != cfg.spray_pattern:
        recoil.set_spray(weapon)

The detector is lightweight (one crop + simple heuristics per tick), no extra
model inference needed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np


# --- Known weapon database ---------------------------------------------------

@dataclass(frozen=True)
class WeaponInfo:
    name: str               # display name (Chinese)
    pattern_key: str        # key into SPRAY_PATTERNS
    mag_sizes: tuple[int, ...]  # possible magazine sizes (base/extended)
    fire_interval_s: float  # seconds between shots (approx)
    recoil_class: str       # ar | smg | dmr | sr | lmg | pistol


WEAPONS: list[WeaponInfo] = [
    WeaponInfo("M416", "m416", (30, 40), 0.092, "ar"),
    WeaponInfo("AKM", "akm", (30, 40), 0.100, "ar"),
    WeaponInfo("Beryl M762", "beryl762", (30, 40), 0.086, "ar"),
    WeaponInfo("SCAR-L", "m416", (30, 40), 0.096, "ar"),       # shares m416 curve
    WeaponInfo("QBZ95", "m416", (30, 40), 0.092, "ar"),        # similar to M416
    WeaponInfo("G36C", "m416", (30, 40), 0.086, "ar"),
    WeaponInfo("M16A4", "akm", (30,), 0.050, "ar"),            # burst, use akm-ish
    WeaponInfo("Vector", "ump45", (19, 33), 0.053, "smg"),
    WeaponInfo("UMP45", "ump45", (25, 35), 0.067, "smg"),
    WeaponInfo("MP5K", "ump45", (30, 40), 0.067, "smg"),
    WeaponInfo("UZI", "ump45", (25, 35), 0.048, "smg"),
    WeaponInfo("TP-9", "ump45", (20, 30), 0.067, "smg"),
    WeaponInfo("M249", "m249", (75, 100, 150), 0.075, "lmg"),
    WeaponInfo("DP-28", "m249", (47,), 0.110, "lmg"),
    WeaponInfo("Kar98k", "sniper", (5,), 1.9, "sr"),           # bolt-action ~1.9s
    WeaponInfo("M24", "sniper", (5, 7), 1.8, "sr"),
    WeaponInfo("AWM", "sniper", (5, 7), 1.85, "sr"),
    WeaponInfo("Mosin-Nagant", "sniper", (7,), 1.9, "sr"),
    WeaponInfo("SKS", "sks", (10, 20), 0.13, "dmr"),
    WeaponInfo("Mini14", "mini14", (20, 30), 0.11, "dmr"),
    WeaponInfo("SLR", "akm", (10, 20), 0.16, "dmr"),           # heavy single-tap
    WeaponInfo("QBU", "mini14", (10, 20), 0.11, "dmr"),
    WeaponInfo("VSS", "mini14", (10, 20), 0.13, "dmr"),
]

# Quick lookup by pattern_key
PATTERN_KEYS = {w.pattern_key for w in WEAPONS}


# --- Recoil signature profiles -----------------------------------------------

@dataclass
class FireSignature:
    """Accumulated fire-rate + drift stats for weapon classification."""
    shot_times: list[float] = field(default_factory=list)  # timestamps of rising edges
    drift_samples: list[tuple[float, float]] = field(default_factory=list)  # (t, dy_drift)

    @property
    def fire_interval(self) -> float | None:
        """Average interval between shots (seconds)."""
        if len(self.shot_times) < 3:
            return None
        intervals = [self.shot_times[i + 1] - self.shot_times[i]
                     for i in range(len(self.shot_times) - 1)]
        # filter outliers (>2x median)
        med = sorted(intervals)[len(intervals) // 2]
        good = [iv for iv in intervals if iv < med * 2.5 and iv > 0.02]
        return sum(good) / len(good) if good else None

    @property
    def avg_drift_rate(self) -> float | None:
        """Average vertical drift per shot (px/shot)."""
        if len(self.drift_samples) < 3:
            return None
        rates = [dy for _, dy in self.drift_samples]
        return sum(rates) / len(rates)

    def reset(self):
        self.shot_times.clear()
        self.drift_samples.clear()


# --- Main detector ------------------------------------------------------------

@dataclass
class WeaponDetectConfig:
    enabled: bool = True
    # HUD ammo region (fraction of frame width/height from bottom-right)
    hud_x_frac: float = 0.82   # left edge of ammo crop
    hud_y_frac: float = 0.88   # top edge of ammo crop
    hud_w_frac: float = 0.14   # width of ammo crop
    hud_h_frac: float = 0.06   # height of ammo crop
    # Confidence threshold for fire-rate classification
    fire_rate_tolerance: float = 0.025  # seconds tolerance for matching
    # Minimum shots before committing to a weapon ID
    min_shots_for_id: int = 4
    # Cooldown between re-classifications (seconds)
    reclassify_cooldown_s: float = 3.0


class WeaponDetector:
    """Detects current weapon from fire-rate signature + optional HUD ammo read."""

    def __init__(self, cfg: WeaponDetectConfig | None = None):
        self.cfg = cfg or WeaponDetectConfig()
        self.sig = FireSignature()
        self._last_classify_t: float = 0.0
        self._current_weapon: str | None = None  # pattern_key
        self._current_name: str | None = None    # display name

    @property
    def current(self) -> str | None:
        """Current detected weapon pattern key (e.g. 'm416', 'akm')."""
        return self._current_weapon

    @property
    def current_name(self) -> str | None:
        """Human-readable weapon name."""
        return self._current_name

    # --- Public API ---------------------------------------------------------

    def on_shot(self, t: float | None = None):
        """Call on each firing rising edge (one shot)."""
        now = t or time.time()
        self.sig.shot_times.append(now)
        # keep last 20 shots only
        if len(self.sig.shot_times) > 20:
            self.sig.shot_times = self.sig.shot_times[-20:]

    def on_drift_sample(self, dy: float, t: float | None = None):
        """Call with vertical drift measurement during firing."""
        now = t or time.time()
        self.sig.drift_samples.append((now, dy))
        if len(self.sig.drift_samples) > 30:
            self.sig.drift_samples = self.sig.drift_samples[-30:]

    def detect(self, frame: np.ndarray | None = None) -> str | None:
        """Attempt weapon classification. Returns pattern_key or None.

        Strategy priority:
          1. Fire-rate match (most reliable once enough shots accumulated)
          2. HUD ammo count (if frame provided and region readable)
          3. Drift rate heuristic (fallback for AR subtypes)
        """
        if not self.cfg.enabled:
            return None

        # Cooldown check
        now = time.time()
        if now - self._last_classify_t < self.cfg.reclassify_cooldown_s:
            return self._current_weapon

        result = None

        # Strategy 1: fire-rate fingerprint
        interval = self.sig.fire_interval
        if interval is not None and len(self.sig.shot_times) >= self.cfg.min_shots_for_id:
            result = self._match_by_fire_rate(interval)

        # Strategy 2: HUD ammo (if frame available)
        if result is None and frame is not None:
            mag_count = self._read_ammo_count(frame)
            if mag_count is not None:
                result = self._match_by_mag(mag_count, interval)

        # Strategy 3: drift rate for AR disambiguation
        if result is None and interval is not None:
            drift_rate = self.sig.avg_drift_rate
            if drift_rate is not None:
                result = self._classify_by_drift(interval, drift_rate)

        if result is not None:
            self._current_weapon = result[0]
            self._current_name = result[1]
            self._last_classify_t = now

        return self._current_weapon

    def reset(self):
        """Reset after weapon switch (e.g. holster/paint)."""
        self.sig.reset()
        self._current_weapon = None
        self._current_name = None
        self._last_classify_t = 0.0

    # --- Internal matching ---------------------------------------------------

    def _match_by_fire_rate(self, interval: float) -> tuple[str, str] | None:
        """Find weapon(s) whose fire_interval matches observed."""
        tol = self.cfg.fire_rate_tolerance
        candidates = [w for w in WEAPONS if abs(w.fire_interval_s - interval) < tol]
        if not candidates:
            return None
        # Prefer the first match (ordered by commonality)
        best = candidates[0]
        return (best.pattern_key, best.name)

    def _match_by_mag(self, mag_count: int,
                      fire_interval: float | None) -> tuple[str, str] | None:
        """Narrow weapons by magazine size."""
        candidates = [w for w in WEAPONS if mag_count in w.mag_sizes]
        if not candidates:
            return None
        # If we also have fire-rate, use it to disambiguate
        if fire_interval is not None:
            tol = self.cfg.fire_rate_tolerance * 2
            narrowed = [w for w in candidates
                        if abs(w.fire_interval_s - fire_interval) < tol]
            if narrowed:
                best = narrowed[0]
                return (best.pattern_key, best.name)
        # Single candidate or no fire-rate info
        if len(candidates) == 1:
            best = candidates[0]
            return (best.pattern_key, best.name)
        # Multiple candidates with same mag — can't disambiguate yet
        return None

    def _classify_by_drift(self, interval: float,
                           drift_rate: float) -> tuple[str, str] | None:
        """Use vertical drift rate to distinguish AR subtypes."""
        # Beryl has highest drift (~5.2 peak), AKM moderate (~4.6), M416 lowest (~3.2)
        if interval < 0.07:
            return ("ump45", "SMG")  # fast fire = SMG class
        if interval > 0.15:
            return ("sniper", "SR/DMR")  # slow fire = sniper
        # AR range — use drift to pick
        if drift_rate > 4.8:
            return ("beryl762", "Beryl M762")
        elif drift_rate > 3.8:
            return ("akm", "AKM")
        else:
            return ("m416", "M416/AR")

    def _read_ammo_count(self, frame: np.ndarray) -> int | None:
        """Crop HUD ammo region and attempt digit extraction.

        Simple approach: threshold the bright digits on dark HUD background,
        count connected components or use aspect-ratio heuristics to estimate
        digit count, then match against known mag sizes.

        This is intentionally lightweight — no OCR dependency. A more robust
        version could use pytesseract but that adds a system dep.
        """
        h, w = frame.shape[:2]
        x1 = int(w * self.cfg.hud_x_frac)
        y1 = int(h * self.cfg.hud_y_frac)
        x2 = min(x1 + int(w * self.cfg.hud_w_frac), w)
        y2 = min(y1 + int(h * self.cfg.hud_h_frac), h)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        # Convert to grayscale and threshold (HUD text is bright on dark bg)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Otsu threshold
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Find contours (digits)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        # Filter: digits are roughly square-ish, not too small
        digit_boxes = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            area = cw * ch
            aspect = cw / max(ch, 1)
            if area > 40 and 0.3 < aspect < 3.0:
                digit_boxes.append((x, y, cw, ch))

        if not digit_boxes:
            return None

        # Sort left-to-right by x position
        digit_boxes.sort(key=lambda b: b[0])

        # Simple digit recognition via template-free approach:
        # Count distinct vertical strokes (columns with bright pixels)
        # This is rough but works for the ammo display format "30/40" or "5"
        # We'll extract the number before "/" if present, else all digits.

        # For now: estimate digit count from box positions and try to match
        # known mag sizes. The first group of digits = current ammo in magazine.
        n_digits = len(digit_boxes)
        if n_digits == 0:
            return None

        # Heuristic: if we see a "/" separator (wider gap), split groups
        gaps = [digit_boxes[i + 1][0] - (digit_boxes[i][0] + digit_boxes[i][2])
                for i in range(len(digit_boxes) - 1)]
        avg_w = sum(b[2] for b in digit_boxes) / len(digit_boxes)

        # Find split point (gap > 1.5x average width suggests "/" separator)
        split_idx = None
        for i, gap in enumerate(gaps):
            if gap > avg_w * 1.5:
                split_idx = i + 1
                break

        if split_idx is not None:
            # Digits before split = current ammo count
            first_group = digit_boxes[:split_idx]
        else:
            first_group = digit_boxes

        # Rough digit value estimation using contour area as proxy
        # (more digits packed in same height = different numbers)
        # For robustness, just try matching total digit count against known mags
        estimated_mag = self._estimate_from_digit_count(first_group, gray)
        return estimated_mag

    def _estimate_from_digit_count(self, boxes: list, gray: np.ndarray) -> int | None:
        """Estimate magazine size from detected digit region.

        Lightweight approach: measure the total bright pixel density in the
        first-group region and match against known mag sizes by count of digits.
        1 digit = single-digit mag (5, 7), 2 digits = 10-47, 3 digits = 75+.
        """
        n = len(boxes)
        if n == 1:
            # Single digit: could be 5, 7, or a two-digit starting with small num
            # Check brightness density to distinguish
            return None  # ambiguous, let fire-rate handle it
        elif n == 2:
            # Two digits: 10-47 range. Common PUBG mags: 19, 20, 25, 30, 33, 35, 40, 47
            # Without OCR we can't read exact value — return None and rely on fire-rate
            return None
        elif n >= 3:
            # Three digits: 75+ (LMG territory)
            return 100  # approximate for M249

        return None


# --- Spray pattern mapping for new weapons ------------------------------------

#: Fallback mappings: weapon pattern_key -> closest SPRAY_PATTERNS key.
_SPRAY_FALLBACKS: dict[str, str | None] = {
    "ump45": "m416",   # SMG: gentler than AR, m416 curve is close enough
    "sniper": None,     # bolt-action: no spray needed
    "sks": "akm",      # DMR: single-tap heavy, akm-ish
    "mini14": "m416",  # DMR: lighter recoil
    "m249": "beryl762",# LMG: heavy climb like beryl
}


def resolve_pattern_key(weapon_pattern_key: str) -> str:
    """Resolve a weapon's pattern_key to the actual SPRAY_PATTERNS key.

    Returns the weapon's own key if it exists in SPRAY_PATTERNS, otherwise
    follows the fallback mapping.  Returns *weapon_pattern_key* itself when
    no mapping is found (caller can decide what to do).
    """
    from .recoil import SPRAY_PATTERNS
    if weapon_pattern_key in SPRAY_PATTERNS:
        return weapon_pattern_key
    fb = _SPRAY_FALLBACKS.get(weapon_pattern_key)
    if fb and fb in SPRAY_PATTERNS:
        return fb
    return weapon_pattern_key  # unknown — let caller handle


def get_spray_for_weapon(pattern_key: str) -> list[float]:
    """Get the spray curve for a detected weapon. Falls back to closest match."""
    from .recoil import SPRAY_PATTERNS
    if pattern_key in SPRAY_PATTERNS and SPRAY_PATTERNS[pattern_key]:
        return SPRAY_PATTERNS[pattern_key]
    fb = _SPRAY_FALLBACKS.get(pattern_key)
    if fb and fb in SPRAY_PATTERNS:
        return SPRAY_PATTERNS[fb]
    return []  # no spray (sniper bolt-action)


def weapon_needs_spray(pattern_key: str | None) -> bool:
    """Whether this weapon benefits from recoil compensation."""
    if pattern_key is None:
        return True  # unknown = assume yes
    info = next((w for w in WEAPONS if w.pattern_key == pattern_key), None)
    if info is None:
        return True
    # Bolt-action snipers don't need spray (single shot + bolt cycle)
    return info.recoil_class not in ("sr",)