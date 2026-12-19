"""Stereo sound bearing: game audio block -> direction of the sound.

Method (v1): inter-channel level difference. A sound panned to the left has a
louder left channel; pan = (L - R) / (L + R) maps to a bearing of -90..+90
degrees around the player (0 = straight ahead/behind axis, negative = left).

Known v1 limitation: pure stereo panning cannot separate front from back.
v2 options: HRTF spectral cues, or a 3rd virtual channel via matrix decode.

Onset detection: block energy vs an EMA of recent energy; a spike over
`onset_ratio` fires a SoundEvent (gunshot vs footstep by strength).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .config import Config


@dataclass
class SoundEvent:
    bearing_deg: float      # -90 (left) .. +90 (right)
    strength: float         # normalized 0..1-ish energy
    kind: str               # "gunshot" | "footstep"
    t: float = field(default_factory=time.time)


class AudioBearingAnalyzer:
    """Feed it stereo blocks (N, 2) float; it emits SoundEvents on onsets."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.win = max(1, int(self.cfg.sample_rate * self.cfg.window_ms / 1000))
        self._energy_ema: float | None = None
        self._bearing_ema: float = 0.0

    def bearing_of(self, block: np.ndarray) -> float:
        """Bearing angle for one stereo block, no onset gating."""
        l = float(np.mean(block[:, 0] ** 2))
        r = float(np.mean(block[:, 1] ** 2))
        pan = (l - r) / (l + r + 1e-9)      # >0 => left louder
        return -pan * 90.0                   # left => negative degrees

    def process_block(self, block: np.ndarray) -> SoundEvent | None:
        if block.ndim != 2 or block.shape[1] < 2 or len(block) == 0:
            return None
        block = block[:, :2].astype(np.float64)

        el = float(np.mean(block[:, 0] ** 2))
        er = float(np.mean(block[:, 1] ** 2))
        energy = el + er

        bearing = self.bearing_of(block)
        a = self.cfg.smoothing_alpha
        self._bearing_ema = a * bearing + (1 - a) * self._bearing_ema

        # onset gate against running energy EMA
        if self._energy_ema is None:
            self._energy_ema = energy
            return None
        threshold = max(self._energy_ema * self.cfg.onset_ratio, 1e-6)
        fired = energy > threshold and energy > self.cfg.min_strength

        # decay the EMA toward current energy — but hold it while an onset is
        # firing, otherwise a sustained loud burst only triggers on block one
        if not fired:
            self._energy_ema = 0.9 * self._energy_ema + 0.1 * energy

        if not fired:
            return None

        strength = min(1.0, math.sqrt(energy))
        kind = "gunshot" if strength >= self.cfg.gunshot_strength else "footstep"
        return SoundEvent(bearing_deg=self._bearing_ema, strength=strength, kind=kind)


class SoundEventRing:
    """Thread-safe store of recent sound events with TTL expiry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[SoundEvent] = []

    def push(self, ev: SoundEvent) -> None:
        with self._lock:
            self._events.append(ev)

    def active(self, ttl_s: float, now: float | None = None) -> list[SoundEvent]:
        now = now if now is not None else time.time()
        with self._lock:
            self._events = [e for e in self._events if now - e.t <= ttl_s]
            return list(self._events)


def start_loopback_capture(
    analyzer: AudioBearingAnalyzer,
    ring: SoundEventRing,
    device: int | str | None = None,
) -> "threading.Thread":
    """Capture default/loopback stereo output and feed the analyzer.

    On Windows prefer a WASAPI loopback device (see README); pass its index
    as `device`. Uses sounddevice raw InputStream in a daemon thread.
    """
    import sounddevice as sd

    cfg = analyzer.cfg

    def _cb(indata, frames, time_info, status):  # noqa: ANN001, ANN202
        ev = analyzer.process_block(np.asarray(indata))
        if ev is not None:
            ring.push(ev)

    stream = sd.InputStream(
        samplerate=cfg.sample_rate,
        channels=2,
        dtype="float32",
        blocksize=analyzer.win,
        device=device,
        callback=_cb,
    )
    stream.start()

    th = threading.Thread(target=stream.wait, daemon=True)
    th.start()
    return th


def list_audio_devices() -> None:
    import sounddevice as sd

    print(sd.query_devices())