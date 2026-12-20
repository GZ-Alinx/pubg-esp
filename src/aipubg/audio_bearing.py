"""Stereo sound bearing: game audio block -> direction of the sound.

Method (v1): inter-channel level difference. A sound panned to the left has a
louder left channel; pan = (L - R) / (L + R) maps to a bearing of -90..+90
degrees around the player (0 = straight ahead/behind axis, negative = left).

v2 adds front/back separation from the HRTF spectral cue. Pure stereo panning
cannot separate front from back — but the pinna notch can: measured on
synthesized HRTF cues (probe fb8..fb29), HF L/R ratio is set by pan alone and
says nothing about front/back; what differs is the *absolute* HF energy of the
onset block. Front sources read 1.2e-2 .. 4.8e-1, rear sources top out at
1.5e-3 even for a full-power gunshot (the pinna notch eats most of the HF), and
a bed-only track tops around 9e-5 — so `back_hf_min` sits in the empty band
between front-min and back-max with ~8x margin on either side.

Onset detection uses two windows over the same block stream:

* gate window (`window_ms`, short): first-difference ("HF") energy of each
  channel vs an EMA with an absolute floor. A footstep is a sharp transient;
  ambience beds are smooth, so HF energy separates them by ~30x even when the
  bed's raw energy would drown a quiet step (the H-scenario miss mode).
* kind window (`kind_window_ms`, longer): raw energy from the onset block's
  start, sqrt-scaled. A gunshot keeps its thump across the whole window while
  a footstep decays away, so this splits the two kinds even though the short
  gate window alone cannot (50ms of a crack reads < threshold).

Bearing is read from the onset block itself; near-centre onsets fall back to
a smoothed EMA because pan carries no side information there.

Front/back: the HF energy captured at gate fire decides `front`/`back`. It must
be the *onset* block's value, not the firing block's — a rear gunshot often fires
one or two blocks late (the EMA is still climbing from the attack), and by then
HF has already decayed into footstep territory. The onset block is stored in the
pending tuple precisely so this survives that lag.

Kind compensation: a rear source loses HF energy to the pinna notch, which also
drags its kind-window strength down (measured back g=1.0 reads 0.148 vs front
0.393 — ~2.7x). Without correction every rear gunshot classifies as a footstep.
`gunshot_strength_back` lowers the threshold when the cue says "behind".
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .logger import get_logger

log = get_logger("audio")


@dataclass
class SoundEvent:
    bearing_deg: float      # -90 (left) .. +90 (right)
    strength: float         # normalized 0..1-ish energy
    kind: str               # "gunshot" | "footstep"
    t: float = field(default_factory=time.time)
    front: bool | None = None   # True=frontal, False=behind (None=unknown)


class AudioBearingAnalyzer:
    """Feed it stereo blocks (N, 2) float; it emits SoundEvents on onsets."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.win = max(1, int(self.cfg.sample_rate * self.cfg.window_ms / 1000))
        self.kind_win = max(1, int(self.cfg.sample_rate * self.cfg.kind_window_ms / 1000))
        self._energy_ema: float | None = None
        self._bearing_ema: float = 0.0   # fallback for near-centre onsets only
        # pending onset: (bearing, t, sample_buf, onset_hf) captured at gate fire;
        # strength/kind/front filled once enough samples accumulate for kind window
        self._pending: tuple[float, float, list[np.ndarray], float] | None = None

    def bearing_of(self, block: np.ndarray) -> float:
        """Bearing angle for one stereo block, no onset gating.

        Constant-power pan is monotonic and near-linear on the -90..+90 axis
        (measured: true -60deg reads ~-78deg, i.e. slightly *expanded* at hard
        pans, not compressed). `pan_gain` / `pan_offset_deg` are a linear trim
        for real game audio; both default to identity until calibrated on the
        actual output device (see test_scenarios.py).
        """
        l = float(np.mean(block[:, 0] ** 2))
        r = float(np.mean(block[:, 1] ** 2))
        pan = (l - r) / (l + r + 1e-9)      # >0 => left louder
        raw = -pan * 90.0                    # left => negative degrees
        deg = raw * self.cfg.pan_gain + self.cfg.pan_offset_deg
        return float(max(-90.0, min(90.0, deg)))

    def _is_front(self, onset_hf: float) -> bool | None:
        """Front/back from the HRTF spectral cue (absolute HF magnitude)."""
        if self.cfg.back_hf_min <= 0:
            return None                      # disabled
        return onset_hf >= self.cfg.back_hf_min

    def _kind_of(self, strength: float, front: bool | None) -> str:
        """Gunshot/footstep split, threshold relaxed for rear sources.

        The pinna notch costs a rear source ~2.7x of kind-window energy at equal
        gain, so its raw strength lands in the footstep band even for a full-power
        gunshot. `gunshot_strength_back` (default 0.6x) compensates; front stays on
        the calibrated threshold.
        """
        thr = self.cfg.gunshot_strength
        if front is False:
            thr *= getattr(self.cfg, "gunshot_strength_back", 0.6)
        return "gunshot" if strength >= thr else "footstep"

    def process_block(self, block: np.ndarray, t: float | None = None) -> SoundEvent | None:
        """`t` stamps the event time — pass video time for offline playback.

        Onset gate: HF (first-difference) energy of the short gate window vs a
        running EMA with an absolute floor. The EMA decays toward current energy
        on *every* block (including fired ones, just slower) so a loud burst
        cannot freeze the threshold high and mask the next quiet transient —
        that was the B/F/G/H miss mode. HF energy is what makes footsteps under
        an ambience bed detectable: beds are smooth rumble, steps are cracks.

        Bearing: the event reports the onset block's own instantaneous bearing.
        A smoothed EMA of every block drags hard pans toward centre (silence
        blocks read ~0deg) and cold-starts at 0, so it is kept only as a
        fallback for near-centre onsets where pan carries no signal anyway.

        Kind: raw energy over the longer kind window starting at the onset
        block's first sample. Since the caller feeds one gate block at a time,
        we accumulate samples after the onset until kind_win is reached, then
        emit. A gunshot's thump fills the whole window; a footstep decays away
        within it — that splits the two kinds when the short HF gate alone
        cannot (a 50ms crack reads below the strength threshold).

        Front/back: decided from the onset block's HF energy captured at fire.
        """
        if block.ndim != 2 or block.shape[1] < 2 or len(block) == 0:
            return None
        block = block[:, :2].astype(np.float64)

        bearing = self.bearing_of(block)

        # HF energy of the gate window: mean squared first difference per channel.
        # np.diff along samples approximates a high-pass; smooth beds contribute
        # almost nothing, transients dominate.
        if len(block) < 2:
            return None
        d = np.diff(block, axis=0)
        hf_energy = float(np.mean(d[:, 0] ** 2)) + float(np.mean(d[:, 1] ** 2))

        # onset gate against running HF-energy EMA with absolute floor
        if self._energy_ema is None:
            self._energy_ema = hf_energy
            return None
        threshold = max(self._energy_ema * self.cfg.onset_ratio,
                        self.cfg.min_energy_floor)
        fired = hf_energy > threshold and hf_energy > self.cfg.min_strength

        # decay toward current energy; hold back a little while firing so one
        # loud burst does not instantly re-arm the gate on its own tail
        alpha = 0.1 if fired else 0.25
        self._energy_ema = (1 - alpha) * self._energy_ema + alpha * hf_energy

        event_t = t if t is not None else time.time()

        # --- pending kind-window accumulation ---
        # If a previous onset is still waiting for samples, append this block.
        result: SoundEvent | None = None
        if self._pending is not None:
            pend_bearing, pend_t, buf, pend_hf = self._pending  # type: ignore[misc]
            buf.append(block)
            total = sum(len(b) for b in buf)
            if total >= self.kind_win:
                kind_buf = np.concatenate(buf, axis=0)[: self.kind_win]
                kl = float(np.mean(kind_buf[:, 0] ** 2))
                kr = float(np.mean(kind_buf[:, 1] ** 2))
                e_raw = kl + kr          # total stereo energy (not per-channel avg)
                strength = min(1.0, math.sqrt(e_raw))
                front = self._is_front(pend_hf)
                kind = self._kind_of(strength, front)
                result = SoundEvent(bearing_deg=pend_bearing, strength=strength,
                                    kind=kind, t=pend_t, front=front)
                self._pending = None

        # --- onset gate fire ---
        if fired and self._pending is None:
            # near-centre onset: pan is meaningless there (a source straight ahead
            # reads ~0deg with no side information), fall back to the EMA of recent
            # audible blocks; otherwise trust the onset block itself
            if hf_energy > self.cfg.min_strength:
                a = self.cfg.smoothing_alpha
                self._bearing_ema = a * bearing + (1 - a) * self._bearing_ema
            event_bearing = self._bearing_ema if abs(bearing) < 8.0 else bearing

            # start accumulating kind-window samples from this block forward;
            # keep the onset HF so front/back survives a late fire
            self._pending = (event_bearing, event_t, [block], hf_energy)

            # if the onset block alone already spans the kind window, emit now
            total = len(block)
            if total >= self.kind_win:
                kl = float(np.mean(block[:, 0] ** 2))
                kr = float(np.mean(block[:, 1] ** 2))
                e_raw = kl + kr          # total stereo energy (not per-channel avg)
                strength = min(1.0, math.sqrt(e_raw))
                front = self._is_front(hf_energy)
                kind = self._kind_of(strength, front)
                result = SoundEvent(bearing_deg=event_bearing, strength=strength,
                                    kind=kind, t=event_t, front=front)
                self._pending = None

        return result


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


def _find_loopback_device() -> int | None:
    """Auto-detect a WASAPI loopback device on Windows.

    Returns the device index of the first stereo input that looks like a
    loopback capture (name contains 'loopback', 'what u hear', 'mix', or
    'stereo mix'), or None if no match found.
    """
    import sys
    if sys.platform != "win32":
        return None

    try:
        import sounddevice as sd
        devices = sd.query_devices()
        # Look for input devices with loopback-like names
        candidates = []
        for i, dev in enumerate(devices):
            if dev.get("max_input_channels", 0) >= 2:
                name = dev.get("name", "").lower()
                if any(kw in name for kw in ("loopback", "what u hear",
                                              "stereo mix", "mix", "wave out",
                                              "\u4e3b\u58f0\u97f3\u6355\u83b7",  # 主声音捕获驱动程序 (Stereo Mix CN)
                                              "\u58f0\u97f3\u6620\u5c04\u5668")):  # 声音映射器 (Sound Mapper CN)
                    candidates.append(i)

        # If no keyword match, try WASAPI host API enumeration
        if not candidates:
            try:
                hostapis = sd.query_hostapis()
                wasapi_idx = None
                for hi, api in enumerate(hostapis):
                    if "WASAPI" in api.get("name", ""):
                        wasapi_idx = hi
                        break
                if wasapi_idx is not None:
                    # Find default output device and look for its loopback pair
                    default_out = sd.default.device[1]  # output device index
                    if isinstance(default_out, int) and default_out >= 0:
                        out_dev = devices[default_out]
                        out_name = out_dev.get("name", "")
                        # WASAPI loopback devices typically share the same name
                        for i, dev in enumerate(devices):
                            if (dev.get("max_input_channels", 0) >= 2
                                    and dev.get("hostapi") == wasapi_idx
                                    and out_name in dev.get("name", "")):
                                candidates.append(i)
            except Exception:
                pass

        if candidates:
            log.info("[loopback] auto-detected device #%d (%s)",
                     candidates[0], devices[candidates[0]].get("name", "?"))
            return candidates[0]
        else:
            # Dump all input devices for diagnostics
            log.warning("[loopback] no loopback device found by keyword or WASAPI match")
            log.info("[loopback] available input devices:")
            for i, dev in enumerate(devices):
                if dev.get("max_input_channels", 0) >= 1:
                    ch = dev["max_input_channels"]
                    sr = dev.get("default_samplerate", 0)
                    log.info("[loopback]   #%d  %s  (in_ch=%d, sr=%.0f)", i, dev.get("name", "?"), ch, sr)
    except Exception as e:
        log.error("[loopback] detection failed: %s", e)

    return None


def start_loopback_capture(
    analyzer: AudioBearingAnalyzer,
    ring: SoundEventRing,
    device: int | str | None = None,
) -> "threading.Thread":
    """Capture default/loopback stereo output and feed the analyzer.

    On Windows prefer a WASAPI loopback device (see README); pass its index
    as `device`. If device is None on Windows, auto-detects a suitable
    loopback device. Uses sounddevice raw InputStream in a daemon thread.
    """
    import sys
    import sounddevice as sd

    cfg = analyzer.cfg

    # Auto-detect loopback device on Windows if not specified
    resolved_device = device
    if resolved_device is None and sys.platform == "win32":
        resolved_device = _find_loopback_device()
        if resolved_device is None:
            log.warning("[loopback] no loopback device found, using default input")
            log.warning("[loopback] (may capture mic instead of game audio)")

    def _cb(indata, frames, time_info, status):  # noqa: ANN001, ANN202
        ev = analyzer.process_block(np.asarray(indata))
        if ev is not None:
            ring.push(ev)

    stream = sd.InputStream(
        samplerate=cfg.sample_rate,
        channels=2,
        dtype="float32",
        blocksize=analyzer.win,
        device=resolved_device,
        callback=_cb,
    )
    stream.start()

    # InputStream (callback mode) has no .wait(); use an Event to keep thread alive.
    stop_event = threading.Event()
    stream._aipubg_stop = stop_event  # attach for optional cleanup

    def _keep_alive():
        stop_event.wait()
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass

    th = threading.Thread(target=_keep_alive, daemon=True)
    th.start()
    return th


def list_audio_devices() -> None:
    """Print all audio devices with indices for manual selection."""
    import sounddevice as sd

    print(sd.query_devices())