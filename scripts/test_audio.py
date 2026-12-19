"""Smoke test: synthetic stereo tones -> bearing sign + onset classification."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pubg_esp.audio_bearing import AudioBearingAnalyzer, SoundEventRing
from pubg_esp.config import Config


def tone(n: int, sr: int = 48000, freq: float = 440.0) -> np.ndarray:
    t = np.arange(n) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def main() -> None:
    cfg = Config()
    an = AudioBearingAnalyzer(cfg)
    n = an.win

    # 1) silence warm-up to seed the energy EMA
    for _ in range(4):
        an.process_block(np.zeros((n, 2), dtype=np.float32))

    # 2) loud LEFT-panned burst -> negative bearing (left)
    left = np.stack([tone(n), tone(n) * 0.15], axis=1)   # L >> R
    ev_l = None
    for _ in range(6):
        ev = an.process_block(left)
        if ev:
            ev_l = ev
    assert ev_l is not None, "no onset fired on left burst"
    print(f"left burst : bearing={ev_l.bearing_deg:+.1f} deg  strength={ev_l.strength:.2f}  kind={ev_l.kind}")
    assert ev_l.bearing_deg < -30, f"expected strong LEFT bearing, got {ev_l.bearing_deg}"

    # 3) loud RIGHT-panned burst -> positive bearing (right)
    right = np.stack([tone(n) * 0.15, tone(n)], axis=1)  # R >> L
    ev_r = None
    for _ in range(6):
        ev = an.process_block(right)
        if ev:
            ev_r = ev
    assert ev_r is not None, "no onset fired on right burst"
    print(f"right burst: bearing={ev_r.bearing_deg:+.1f} deg  strength={ev_r.strength:.2f}  kind={ev_r.kind}")
    assert ev_r.bearing_deg > 30, f"expected strong RIGHT bearing, got {ev_r.bearing_deg}"

    # 4) gunshot classification: very loud burst should be >= gunshot_strength
    loud = np.stack([tone(n), tone(n)], axis=1) * 2.5
    ev_g = None
    for _ in range(6):
        ev = an.process_block(loud)
        if ev and ev.strength > (ev_g.strength if ev_g else 0):
            ev_g = ev
    assert ev_g is not None and ev_g.kind == "gunshot", f"expected gunshot, got {ev_g}"
    print(f"loud burst : kind={ev_g.kind}  strength={ev_g.strength:.2f}")

    # 5) ring TTL behaviour
    ring = SoundEventRing()
    from pubg_esp.audio_bearing import SoundEvent
    ring.push(SoundEvent(bearing_deg=-40, strength=0.6, kind="gunshot"))
    assert len(ring.active(1.2)) == 1
    print("ring TTL   : ok")

    print("\nALL AUDIO TESTS PASSED")


if __name__ == "__main__":
    main()