"""Smoke test: synthetic stereo bursts -> bearing sign + onset classification.

v2 note: the analyzer's gate is HF-diff based (first-difference energy vs EMA),
so a pure 440Hz sine has almost no high-frequency content and never fires —
real game sounds are transients with a crack component. `burst()` therefore
mixes tone + noise-crack, exactly like gunshot()/footstep() in test_scenarios.py.
Bursts are separated by silence blocks so the EMA re-arms between them.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pubg_esp.audio_bearing import AudioBearingAnalyzer, SoundEventRing, SoundEvent
from pubg_esp.config import Config


def tone(n: int, sr: int = 48000, freq: float = 440.0) -> np.ndarray:
    t = np.arange(n) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def burst(n: int, sr: int = 48000, seed: int = 7) -> np.ndarray:
    """Tone + highpassed noise crack — a transient the HF gate can see."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n).astype(np.float32)
    k = max(1, int(sr * 0.0006))
    smooth = np.convolve(noise, np.ones(k) / k, mode="same")
    crack = (noise - smooth) * 0.5          # broadband HF component
    return tone(n) + crack


def main() -> None:
    cfg = Config()
    an = AudioBearingAnalyzer(cfg)
    n = an.win

    def feed(block: np.ndarray, repeats: int = 6):
        """Feed `repeats` blocks; return the strongest event emitted."""
        ev_best = None
        for _ in range(repeats):
            ev = an.process_block(block)
            if ev and (ev_best is None or ev.strength > ev_best.strength):
                ev_best = ev
        # let the kind window drain + EMA settle before the next burst
        for _ in range(4):
            an.process_block(np.zeros((n, 2), dtype=np.float32))
        return ev_best

    # 1) silence warm-up to seed the energy EMA
    for _ in range(4):
        an.process_block(np.zeros((n, 2), dtype=np.float32))

    # 2) loud LEFT-panned burst -> negative bearing (left)
    b = burst(n)
    left = np.stack([b, b * 0.15], axis=1)   # L >> R
    ev_l = feed(left)
    assert ev_l is not None, "no onset fired on left burst"
    print(f"left burst : bearing={ev_l.bearing_deg:+.1f} deg  strength={ev_l.strength:.2f}  kind={ev_l.kind}")
    assert ev_l.bearing_deg < -30, f"expected strong LEFT bearing, got {ev_l.bearing_deg}"

    # 3) loud RIGHT-panned burst -> positive bearing (right)
    right = np.stack([b * 0.15, b], axis=1)  # R >> L
    ev_r = feed(right)
    assert ev_r is not None, "no onset fired on right burst"
    print(f"right burst: bearing={ev_r.bearing_deg:+.1f} deg  strength={ev_r.strength:.2f}  kind={ev_r.kind}")
    assert ev_r.bearing_deg > 30, f"expected strong RIGHT bearing, got {ev_r.bearing_deg}"

    # 4) gunshot classification: very loud burst should be >= gunshot_strength
    loud = np.stack([b, b], axis=1) * 2.5
    ev_g = feed(loud)
    assert ev_g is not None and ev_g.kind == "gunshot", f"expected gunshot, got {ev_g}"
    print(f"loud burst : kind={ev_g.kind}  strength={ev_g.strength:.2f}")

    # 5) ring TTL behaviour
    ring = SoundEventRing()
    ring.push(SoundEvent(bearing_deg=-40, strength=0.6, kind="gunshot"))
    assert len(ring.active(1.2)) == 1
    print("ring TTL   : ok")

    print("\nALL AUDIO TESTS PASSED")


if __name__ == "__main__":
    main()