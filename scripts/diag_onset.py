"""Diagnostic: per-block energy/bearing trace for one scenario group.

Usage: .venv/bin/python scripts/diag_onset.py [group]   (default H)
Prints every block with e, raw bearing, EMA, threshold, fired flag around the
injected events so we can tune window_ms / onset_ratio / floor by eye.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pubg_esp.audio_bearing import AudioBearingAnalyzer  # noqa: E402
from pubg_esp.config import Config  # noqa: E402
import test_scenarios as ts  # noqa: E402


def trace(track: np.ndarray, cfg: Config, label: str) -> None:
    an = AudioBearingAnalyzer(cfg)
    win = an.win
    print(f"\n=== {label}  (win={cfg.window_ms}ms ratio={cfg.onset_ratio} "
          f"floor={cfg.min_energy_floor}) ===")
    for start in range(0, len(track), win):
        blk = track[start:start + win]
        if len(blk) == 0:
            continue
        el = float(np.mean(blk[:, 0] ** 2))
        er = float(np.mean(blk[:, 1] ** 2))
        e = el + er
        raw = an.bearing_of(blk)
        ev = an.process_block(blk, t=start / ts.SR)
        ema = an._energy_ema if an._energy_ema is not None else float("nan")
        thr = max(ema * cfg.onset_ratio, cfg.min_energy_floor)
        mark = f"  <<< FIRE {ev.kind} b={ev.bearing_deg:+.1f} s={ev.strength:.3f}" if ev else ""
        print(f"  t={start/ts.SR:6.2f} e={e:.5f} raw={raw:+7.1f} ema={ema:.5f} "
              f"thr={thr:.5f}{mark}")


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "H"
    cfg = Config()

    if which == "D":
        track = np.zeros((int(3.0 * ts.SR), 2), dtype=np.float32)
        blk = ts.gunshot(ts.SR)
        bearings = [-55.0, -48.0, 62.0, 70.0, -30.0, 45.0]
        for i in range(6):
            t = 0.5 + i * 0.28
            ts.add(track, ts.pan(blk, bearings[i]), t)
            print(f"inject {i}: t={t:.2f} b={bearings[i]:+.1f}")
        trace(track, cfg, "D rapid fire")

    elif which == "H":
        for lvl in (0.10, 0.25):
            dur = 4.6
            track = np.zeros((int(dur * ts.SR), 2), dtype=np.float32)
            track += ts.room_tone(ts.SR, dur, lvl, seed=5)
            f_blk = ts.footstep(ts.SR)
            for j, b in enumerate((-60.0, 45.0)):
                base = 0.4 + (j // 2) * 2.0
                t = base + (j % 2) * 0.7
                ts.add(track, ts.pan(f_blk, b), t, gain=0.35)
                print(f"inject: t={t:.2f} b={b:+.1f} bed={lvl}")
            trace(track, cfg, f"H footstep over bed {lvl}")

    elif which == "E":
        plan = [(0.5, -60.0, 1.0, "gunshot"), (1.2, 35.0, 0.18, "footstep"),
                (1.9, 72.0, 1.0, "gunshot"), (2.4, -20.0, 0.16, "footstep"),
                (3.1, -85.0, 1.0, "gunshot"), (3.6, 10.0, 0.20, "footstep")]
        dur = plan[-1][0] + 1.0
        track = np.zeros((int(dur * ts.SR), 2), dtype=np.float32)
        g_blk, f_blk = ts.gunshot(ts.SR), ts.footstep(ts.SR)
        for t, b, gain, kind in plan:
            ts.add(track, ts.pan(g_blk if kind == "gunshot" else f_blk, b), t, gain=gain)
            print(f"inject: t={t:.2f} b={b:+.1f} g={gain} {kind}")
        trace(track, cfg, "E mixed")

    elif which == "C":
        bearings = [-70.0, 25.0, 80.0]
        for lvl in (0.06, 0.18):
            dur = 3.4
            track = np.zeros((int(dur * ts.SR), 2), dtype=np.float32)
            base = 0.4 + int(lvl * 10)
            track += ts.room_tone(ts.SR, dur, lvl, seed=3)
            blk = ts.gunshot(ts.SR)
            for i, b in enumerate(bearings):
                t = base + (i % len(bearings)) * 0.7
                ts.add(track, ts.pan(blk, b), t)
                print(f"inject: t={t:.2f} b={b:+.1f} bed={lvl}")
            trace(track, cfg, f"C gunshot over bed {lvl}")


if __name__ == "__main__":
    main()