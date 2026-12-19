"""Per-group event dump for the scenario regression — why does each case fail?

Rebuilds every scenario track (same code as test_scenarios.py), runs it through
the analyzer, and prints: injected cases vs all emitted events with bearing /
strength / kind / dt. This is what tells you whether a FAIL is a miss, a
mismatch onto a neighbour's tail block, or a wrong side.

Usage:  .venv/bin/python scripts/diag_scenarios.py [A|B|C|D|E|F|G|H] [--win MS]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import dataclasses  # noqa: E402

import test_scenarios as ts  # noqa: E402
from pubg_esp.audio_bearing import AudioBearingAnalyzer  # noqa: E402
from pubg_esp.config import Config  # noqa: E402


def dump(group: str, cfg: Config) -> None:
    builders = {
        "A": ts.scenario_bearing_sweep, "B": ts.scenario_levels,
        "C": ts.scenario_noise, "D": ts.scenario_rapid_fire,
        "E": ts.scenario_mixed, "F": ts.scenario_footstep_only,
        "G": ts.scenario_footstep_walk, "H": ts.scenario_footstep_noise,
    }
    fn = builders[group]

    # rebuild the track exactly like the scenario does: monkeypatch run_track
    captured: dict[str, object] = {}
    orig_run = ts.run_track

    def spy(track, cfg_):  # noqa: ANN001
        captured["track"] = track
        return orig_run(track, cfg_)

    ts.run_track = spy
    cases, events = fn(cfg)
    ts.run_track = orig_run
    track = captured.get("track")

    print(f"\n=== group {group}: {fn.__name__}  "
          f"{len(events)} events / {len(cases)} injected ===")
    if track is not None:
        # per-block energy profile so bed vs transient is visible
        an = AudioBearingAnalyzer(cfg)
        win = an.win
        print(f"  (win={cfg.window_ms}ms, floor={cfg.min_energy_floor}, "
              f"ratio={cfg.onset_ratio})")

    ts.judge(cases, events)
    for c in cases:
        ev = ts.match(events, c.t_s)
        got = f"{ev.bearing_deg:+7.1f} str={ev.strength:.3f} {ev.kind:<8} dt={ev.t - c.t_s:+.2f}" \
            if ev else "-- MISSED --"
        print(f"  want t={c.t_s:6.2f} b={c.bearing_deg:+7.1f} g={c.gain:4.2f} "
              f"{c.kind:<8} -> {got}")

    print("  --- all events ---")
    for e in sorted(events, key=lambda x: x.t):
        print(f"    t={e.t:6.2f} b={e.bearing_deg:+7.1f} str={e.strength:.3f} {e.kind}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("group", nargs="?", default=None, help="A..H or all")
    p.add_argument("--win", type=int, default=None, help="override window_ms")
    a = p.parse_args()

    cfg = Config()
    if a.win:
        cfg = dataclasses.replace(cfg, window_ms=a.win)

    groups = list(a.group.upper()) if a.group else "ABCDEFGH"
    for g in groups:
        dump(g, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
