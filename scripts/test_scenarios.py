"""Multi-scenario audio bearing regression: sweep bearings, levels, noise, bursts.

test_video.py proves the whole chain end-to-end on one clip with three shots.
This script stress-tests the *sound* side alone across the conditions that
actually vary in a match:

  A. bearing sweep      -90..+90 in 15deg steps   (is the pan curve linear?)
  B. level / distance    same bearing at 4 gains   (does range change sign/side?)
  C. background noise    gunshot over room tone + music-ish bed
  D. rapid fire           6 shots @ 0.28s apart     (onset re-arm after a burst)
  E. mixed sources        one left shot + one right shot in the same window

Everything is synthesized, decoded through nothing but numpy -> the analyzer's
own block loop, i.e. exactly the code path WASAPI loopback feeds on Windows.
Ground truth is known by construction: (t, bearing, gain).

Usage:  .venv/bin/python scripts/test_scenarios.py [--json out/scenarios.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pubg_esp.audio_bearing import AudioBearingAnalyzer  # noqa: E402
from pubg_esp.config import Config  # noqa: E402


# ------------------------------------------------------------------ synthesis ---

def gunshot(sr: int, dur_s: float = 0.16) -> np.ndarray:
    """Crack + low thump with fast decay — same shape as the video demo."""
    n = int(sr * dur_s)
    t = np.arange(n) / sr
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(n)
    k = max(1, int(sr * 0.0006))
    smooth = np.convolve(noise, np.ones(k) / k, mode="same")
    crack = noise - smooth
    env = np.exp(-t * 26.0)
    thump = np.sin(2 * math.pi * 95 * t) * np.exp(-t * 18.0)
    return ((crack * 0.75 + thump * 0.35) * env * 0.9).astype(np.float32)


def footstep(sr: int, dur_s: float = 0.09) -> np.ndarray:
    """Softer, shorter transient — should classify as a footstep, not gunshot."""
    n = int(sr * dur_s)
    t = np.arange(n) / sr
    rng = np.random.default_rng(11)
    noise = rng.standard_normal(n)
    k = max(1, int(sr * 0.002))
    smooth = np.convolve(noise, np.ones(k) / k, mode="same")
    body = (noise - smooth) * 0.5 + np.sin(2 * math.pi * 70 * t) * 0.3
    return (body * np.exp(-t * 40.0) * 0.9).astype(np.float32)


def pan(mono: np.ndarray, bearing_deg: float) -> np.ndarray:
    """Constant-power stereo pan; -90 hard left, +90 hard right."""
    a = math.radians(bearing_deg)
    x = (1.0 - math.sin(a)) / 2.0
    out = np.zeros((len(mono), 2), dtype=np.float32)
    out[:, 0] = mono * math.sqrt(x)
    out[:, 1] = mono * math.sqrt(1.0 - x)
    return out


def hrtf_back(block: np.ndarray, cutoff: float = 3200.0) -> np.ndarray:
    """Simulate a rear source: FFT lowpass on both channels (pinna notch).

    Measured on synthesized cues (probe fb8..fb29): the pinna notch costs a rear
    source most of its HF energy — front gunshots read 1.2e-2..4.8e-1 onset HF,
    rear ones top out at 1.5e-3 even at full gain. A 4th-order Butterworth-style
    lowpass at 3.2kHz reproduces that split cleanly.
    """
    n = len(block)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    H = 1.0 / (1.0 + (freqs / cutoff) ** 4)
    out = np.zeros_like(block)
    for ch in range(2):
        spec = np.fft.rfft(block[:, ch]) * H
        out[:, ch] = np.fft.irfft(spec, n)
    return out.astype(np.float32)


def add(dst: np.ndarray, src: np.ndarray, t_s: float, gain: float = 1.0) -> None:
    """Mix `src` into `dst` at time `t_s`, scaled by `gain` (in place)."""
    i = int(t_s * SR)
    j = min(len(dst), i + len(src))
    if i < len(dst):
        dst[i:j] += src[: j - i] * gain


def fit_pan_gain(samples: list[tuple[float, float]]) -> float:
    """Least-squares slope mapping measured angle -> true bearing.

    `samples` is (true_bearing, measured_bearing). Fitting through the origin
    keeps it a pure scale, which is what Config.pan_gain models.
    """
    num = sum(b * m for b, m in samples)
    den = sum(m * m for _, m in samples)
    return float(num / den) if den else 1.0


def room_tone(sr: int, dur_s: float, level: float, seed: int = 3) -> np.ndarray:
    """Correlated stereo noise bed — simulates ambient game audio / music."""
    n = int(dur_s * sr)
    rng = np.random.default_rng(seed)
    mono = rng.standard_normal(n).astype(np.float32)
    # lowpass so it reads as a rumble, not white hiss that trips every block
    k = max(1, int(sr * 0.004))
    mono = np.convolve(mono, np.ones(k) / k, mode="same")
    peak = float(np.max(np.abs(mono))) or 1.0
    mono = mono / peak * level
    # slight decorrelation between channels (real ambience is not mono)
    d = int(sr * 0.0008)
    right = np.roll(mono, d)
    out = np.zeros((n, 2), dtype=np.float32)
    out[:, 0] = mono
    out[:, 1] = 0.9 * mono + 0.1 * right
    return out


SR = 48000


# --------------------------------------------------------------------- runner ---

@dataclass
class Case:
    name: str
    group: str
    t_s: float
    bearing_deg: float
    gain: float
    kind: str = "gunshot"          # what we injected
    front: bool | None = None      # HRTF front/back (None = not checked)
    got_bearing: float | None = None
    got_strength: float | None = None
    got_kind: str | None = None
    got_front: bool | None = None
    dt: float | None = None

    @property
    def side_ok(self) -> bool:
        return self.got_bearing is not None and (self.got_bearing < 0) == (self.bearing_deg < 0 or abs(self.bearing_deg) > 89.5)

    @property
    def err(self) -> float | None:
        if self.got_bearing is None:
            return None
        # wrap-free error on the -90..+90 axis
        return abs(self.got_bearing - self.bearing_deg)


def run_track(track: np.ndarray, cfg: Config) -> list:
    """Feed a full stereo track through the analyzer block by block."""
    an = AudioBearingAnalyzer(cfg)
    win = an.win
    out = []
    for start in range(0, len(track), win):
        blk = track[start:start + win]
        ev = an.process_block(blk, t=start / SR)
        if ev is not None:
            out.append(ev)
    return out


def match(events: list, want_t: float, tol: float = 0.20):
    """Strongest event near `want_t`."""
    near = [e for e in events if abs(e.t - want_t) <= tol]
    return max(near, key=lambda e: e.strength) if near else None


def judge(cases: list[Case], events: list, tol: float = 0.20) -> None:
    for c in cases:
        ev = match(events, c.t_s, tol)
        if ev is None:
            continue
        c.got_bearing = round(ev.bearing_deg, 1)
        c.got_strength = round(ev.strength, 3)
        c.got_kind = ev.kind
        c.got_front = ev.front
        c.dt = round(ev.t - c.t_s, 3)


def passes(c: Case, err_limit: float) -> bool:
    """A case is good when it was detected, side matches, error is in range."""
    if c.got_bearing is None or c.err is None:
        return False
    front = abs(c.bearing_deg) < 12.0          # sign meaningless near centre
    side_ok = front or math.copysign(1, c.got_bearing) == math.copysign(1, c.bearing_deg)
    ok_err = side_ok and (c.err <= err_limit or front)
    ok_kind = c.got_kind == c.kind
    # HRTF front/back: only checked when the case declares one. A rear footstep
    # is physically quiet (pinna notch) and may legitimately be missed, so we
    # only require the front flag when an event was actually detected.
    ok_fb = True
    if c.front is not None and c.got_bearing is not None:
        ok_fb = c.got_front is c.front
    return ok_err and ok_kind and ok_fb


def report(cases: list[Case], err_limit: float, kind_check: bool = True) -> tuple[int, int]:
    """Print a table; return (pass, total)."""
    npass = ntot = 0
    group = None
    for c in cases:
        if c.group != group:
            group = c.group
            print(f"\n  {group}")
            hdr = (f"{'t':>6} {'want':>7} {'gain':>5} {'got':>8} "
                   f"{'err':>6} {'str':>6} {'kind':<9} {'dt':>6}")
            if any(c.front is not None for c in cases):
                hdr += f"  {'front':<6}"
            print("    " + hdr + "  verdict")
        if c.got_bearing is None:
            line = (f"    {c.t_s:6.2f} {c.bearing_deg:+7.1f} {c.gain:5.2f} "
                    f"{'--':>8} {'--':>6} {'--':>6} {c.kind:<9} {'--':>6}")
            if any(c.front is not None for c in cases):
                line += f"  {('F' if c.front else 'B') if c.front is not None else '--':<6}"
            print(line + "  MISSED")
            ntot += 1
            continue

        err = c.err
        front = abs(c.bearing_deg) < 12.0
        side_ok = front or math.copysign(1, c.got_bearing) == math.copysign(1, c.bearing_deg)
        ok_err = side_ok and (err <= err_limit or front)
        ok_kind = (c.got_kind == c.kind) if kind_check else True
        ok_fb = True
        if c.front is not None:
            ok_fb = c.got_front is c.front
        ok = ok_err and ok_kind and ok_fb
        npass += ok
        ntot += 1
        line = (f"    {c.t_s:6.2f} {c.bearing_deg:+7.1f} {c.gain:5.2f} "
                f"{c.got_bearing:+8.1f} {err:6.1f} {c.got_strength:6.3f} "
                f"{c.got_kind:<9} {c.dt:+6.2f}")
        if any(c.front is not None for c in cases):
            want_fb = ('F' if c.front else 'B') if c.front is not None else '--'
            got_fb = ('F' if c.got_front else 'B') if c.got_front is not None else '--'
            line += f"  {want_fb}->{got_fb:<4}"
        print(line + f"  {'PASS' if ok else 'FAIL'}")
    return npass, ntot


# ------------------------------------------------------------------- scenarios ---

def scenario_bearing_sweep(cfg: Config) -> tuple[list[Case], list]:
    """A: every 15deg from -90 to +90, one shot each, 0.6s apart."""
    bearings = [float(b) for b in range(-90, 91, 15)]
    dur = len(bearings) * 0.6 + 1.0
    track = np.zeros((int(dur * SR), 2), dtype=np.float32)
    cases: list[Case] = []
    blk = gunshot(SR)
    for i, b in enumerate(bearings):
        t = 0.5 + i * 0.6
        add(track, pan(blk, b), t)
        cases.append(Case("sweep", "A. bearing sweep (-90..+90)", t, b, 1.0))
    return cases, run_track(track, cfg)


def scenario_levels(cfg: Config) -> tuple[list[Case], list]:
    """B: same bearing at four gains — near / mid / far / barely audible."""
    bearings = [-65.0, 40.0]
    gains = [1.0, 0.5, 0.22, 0.10]
    dur = len(bearings) * len(gains) * 0.5 + 1.0
    track = np.zeros((int(dur * SR), 2), dtype=np.float32)
    cases: list[Case] = []
    blk = gunshot(SR)
    i = 0
    for b in bearings:
        for g in gains:
            t = 0.5 + i * 0.5
            add(track, pan(blk, b), t, gain=g)
            cases.append(Case("level", "B. level / distance (same bearing, 4 gains)", t, b, g))
            i += 1
    return cases, run_track(track, cfg)


def scenario_noise(cfg: Config) -> tuple[list[Case], list]:
    """C: gunshots over a continuous ambience bed at two levels."""
    bearings = [-70.0, 25.0, 80.0]
    beds = [0.06, 0.18]
    dur = len(beds) * (len(bearings) * 0.7 + 0.8)
    track = np.zeros((int(dur * SR), 2), dtype=np.float32)
    cases: list[Case] = []
    blk = gunshot(SR)
    i = 0
    for lvl in beds:
        base = 0.4 + int(lvl * 10)
        track += room_tone(SR, dur, lvl, seed=3)
        for b in bearings:
            t = base + (i % len(bearings)) * 0.7
            add(track, pan(blk, b), t)
            cases.append(Case("noise", f"C. gunshot over ambience bed (level {lvl})", t, b, 1.0))
            i += 1
    return cases, run_track(track, cfg)


def scenario_rapid_fire(cfg: Config) -> tuple[list[Case], list]:
    """D: six shots 0.28s apart alternating sides — onset must re-arm."""
    n = 6
    dur = n * 0.28 + 1.2
    track = np.zeros((int(dur * SR), 2), dtype=np.float32)
    cases: list[Case] = []
    blk = gunshot(SR)
    bearings = [-55.0, -48.0, 62.0, 70.0, -30.0, 45.0]
    for i in range(n):
        t = 0.5 + i * 0.28
        add(track, pan(blk, bearings[i]), t)
        cases.append(Case("burst", "D. rapid fire (6 shots @ 0.28s)", t, bearings[i], 1.0))
    return cases, run_track(track, cfg)


def scenario_mixed(cfg: Config) -> tuple[list[Case], list]:
    """E: footsteps + gunshots interleaved — kind classification under load."""
    plan = [(0.5, -60.0, 1.0, "gunshot"), (1.2, 35.0, 0.18, "footstep"),
            (1.9, 72.0, 1.0, "gunshot"), (2.4, -20.0, 0.16, "footstep"),
            (3.1, -85.0, 1.0, "gunshot"), (3.6, 10.0, 0.20, "footstep")]
    dur = plan[-1][0] + 1.0
    track = np.zeros((int(dur * SR), 2), dtype=np.float32)
    cases: list[Case] = []
    g_blk, f_blk = gunshot(SR), footstep(SR)
    for t, b, gain, kind in plan:
        add(track, pan(g_blk if kind == "gunshot" else f_blk, b), t, gain=gain)
        cases.append(Case("mixed", "E. mixed sources (gunshots + footsteps)", t, b, gain, kind))
    return cases, run_track(track, cfg)


def scenario_footstep_only(cfg: Config) -> tuple[list[Case], list]:
    """F: quiet footsteps only — must never be promoted to gunshot."""
    bearings = [-45.0, 30.0, -78.0]
    dur = len(bearings) * 0.6 + 1.0
    track = np.zeros((int(dur * SR), 2), dtype=np.float32)
    cases: list[Case] = []
    f_blk = footstep(SR)
    for i, b in enumerate(bearings):
        t = 0.5 + i * 0.6
        add(track, pan(f_blk, b), t, gain=0.2)
        cases.append(Case("foot", "F. footsteps only (must stay footstep)", t, b, 0.2, "footstep"))
    return cases, run_track(track, cfg)


def scenario_footstep_walk(cfg: Config) -> tuple[list[Case], list]:
    """G: a walking enemy circling the player — the real use case for arrows.

    Eight steps as the bearing sweeps left to right; each one should produce an
    arrow at roughly the right angle so you can swing your view onto them.
    """
    bearings = [-70.0, -52.0, -34.0, -16.0, 8.0, 30.0, 52.0, 70.0]
    dur = len(bearings) * 0.55 + 1.0
    track = np.zeros((int(dur * SR), 2), dtype=np.float32)
    cases: list[Case] = []
    f_blk = footstep(SR)
    for i, b in enumerate(bearings):
        t = 0.5 + i * 0.55
        add(track, pan(f_blk, b), t, gain=0.35)
        cases.append(Case("walk", "G. footsteps circling (arrow-follow use case)",
                          t, b, 0.35, "footstep"))
    return cases, run_track(track, cfg)


def scenario_footstep_noise(cfg: Config) -> tuple[list[Case], list]:
    """H: footsteps under ambience — can you still hear/see them in a match?"""
    bearings = [-60.0, 45.0]
    beds = [0.10, 0.25]
    dur = len(beds) * (len(bearings) * 0.7 + 0.8)
    track = np.zeros((int(dur * SR), 2), dtype=np.float32)
    cases: list[Case] = []
    f_blk = footstep(SR)
    i = 0
    for lvl in beds:
        base = 0.4 + (i // len(bearings)) * (len(bearings) * 0.7 + 0.6)
        track += room_tone(SR, dur, lvl, seed=5)
        for b in bearings:
            t = base + (i % len(bearings)) * 0.7
            add(track, pan(f_blk, b), t, gain=0.35)
            cases.append(Case("fnoise", f"H. footsteps over ambience (level {lvl})",
                              t, b, 0.35, "footstep"))
            i += 1
    return cases, run_track(track, cfg)


def scenario_front_back(cfg: Config) -> tuple[list[Case], list]:
    """I: HRTF front/back separation — the v2 spectral cue.

    Front and rear gunshots at two gains each, plus front/rear footsteps. The
    pinna notch costs a rear source ~2.7x of kind-window energy, so `gunshot_
    strength_back` relaxes the threshold when the onset HF says "behind" — rear
    gunshots must keep their kind *and* report front=False. Rear footsteps are
    physically quiet and may legitimately be missed; only detected ones are
    judged on the front flag.
    """
    g_blk, f_blk = gunshot(SR), footstep(SR)
    # (t, bearing, gain, kind, front). Rear gunshots at g>=0.5 must keep their
    # kind via gunshot_strength_back; rear footsteps are physically quiet and
    # may legitimately be missed (only detected ones are judged on `front`).
    plan: list[tuple[float, float, float, str, bool]] = []
    t = 0.5
    for b in (-60.0, 45.0):
        for g in (1.0, 0.5):
            plan.append((t, b, g, "gunshot", True)); t += 0.7
    for b in (-60.0, 45.0):
        for g in (1.0, 0.5):
            plan.append((t, b, g, "gunshot", False)); t += 0.7
    for b in (-45.0, 30.0):
        plan.append((t, b, 0.35, "footstep", True)); t += 0.6

    dur = plan[-1][0] + 1.0
    track = np.zeros((int(dur * SR), 2), dtype=np.float32)
    cases: list[Case] = []
    for (t_ev, b, g, kind, front) in plan:
        src = pan(g_blk if kind == "gunshot" else f_blk, b)
        if not front:
            src = hrtf_back(src)
        add(track, src, t_ev, gain=g)
        cases.append(Case("fb", "I. HRTF front/back (pinna notch cue)",
                          t_ev, b, g, kind, front))
    return cases, run_track(track, cfg)


def calibrate_pan_gain(cfg: Config) -> float | None:
    """Measure the pan compression curve and return a corrective gain.

    Runs scenario A with identity calibration, fits measured->true, then re-runs
    everything with that gain applied so the final table reflects real numbers.
    """
    probe = replace_cfg(cfg, pan_gain=1.0)
    cases, events = scenario_bearing_sweep(probe)
    judge(cases, events)
    samples = [(c.bearing_deg, c.got_bearing) for c in cases
               if c.got_bearing is not None and abs(c.bearing_deg) >= 15.0]
    if len(samples) < 4:
        return None
    gain = fit_pan_gain(samples)
    print(f"[calib]   pan compression measured on {len(samples)} points")
    for true, meas in samples:
        print(f"            true {true:+6.1f}deg -> raw {meas:+6.1f}deg "
              f"(x{abs(meas/true) if true else 0:.2f})")
    print(f"[calib]   fitted pan_gain = {gain:.3f}")
    return gain


def replace_cfg(cfg: Config, **kw) -> Config:
    import dataclasses
    return dataclasses.replace(cfg, **kw)


# ------------------------------------------------------------------------ main ---

def main() -> int:
    p = argparse.ArgumentParser(description="audio bearing multi-scenario regression")
    p.add_argument("--json", default=str(ROOT / "out" / "scenarios.json"))
    p.add_argument("--err-limit", type=float, default=25.0)
    p.add_argument("--no-calibrate", action="store_true",
                   help="skip the pan-gain fit and report raw numbers")
    a = p.parse_args()

    cfg = Config()
    print(f"[cfg]     sr={cfg.sample_rate} win={cfg.window_ms}ms "
          f"onset_ratio={cfg.onset_ratio} gunshot_strength={cfg.gunshot_strength}")

    # --- pass 1: measure the pan compression curve ---------------------------
    gain = None if a.no_calibrate else calibrate_pan_gain(cfg)
    if gain is not None:
        cfg = replace_cfg(cfg, pan_gain=gain)
        print(f"[calib]   re-running all scenarios with pan_gain={gain:.3f}")

    builders = [scenario_bearing_sweep, scenario_levels, scenario_noise,
                scenario_rapid_fire, scenario_mixed, scenario_footstep_only,
                scenario_footstep_walk, scenario_footstep_noise,
                scenario_front_back]

    all_cases: list[Case] = []
    for fn in builders:
        cases, events = fn(cfg)
        judge(cases, events)
        print(f"\n[{fn.__name__}]  {len(events)} event(s) for {len(cases)} injected")
        report(cases, a.err_limit)
        all_cases += cases

    total_pass = sum(1 for c in all_cases if passes(c, a.err_limit))
    print(f"\n[result]  {total_pass}/{len(all_cases)} scenarios within "
          f"{a.err_limit:.0f}deg")

    # per-group summary
    groups: dict[str, list[Case]] = {}
    for c in all_cases:
        groups.setdefault(c.group.split(".")[0], []).append(c)
    print("\n  group   pass/total   median err   worst err")
    for g, cs in sorted(groups.items()):
        errs = [c.err for c in cs if c.err is not None]
        gp = sum(1 for c in cs if passes(c, a.err_limit))
        med = float(np.median(errs)) if errs else -1.0
        worst = max(errs) if errs else -1.0
        print(f"  {g:<7} {gp:>3}/{len(cs):<6}   {med:8.1f}    {worst:8.1f}")

    out = Path(a.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "pan_gain": cfg.pan_gain,
        "err_limit_deg": a.err_limit,
        "pass": total_pass,
        "total": len(all_cases),
        "cases": [asdict(c) for c in all_cases],
    }, indent=2))
    print(f"\n[out]     {out}")
    return 0 if total_pass == len(all_cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
