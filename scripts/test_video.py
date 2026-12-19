"""End-to-end video demo: real mp4 frames + decoded audio -> ESP overlay mp4.

Why this exists
---------------
On Windows the pipeline eats live screen grabs and WASAPI loopback blocks. Here
we swap both ends for a file so the *whole* chain runs offline on macOS:

  cv2.VideoCapture  -> frames   (stands in for dxcam/mss)
  ffmpeg -f f32le   -> stereo   (stands in for loopback, same float32 shape)
  AudioBearingAnalyzer / SoundEventRing / PlayerDetector / overlay  (unchanged)

Ground truth for the sound side: the file's own track is mostly quiet, so we mix
synthetic panned gunshots at known times into a copy of it. A shot mixed hard
left must come back as a negative bearing, hard right positive. That checks sign
and magnitude of the pan math against real decoded audio, not just synthetic
tones in test_audio.py.

Output: out/demo_annotated.mp4 (h264 + AAC muxed by ffmpeg) and an event log.

Usage:  .venv/bin/python scripts/test_video.py [--video assets/sample_person.mp4]
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pubg_esp.audio_bearing import AudioBearingAnalyzer, SoundEventRing  # noqa: E402
from pubg_esp.capture.video import VideoSource, decode_audio, find_ffmpeg  # noqa: E402
from pubg_esp.config import Config  # noqa: E402
from pubg_esp.detector import PlayerDetector  # noqa: E402
from pubg_esp.overlay import draw_frame  # noqa: E402


# ------------------------------------------------------------- gunshot synth ---

def gunshot_block(sr: int, dur_s: float = 0.16) -> np.ndarray:
    """Crack + low thump with a fast decay — enough for an onset spike."""
    n = int(sr * dur_s)
    t = np.arange(n) / sr
    rng = np.random.default_rng(7)

    noise = rng.standard_normal(n)
    # crude highpass: subtract smoothed version -> crack, not rumble
    k = max(1, int(sr * 0.0006))
    smooth = np.convolve(noise, np.ones(k) / k, mode="same")
    crack = noise - smooth

    env = np.exp(-t * 26.0)                       # sharp attack, ~40ms tail
    thump = np.sin(2 * math.pi * 95 * t) * np.exp(-t * 18.0)
    sig = (crack * 0.75 + thump * 0.35) * env
    return (sig * 0.9).astype(np.float32)


def pan_block(mono: np.ndarray, bearing_deg: float) -> np.ndarray:
    """Constant-power stereo pan. -90 = hard left, +90 = hard right."""
    a = math.radians(bearing_deg)
    x = (1.0 - math.sin(a)) / 2.0                 # 1 at hard left, 0 at hard right
    gl, gr = math.sqrt(x), math.sqrt(1.0 - x)
    out = np.zeros((len(mono), 2), dtype=np.float32)
    out[:, 0] = mono * gl
    out[:, 1] = mono * gr
    return out


def mix_shots(audio: np.ndarray | None, sr: int, shots: list[tuple[float, float]],
              duration_s: float | None = None) -> np.ndarray:
    """Add panned gunshots at given (time_s, bearing_deg) into the track.

    `audio` may be None for a video-only file; we then lay the shots onto silence
    of the right length so the analyzer still sees a real decoded-shaped buffer.
    """
    if audio is None or len(audio) == 0:
        n = int((duration_s or 30.0) * sr)
        out = np.zeros((n, 2), dtype=np.float32)
    else:
        out = audio.copy()
    blk = gunshot_block(sr)
    for t_s, bearing in shots:
        i = int(t_s * sr)
        j = min(len(out), i + len(blk))
        if i >= len(out):
            continue
        seg = pan_block(blk[: j - i], bearing)
        out[i:j] += seg
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def inject_track(video: Path, sr: int, shots: list[tuple[float, float]],
                 duration_s: float) -> Path | None:
    """Bake the panned gunshots into a video-only file's audio track.

    Returns the temp mp4 (video stream copied + AAC track), or None on failure —
    so decode_audio() then reads back real encoded audio instead of us feeding it
    a numpy array we built ourselves.
    """
    exe = find_ffmpeg()
    pcm_path = video.with_suffix(".shots.pcm")
    tmp_mp4 = video.with_name(video.stem + "_shots.mp4")

    track = mix_shots(None, sr, shots, duration_s)
    pcm_path.write_bytes(track.astype(np.float32).tobytes())

    cmd = [exe, "-hide_banner", "-loglevel", "error", "-y",
           "-i", str(video),
           "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", str(pcm_path),
           "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
           str(tmp_mp4)]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pcm_path.unlink(missing_ok=True)
    if proc.returncode != 0 or not tmp_mp4.exists():
        print(f"[inject]    track bake failed: {proc.stderr.decode()[:300]}")
        return None
    return tmp_mp4


# ------------------------------------------------------------------- encoding ---

class Mp4Writer:
    """Pipe raw BGR frames into ffmpeg -> h264 mp4 (QuickTime-playable)."""

    def __init__(self, path: Path, w: int, h: int, fps: float):
        self.path = path
        exe = find_ffmpeg()
        cmd = [exe, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", str(fps), "-i", "pipe:0",
               "-an", "-vcodec", "libx264", "-preset", "veryfast",
               "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame_bgr: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()


def mux_audio(video_mp4: Path, audio: np.ndarray, sr: int, out_mp4: Path) -> bool:
    """Mux the (mixed) track back onto the annotated video as AAC."""
    import imageio_ffmpeg  # noqa: F401

    exe = find_ffmpeg()
    pcm = audio.astype(np.float32).tobytes()

    # two-step: raw f32le sidecar, then stream-copy video + AAC mux
    pcm_path = out_mp4.with_suffix(".pcm")
    pcm_path.write_bytes(pcm)
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-y",
           "-i", str(video_mp4), "-f", "f32le", "-ar", str(sr), "-ac", "2",
           "-i", str(pcm_path),
           "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest",
           str(out_mp4)]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pcm_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        print(f"[mux]     failed: {proc.stderr.decode()[:400]}")
        return False
    return True


# ----------------------------------------------------------------------- main ---

def run(video: Path, out_dir: Path, conf: float = 0.25) -> int:
    cfg = Config(conf=conf)
    sr = cfg.sample_rate
    shots = [(1.6, -72.0), (4.3, 68.0), (7.0, -55.0)]   # (t_s, bearing_deg)

    src = VideoSource(video)
    print(f"[video]   {video.name}  {src.width}x{src.height} @ {src.fps:.2f}fps "
          f"{src.duration_s:.1f}s")

    audio = decode_audio(video, sr)
    if len(audio) == 0:
        # video-only file (most stock footage): bake the shots into a track first,
        # then re-decode it so the analyzer reads real AAC-decoded samples.
        print("[audio]     no track in file — baking injected gunshots to AAC")
        tmp = inject_track(video, sr, shots, src.duration_s)
        if tmp is not None:
            audio = decode_audio(tmp, sr)
            print(f"[inject]    {tmp.name}  decoded {len(audio)/sr:.1f}s stereo")
        else:
            mixed = np.zeros((int(src.duration_s * sr), 2), dtype=np.float32)

    if len(audio) > 0:
        rms = float(np.sqrt(np.mean(audio ** 2)))
        peak = float(np.max(np.abs(audio)))
        print(f"[audio]     decoded {len(audio)/sr:.1f}s stereo  "
              f"rms={rms:.4f} peak={peak:.3f}")
        mixed = mix_shots(audio, sr, shots)
        for t_s, b in shots:
            i = int(t_s * sr)
            seg = mixed[i:i + int(0.16 * sr)]
            print(f"[inject]    t={t_s:.2f}s bearing={b:+.0f}deg  "
                  f"seg_rms={float(np.sqrt(np.mean(seg**2))):.3f}")

    if len(audio) == 0:
        mixed = np.zeros((int(src.duration_s * sr), 2), dtype=np.float32)
        print("[audio]     still silent — bearing check skipped")

    # --- feed the analyzer block by block on the video timeline ---------------
    analyzer = AudioBearingAnalyzer(cfg)
    ring = SoundEventRing()
    win = analyzer.win
    events = []
    for start in range(0, len(mixed), win):
        blk = mixed[start:start + win]
        t = start / sr
        ev = analyzer.process_block(blk, t=t)
        if ev is not None:
            ring.push(ev)
            events.append(ev)

    print(f"[events]  {len(events)} onset(s) detected")
    for ev in events:
        side = "LEFT" if ev.bearing_deg < 0 else "RIGHT"
        print(f"          t={ev.t:5.2f}s  bearing={ev.bearing_deg:+6.1f}deg "
              f"{side:5s} {ev.kind:8s} strength={ev.strength:.3f}")

    # --- ground-truth check ---------------------------------------------------
    print("\n[check]   injected vs detected")
    ok_all = True
    for t_s, want in shots:
        near = [e for e in events if abs(e.t - t_s) <= 0.45]
        if not near:
            print(f"          {t_s:.2f}s want {want:+.0f}deg -> MISSED")
            ok_all = False
            continue
        ev = max(near, key=lambda e: e.strength)
        err = abs(ev.bearing_deg - want)
        side_ok = (ev.bearing_deg < 0) == (want < 0)
        kind_ok = ev.kind == "gunshot"
        ok = side_ok and err <= 25.0 and kind_ok
        ok_all &= ok
        print(f"          {t_s:.2f}s want {want:+6.1f}deg got {ev.bearing_deg:+6.1f}deg "
              f"err={err:4.1f} side={'ok' if side_ok else 'BAD'} "
              f"kind={ev.kind} {'PASS' if ok else 'FAIL'}")

    # --- frame loop: detect + draw + encode -----------------------------------
    detector = PlayerDetector(cfg)
    out_mp4 = out_dir / "demo_annotated.mp4"
    writer = Mp4Writer(out_mp4, src.width, src.height, src.fps)

    dets = []
    n_frames = 0
    det_ms: list[float] = []
    t_start = time.time()
    print("\n[render]  running frames...")
    try:
        while True:
            frame = src.read()
            t_now = n_frames / src.fps
            h, w = frame.shape[:2]

            if n_frames % cfg.detect_every_n_frames == 0 or not dets:
                td = time.time()
                dets = detector.detect(frame)
                det_ms.append((time.time() - td) * 1000)

            active = ring.active(cfg.event_ttl_s, now=t_now)
            out = draw_frame(frame, dets, active, cfg, now=t_now)

            if n_frames % 50 == 0:
                print(f"          frame {n_frames}/{src.frame_count} "
                      f"t={t_now:.2f}s targets={len(dets)} sounds={len(active)}")

            writer.write(out)
            n_frames += 1
    except StopIteration:
        pass
    finally:
        src.close()
        writer.close()

    wall = time.time() - t_start
    print(f"[render]  {n_frames} frames in {wall:.1f}s "
          f"({n_frames/max(wall,1e-6):.1f} fps)  detect avg={np.mean(det_ms):.0f}ms")

    if mux_audio(out_mp4, mixed, sr, out_dir / "demo_annotated_a.mp4"):
        (out_dir / "demo_annotated_a.mp4").replace(out_mp4)
        print(f"[mux]     audio track attached -> {out_mp4.name}")

    # --- event log ------------------------------------------------------------
    log = out_dir / "sound_events.txt"
    lines = [f"# injected: " + ", ".join(f"{t:.2f}s@{b:+.0f}deg" for t, b in shots)]
    for ev in events:
        lines.append(f"t={ev.t:.3f}s bearing={ev.bearing_deg:+.1f}deg "
                     f"kind={ev.kind} strength={ev.strength:.3f}")
    log.write_text("\n".join(lines) + "\n")

    print(f"\n[out]      {out_mp4}  ({out_mp4.stat().st_size/1e6:.1f} MB)")
    print(f"[out]      {log.name}")
    print(f"[result]   bearing check: {'ALL PASS' if ok_all else 'SOME FAIL'}")
    return 0 if ok_all else 1


def main() -> int:
    p = argparse.ArgumentParser(description="offline video demo of the ESP pipeline")
    p.add_argument("--video", default=str(ROOT / "assets" / "sample_person.mp4"))
    p.add_argument("--out", default=str(ROOT / "out"))
    p.add_argument("--conf", type=float, default=0.25)
    a = p.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    return run(Path(a.video), out_dir, conf=a.conf)


if __name__ == "__main__":
    raise SystemExit(main())
