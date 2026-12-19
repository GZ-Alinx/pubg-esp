"""Video-file frame source + audio track decoding (offline demo / regression).

`VideoSource` plays an mp4 back at its native fps so the whole pipeline can be
exercised without a game. `decode_audio()` pipes the same file's stereo track
through ffmpeg into float32 samples, which is exactly what the WASAPI loopback
capture feeds on Windows — so AudioBearingAnalyzer sees identical data shapes.

ffmpeg binary resolution order: imageio-ffmpeg (bundled static build) -> PATH.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def find_ffmpeg() -> str:
    """Absolute path to an ffmpeg executable."""
    try:
        import imageio_ffmpeg  # bundled static binary, no system install needed

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if Path(exe).exists():
            return exe
    except ImportError:
        pass

    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError(
        "ffmpeg not found — `uv pip install imageio-ffmpeg` or install ffmpeg"
    )


class VideoSource:
    """Frame source backed by a video file (cv2.VideoCapture).

    read() blocks until the next frame is due, so wall-clock pacing matches the
    file's fps and downstream timing (audio cursor, TTL) stays meaningful.
    """

    name = "video"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {self.path}")
        self.cap = cap
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration_s = (self.frame_count / self.fps) if self.fps else 0.0

    @property
    def frame_period(self) -> float:
        return 1.0 / self.fps if self.fps else 0.04

    def read(self) -> np.ndarray:
        ok, frame = self.cap.read()
        if not ok:
            raise StopIteration("end of video")
        return frame

    def close(self) -> None:
        self.cap.release()


def decode_audio(path: str | Path, sample_rate: int = 48000) -> np.ndarray:
    """Decode a file's stereo audio to (N, 2) float32 at `sample_rate`.

    Returns an all-zero array when the file has no audio track — plenty of stock
    footage ships video-only, and callers still want a timeline-shaped buffer.
    """
    import imageio_ffmpeg  # noqa: F401  (ensures binary present via find_ffmpeg)

    exe = find_ffmpeg()
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-i", str(path),
           "-vn", "-ac", "2", "-ar", str(sample_rate), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace")
        # ffmpeg exits non-zero when the container has no audio stream at all.
        silent_markers = ("does not contain any stream", "output file #0 does not",
                          "stream map", "Output file is empty")
        if not (has_audio_track(path) or any(m in err for m in silent_markers)):
            raise RuntimeError(f"ffmpeg audio decode failed:\n{err[:800]}")

    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if raw.size < 2:
        return np.zeros((0, 2), dtype=np.float32)
    return raw.reshape(-1, 2).copy()


def has_audio_track(path: str | Path) -> bool:
    exe = find_ffmpeg()
    cmd = [exe, "-hide_banner", "-i", str(path)]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return b"Audio:" in proc.stdout
