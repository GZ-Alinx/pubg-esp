"""Frame sources: screen grab (mss/dxcam) or a single image file.

All sources yield BGR uint8 numpy arrays of identical shape per call to read().
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np


class FrameSource:
    """Base class."""

    name = "base"

    def read(self) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


class MSSSource(FrameSource):
    """Cross-platform screen grab via mss (works on macOS dev box too).

    region: optional (left, top, w, h) sub-rectangle of the monitor — e.g. a
    center crop around the crosshair for recoil tracking.
    """

    name = "mss"

    def __init__(self, monitor: int | dict | None = None,
                 region: tuple[int, int, int, int] | None = None):
        import mss

        self._sct = mss.mss()
        if isinstance(monitor, dict):
            self._region = monitor
        else:
            idx = (monitor or 1) - 1
            self._region = self._sct.monitors[idx]

        if region is not None:
            left, top, w, h = region
            ox, oy = self._region["left"], self._region["top"]
            self._region = {"left": ox + left, "top": oy + top,
                            "width": w, "height": h}

    def read(self) -> np.ndarray:
        raw = self._sct.grab(self._region)
        return np.asarray(raw, dtype=np.uint8)[:, :, :3].copy()  # BGRA -> BGR


class DXCamSource(FrameSource):
    """Windows-only fast capture via dxcam (Desktop Duplication API).

    Falls back to MSSSource if dxcam is not installed.
    """

    name = "dxcam"

    def __init__(self, region: tuple[int, int, int, int] | None = None):
        import dxcam  # Windows only; ImportError -> caller falls back

        self._cam = dxcam.create(output_color="BGR")
        if region is not None:
            left, top, w, h = region
            self._region = (left, top, left + w, top + h)
        else:
            self._region = None

    def read(self) -> np.ndarray | None:
        """Grab a frame; may return None if dxcam buffer is empty (cold start)."""
        frame = self._cam.grab(region=self._region)
        if frame is not None:
            return frame
        # nothing new yet — try latest, then short retry loop
        for _ in range(5):
            time.sleep(0.003)
            frame = self._cam.get_latest_frame()
            if frame is not None:
                return frame
        return None  # caller must handle None (cold start / no signal)


class ImageSource(FrameSource):
    """Single image file, re-read each call (for offline testing)."""

    name = "image"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"cannot read image: {self.path}")
        self._img = img

    def read(self) -> np.ndarray:
        return self._img


def get_source(kind: str, *, monitor: int | dict | None = None,
               region: tuple[int, int, int, int] | None = None,
               image_path: str | Path | None = None,
               video_path: str | Path | None = None) -> FrameSource:
    """Factory. kind: 'screen' (dxcam on Windows, mss elsewhere), 'image', 'video'.

    'video' replays a file frame-by-frame at its own fps — the offline stand-in
    for dxcam/mss used by scripts/test_video.py and `--source video` in the
    pipeline. Audio comes separately via capture.video.decode_audio().
    """
    if kind == "image":
        if not image_path:
            raise ValueError("kind='image' requires image_path")
        return ImageSource(image_path)

    if kind == "video":
        from .video import VideoSource

        if not video_path:
            raise ValueError("kind='video' requires video_path")
        return VideoSource(video_path)

    if kind == "screen":
        import sys

        if sys.platform == "win32":
            try:
                return DXCamSource(region=region)
            except ImportError:
                pass  # dxcam not installed -> mss fallback
        return MSSSource(monitor=monitor, region=region)

    raise ValueError(f"unknown source kind: {kind!r}")