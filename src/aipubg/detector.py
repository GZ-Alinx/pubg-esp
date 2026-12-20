"""YOLO wrapper: screen frame -> person detections."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .logger import get_logger

log = get_logger("detector")


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cls_id: int = 0
    cls_name: str = ""                 # human-readable class label (e.g. "person")
    tid: int | None = None             # assigned by the simple tracker

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center(self) -> tuple[int, int]:
        return (self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


# -------------------------------------------------------- bbox EMA smoother ---

class BboxSmoother:
    """Per-track-id exponential moving average on bbox coordinates.

    YOLO detections jitter 3-8 px between frames; this smooths the box so ESP
    lines follow targets fluidly instead of flickering.  New tracks get their
    first raw position immediately (no warm-up lag).  Tracks that disappear for
    `max_age` ticks are evicted to prevent memory leaks.

    Usage:
        smoother = BboxSmoother(alpha=0.5)
        smooth_dets = smoother.update(raw_dets)   # call every tick
    """

    def __init__(self, alpha: float = 0.5, max_age: int = 30):
        self.alpha = alpha          # EMA weight for new value (higher=snappier)
        self.max_age = max_age      # evict tracks not seen this many ticks
        self._tracks: dict[int, _SmoothTrack] = {}
        self._tick = 0

    def update(self, dets: list[Detection]) -> list[Detection]:
        """Return smoothed copies of *dets* (originals are not mutated)."""
        self._tick += 1
        seen_ids: set[int] = set()
        out: list[Detection] = []

        for d in dets:
            tid = d.tid if d.tid is not None else -1
            seen_ids.add(tid)

            trk = self._tracks.get(tid)
            if trk is None:
                # first time we see this track — use raw position immediately
                trk = _SmoothTrack(d.x1, d.y1, d.x2, d.y2, d.conf, tid)
                self._tracks[tid] = trk

            # EMA blend
            a = self.alpha
            trk.sx1 = int(a * d.x1 + (1 - a) * trk.sx1)
            trk.sy1 = int(a * d.y1 + (1 - a) * trk.sy1)
            trk.sx2 = int(a * d.x2 + (1 - a) * trk.sx2)
            trk.sy2 = int(a * d.y2 + (1 - a) * trk.sy2)
            trk.sconf = a * d.conf + (1 - a) * trk.sconf
            trk.last_tick = self._tick

            out.append(Detection(
                x1=trk.sx1, y1=trk.sy1, x2=trk.sx2, y2=trk.sy2,
                conf=round(trk.sconf, 3), cls_id=d.cls_id,
                cls_name=d.cls_name, tid=tid,
            ))

        # evict stale tracks
        stale = [tid for tid, trk in self._tracks.items()
                 if (self._tick - trk.last_tick) > self.max_age]
        for tid in stale:
            del self._tracks[tid]

        return out


@dataclass
class _SmoothTrack:
    sx1: int
    sy1: int
    sx2: int
    sy2: int
    sconf: float
    tid: int = -1
    last_tick: int = 0


def _resolve_model_path(model_name: str) -> str:
    """Resolve model file path — handles PyInstaller frozen (onefile) mode.

    Search order:
      1. Absolute path as-is (if already absolute and exists)
      2. Relative to CWD
      3. Relative to exe directory (sys.executable parent)
      4. Inside _MEIPASS temp dir (PyInstaller onefile --add-data target)
    """
    import os, sys

    # Already absolute?
    if os.path.isabs(model_name):
        return model_name

    # Relative to CWD
    if os.path.exists(model_name):
        return model_name

    # Frozen exe: check next to the .exe and inside _MEIPASS
    if getattr(sys, "frozen", False):
        candidates = []
        exe_dir = os.path.dirname(sys.executable)
        candidates.append(os.path.join(exe_dir, model_name))
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(os.path.join(meipass, model_name))
        for c in candidates:
            if os.path.exists(c):
                return c

    # Fallback: return as-is (ultralytics will try to download)
    return model_name


class PlayerDetector:
    """Runs YOLO on BGR frames and keeps only person-class boxes."""

    def __init__(self, cfg: Config | None = None):
        from ultralytics import YOLO  # heavy import, kept lazy for tests

        self.cfg = cfg or Config()
        model_path = _resolve_model_path(self.cfg.model)
        log.info("[detector] loading model: %s", model_path)
        self.model = YOLO(model_path)
        log.info("[detector] model loaded  names=%d classes  device=%s",
                 len(self.model.names), cfg.device or "auto")
        self._next_tid = 1
        self._last_boxes: list[Detection] = []
        # bbox EMA smoother — smooths box jitter between frames
        self.smoother = BboxSmoother(alpha=cfg.track_smoothing)

    @property
    def names(self) -> dict[int, str]:
        return self.model.names

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        res = self.model.predict(
            frame_bgr,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            imgsz=self.cfg.imgsz,
            device=self.cfg.device,
            verbose=False,
        )[0]

        dets: list[Detection] = []
        for b in res.boxes:
            cid = int(b.cls.item())
            if cid not in self.cfg.person_class_ids:
                continue
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            cls_name = self.model.names.get(cid, "")
            dets.append(Detection(x1, y1, x2, y2, float(b.conf.item()), cid, cls_name))

        self._assign_ids(dets)
        self._last_boxes = dets
        # smooth bbox coordinates across frames (EMA per track id)
        smoothed = self.smoother.update(dets)
        return smoothed

    # --- tiny centroid tracker so boxes/arrows don't flicker between frames ---

    def _assign_ids(self, dets: list[Detection]) -> None:
        if not self._last_boxes:
            for d in dets:
                d.tid = self._next_tid
                self._next_tid += 1
            return
        used: set[int] = set()
        for d in dets:
            best, best_dist = None, 90.0  # px gate on center distance
            cx, cy = d.center
            for old in self._last_boxes:
                if old.tid is None or old.tid in used:
                    continue
                ox, oy = old.center
                dist = ((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5
                if dist < best_dist:
                    best, best_dist = old, dist
            if best is not None:
                d.tid = best.tid
                used.add(best.tid)
            else:
                d.tid = self._next_tid
                self._next_tid += 1