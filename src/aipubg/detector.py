"""YOLO wrapper: screen frame -> person detections."""

from __future__ import annotations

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
        return dets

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