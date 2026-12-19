"""Drawing layer: ESP boxes/outlines on frames + bearing arrows for sounds.

Two modes:
  * draw_frame(frame, dets, events) -> annotated BGR copy (pure cv2, used by
    the preview window and headless save).
  * OverlayWindow: always-on-top transparent tkinter window over the game
    (Windows: use borderless-window mode in PUBG; exclusive fullscreen will
    cover it).
"""

from __future__ import annotations

import math
import time
from typing import Iterable, Sequence

import cv2
import numpy as np

from .audio_bearing import SoundEvent
from .config import Config
from .detector import Detection


# ---------------------------------------------------------------- drawing ---

def draw_esp_box(img: np.ndarray, d: Detection, cfg: Config) -> None:
    """Corner-accent ESP box (style of classic CS/PUBG corner boxes)."""
    x1, y1, x2, y2 = d.x1, d.y1, d.x2, d.y2
    w, h = x2 - x1, y2 - y1
    c = max(4, int(min(w, h) * cfg.corner_len_ratio))
    t = cfg.outline_thickness
    col = cfg.box_color

    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                             (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * c, cy), col, t)
        cv2.line(img, (cx, cy), (cx, cy + dy * c), col, t)

    # distance estimate -> label (fake but useful: box height ~ 1/distance)
    if h > 0:
        dist_m = max(1.0, int(35000.0 / h))
        cv2.putText(img, f"{dist_m}m", (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)


def draw_bearing_arrows(img: np.ndarray, events: Sequence[SoundEvent],
                        cfg: Config, now: float | None = None) -> None:
    """Ring of arrows around screen center pointing at sound bearings.

    `now` is the current clock used for fade — pass video time when replaying a
    file offline (event timestamps then live on that same timeline).
    """
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    r = cfg.arrow_len
    now = now if now is not None else time.time()

    for ev in events:
        # bearing -90..+90 -> angle on screen (0=up/forward)
        ang = math.radians(ev.bearing_deg)
        tip_x = int(cx + r * math.sin(ang))
        tip_y = int(cy - r * math.cos(ang))
        base_x = int(cx + (r - 26) * math.sin(ang))
        base_y = int(cy - (r - 26) * math.cos(ang))

        col = cfg.gunshot_color if ev.kind == "gunshot" else cfg.footstep_color
        # fade with age
        age = now - ev.t
        alpha = max(0.15, 1.0 - age / cfg.event_ttl_s)
        col = tuple(int(c * alpha + bg * (1 - alpha)) for c, bg in zip(col, (20, 20, 20)))

        cv2.line(img, (base_x, base_y), (tip_x, tip_y), col, 3, cv2.LINE_AA)
        # arrow head: two short strokes back from the tip
        for side in (-1, 1):
            hx = int(tip_x - 14 * math.sin(ang + side * 0.5))
            hy = int(tip_y + 14 * math.cos(ang + side * 0.5))
            cv2.line(img, (tip_x, tip_y), (hx, hy), col, 3, cv2.LINE_AA)

        # degree readout at the tip: "L72" / "R48" — turn your view this far;
        # rear sources (HRTF cue) get a "B" suffix so you know to keep turning
        if cfg.show_bearing_label:
            side = "L" if ev.bearing_deg < 0 else "R"
            label = f"{side}{abs(ev.bearing_deg):.0f}"
            if ev.front is False:
                label += "B"
            tw, th = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
            lx = int(np.clip(tip_x - tw // 2, 4, w - tw - 4))
            ly = int(np.clip(tip_y - 10, th + 6, h - 6))
            cv2.putText(img, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, col, 2, cv2.LINE_AA)

    # legend under the ring: which colour is which source (+ rear marker)
    if events and cfg.show_bearing_label:
        kinds = {ev.kind for ev in events}
        lx, ly = cx - r, cy + r + 26
        for kind in ("gunshot", "footstep"):
            if kind not in kinds:
                continue
            txt = "GUNSHOT" if kind == "gunshot" else "FOOTSTEP"
            col = cfg.gunshot_color if kind == "gunshot" else cfg.footstep_color
            cv2.putText(img, txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, col, 1, cv2.LINE_AA)
            lx += int(cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]) + 18
        if any(ev.front is False for ev in events):
            txt = "B=BEHIND"
            cv2.putText(img, txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (160, 160, 160), 1, cv2.LINE_AA)


def draw_skeleton(img: np.ndarray, d: Detection, cfg: Config) -> None:
    """Human skeleton ESP — proportional keypoints from detection box.

    Keypoints (fractions of box height/width):
      head(0.12h), neck(0.18h), L/R shoulder(0.22h ±0.15w),
      L/R elbow(0.40h ±0.22w), L/R hand(0.55h ±0.28w),
      hip(0.55h center), L/R knee(0.75h ±0.10w), L/R foot(0.95h ±0.12w)

    Bones: head→neck, neck→shoulders, shoulders→elbows→hands,
           neck→hip (spine), hip→knees→feet.
    """
    x1, y1, x2, y2 = d.x1, d.y1, d.x2, d.y2
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) // 2
    col = cfg.skeleton_color
    t = max(1, cfg.outline_thickness - 1)

    def pt(fy: float, fx_off: float = 0.0) -> tuple[int, int]:
        """Point at fraction fy of height, offset by fx_off * width from center."""
        return (int(cx + fx_off * w), int(y1 + fy * h))

    # --- keypoints ---
    head   = pt(0.12)
    neck   = pt(0.18)
    l_sh   = pt(0.22, -0.15)
    r_sh   = pt(0.22,  0.15)
    l_elb  = pt(0.40, -0.22)
    r_elb  = pt(0.40,  0.22)
    l_hand = pt(0.55, -0.28)
    r_hand = pt(0.55,  0.28)
    hip    = pt(0.55)
    l_knee = pt(0.75, -0.10)
    r_knee = pt(0.75,  0.10)
    l_foot = pt(0.95, -0.12)
    r_foot = pt(0.95,  0.12)

    # --- bones (lines) ---
    bones = [
        (head, neck),           # head → neck
        (neck, l_sh), (neck, r_sh),   # neck → shoulders
        (l_sh, l_elb), (r_sh, r_elb),  # shoulder → elbow
        (l_elb, l_hand), (r_elb, r_hand),  # elbow → hand
        (neck, hip),            # spine
        (hip, l_knee), (hip, r_knee),   # hip → knee
        (l_knee, l_foot), (r_knee, r_foot),  # knee → foot
    ]

    for a, b in bones:
        cv2.line(img, a, b, col, t, cv2.LINE_AA)

    # --- joint dots (small circles at each keypoint) ---
    joints = [head, neck, l_sh, r_sh, l_elb, r_elb,
              l_hand, r_hand, hip, l_knee, r_knee, l_foot, r_foot]
    for jx, jy in joints:
        cv2.circle(img, (jx, jy), max(2, t + 1), col, -1)

    # distance label (same as box mode)
    if h > 0:
        dist_m = max(1.0, int(35000.0 / h))
        cv2.putText(img, f"{dist_m}m", (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)


def draw_frame(frame: np.ndarray, dets: Iterable[Detection],
               events: Sequence[SoundEvent] = (), cfg: Config | None = None,
               now: float | None = None) -> np.ndarray:
    """Annotated copy of one frame. `now` = clock for arrow fade (video time).

    Overlay style is controlled by ``cfg.overlay_style``:
      * "box"      — corner-accent ESP boxes (default)
      * "skeleton" — human bone lines from detection box proportions
      * "hidden"   — no visual overlay on targets (data only, for aim/recoil)
    """
    cfg = cfg or Config()
    img = frame.copy()

    style = getattr(cfg, 'overlay_style', 'box')
    if style != 'hidden':
        for d in dets:
            if style == 'skeleton':
                draw_skeleton(img, d, cfg)
            else:
                draw_esp_box(img, d, cfg)

    # bearing arrows always drawn (independent of overlay_style)
    if events:
        draw_bearing_arrows(img, events, cfg, now=now)
    return img


# ------------------------------------------------------------- windows ------

class PreviewWindow:
    """Simple cv2.imshow preview (dev on macOS / quick check)."""

    def __init__(self, title: str = "pubg-esp"):
        self.title = title

    def show(self, frame_bgr: np.ndarray) -> bool:
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.imshow(self.title, frame_bgr)
        return (cv2.waitKey(1) & 0xFF) != ord("q")   # False => quit

    def close(self) -> None:
        cv2.destroyAllWindows()


class OverlayWindow:
    """Always-on-top transparent tkinter overlay.

    Usage: create once, then `update(frame_bgr)` each loop with the *annotated*
    frame (same size as the screen region). On Windows run PUBG in borderless
    window mode so the overlay stays visible.
    """

    def __init__(self, geometry: tuple[int, int] | None = None):
        import tkinter as tk

        self._tk = tk.Tk()
        self._tk.title("pubg-esp-overlay")
        self._tk.overrideredirect(True)
        self._tk.attributes("-topmost", True)
        if geometry:
            w, h = geometry
            sw = self._tk.winfo_screenwidth()
            self._tk.geometry(f"{w}x{h}+{(sw - w) // 2}+0")

        # chromatic key color for per-pixel transparency (Windows/macOS)
        self._key = "#010101"
        try:
            self._tk.attributes("-transparentcolor", self._key)
        except Exception:
            pass  # some platforms lack it; overlay will be opaque

        self._canvas = tk.Canvas(self._tk, highlightthickness=0, bd=0)
        self._canvas.pack(fill="both", expand=True)
        self._photo: object | None = None
        self._img_ref = None  # keep PIL image alive for tkinter

    def update(self, frame_bgr: np.ndarray) -> None:
        """Push an annotated BGR frame (key color painted where transparent)."""
        from PIL import Image, ImageTk

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # paint near-black pixels to the key color so they become transparent
        mask = np.all(rgb < 8, axis=2)
        rgb[mask] = (1, 1, 1)
        img = Image.fromarray(rgb)
        self._img_ref = ImageTk.PhotoImage(img)
        if self._photo is None:
            self._canvas.create_image(0, 0, anchor="nw", image=self._img_ref)
        else:
            self._canvas.itemconfig(self._photo, image=self._img_ref)

    def pump(self) -> bool:
        """Process one tkinter event cycle. False => user closed it."""
        try:
            self._tk.update()
        except Exception:
            return False
        return True

    def close(self) -> None:
        try:
            self._tk.destroy()
        except Exception:
            pass


def make_overlay_frame(frame_bgr: np.ndarray, dets: Iterable[Detection],
                       events: Sequence[SoundEvent] = (),
                       cfg: Config | None = None) -> np.ndarray:
    """draw_frame + key-color background so the overlay can punch holes."""
    cfg = cfg or Config()
    img = draw_frame(frame_bgr, dets, events, cfg)
    # background = near-black (becomes transparent via key color)
    bg = np.zeros_like(img)
    out = np.where(np.any(img > 8, axis=2, keepdims=True), img, bg)
    return out.astype(np.uint8)