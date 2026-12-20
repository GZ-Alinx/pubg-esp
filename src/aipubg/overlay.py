"""Drawing layer: ESP boxes/outlines on frames + bearing arrows for sounds.

Two modes:
  * draw_frame(frame, dets, events) -> annotated BGR copy (pure cv2, used by
    the preview window and headless save).
  * OverlayWindow: always-on-top transparent overlay over the game.
      - Windows: tkinter with -transparentcolor (borderless-window mode in PUBG).
      - macOS:   pyobjc NSWindow with layer-backed CGImage contents.
"""

from __future__ import annotations

import io
import math
import sys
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
    """Human skeleton ESP — adaptive keypoints from detection box.

    Adapts to partial-body detections (e.g. upper body only when legs are
    cut off by frame edge or occlusion). Uses the box aspect ratio and a
    heuristic on how much of the full body is likely visible:

      * Full body (tall/narrow box, h/w > 2.0): draw all joints head→feet
      * Upper body only (wider/shorter box): stop at hip level, skip knees/feet
      * Very short box (head+torso only): stop at chest, skip hands too

    Keypoint fractions are relative to the detection box, not the screen.
    """
    x1, y1, x2, y2 = d.x1, d.y1, d.x2, d.y2
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) // 2
    col = cfg.skeleton_color
    t = max(1, cfg.outline_thickness - 1)

    # --- Determine body coverage from aspect ratio + frame bounds ---
    # A full standing person in a tight box has h/w ≈ 2.5–4.0
    # Upper-body-only detection: h/w ≈ 1.0–1.8 (wider relative to height)
    # Also check if the box bottom is near/past the frame edge — if so, feet
    # may be clipped even though the aspect ratio suggests full body.
    aspect = h / max(w, 1)
    img_h = img.shape[0]

    # If box extends to within 5% of frame bottom, legs may be clipped
    near_bottom = y2 >= img_h * 0.95

    if aspect >= 2.2 and not near_bottom:
        coverage = "full"       # head to feet visible
    elif aspect >= 1.3 or (aspect >= 2.2 and near_bottom):
        coverage = "upper"      # head to hip, no legs below
    else:
        coverage = "torso"      # very short box — head + chest only

    def pt(fy: float, fx_off: float = 0.0) -> tuple[int, int]:
        """Point at fraction fy of height, offset by fx_off * width from center."""
        return (int(cx + fx_off * w), int(y1 + fy * h))

    # --- Keypoints (always computed; we just skip drawing some) ---
    head   = pt(0.12)
    neck   = pt(0.18)
    l_sh   = pt(0.22, -0.15)
    r_sh   = pt(0.22,  0.15)
    l_elb  = pt(0.40, -0.22)
    r_elb  = pt(0.40,  0.22)
    l_hand = pt(0.55, -0.28)
    r_hand = pt(0.55,  0.28)
    hip    = pt(0.60)           # slightly lower for better proportions
    l_knee = pt(0.78, -0.10)
    r_knee = pt(0.78,  0.10)
    l_foot = pt(0.95, -0.12)
    r_foot = pt(0.95,  0.12)

    # --- Bones: build list based on coverage level ---
    bones: list[tuple[tuple[int,int], tuple[int,int]]] = [
        (head, neck),                    # head → neck
        (neck, l_sh), (neck, r_sh),      # neck → shoulders
        (l_sh, l_elb), (r_sh, r_elb),    # shoulder → elbow
    ]

    joints: list[tuple[int,int]] = [head, neck, l_sh, r_sh, l_elb, r_elb]

    if coverage in ("full", "upper"):
        bones += [
            (l_elb, l_hand), (r_elb, r_hand),  # elbow → hand
            (neck, hip),                         # spine
        ]
        joints += [l_hand, r_hand, hip]

    if coverage == "full":
        bones += [
            (hip, l_knee), (hip, r_knee),       # hip → knees
            (l_knee, l_foot), (r_knee, r_foot),  # knee → feet
        ]
        joints += [l_knee, r_knee, l_foot, r_foot]

    # --- Draw bones ---
    for a, b in bones:
        cv2.line(img, a, b, col, t, cv2.LINE_AA)

    # --- Draw joint dots ---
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
    """Simple cv2.imshow preview (dev on macOS / quick check).

    When called from a background thread (e.g. GUI pipeline), OpenCV HighGUI
    may throw "Unknown C++ exception" because the main thread owns the event
    loop.  In that case we gracefully degrade to a no-op so the pipeline keeps
    running without crashing.
    """

    def __init__(self, title: str = "aipubg"):
        self.title = title
        self._degraded = False  # set True after first cv2 failure

    def show(self, frame_bgr: np.ndarray) -> bool:
        if self._degraded:
            return True  # keep pipeline alive, just skip display
        try:
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            cv2.imshow(self.title, frame_bgr)
            return (cv2.waitKey(1) & 0xFF) != ord("q")   # False => quit
        except cv2.error:
            self._degraded = True
            print("[preview] cv2.imshow unavailable (background thread?) — "
                  "degrading to no-op")
            return True

    def close(self) -> None:
        if not self._degraded:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


# --------------------------------------------------------- macOS overlay ----

class _MacOverlayWindow:
    """Transparent always-on-top NSWindow overlay for macOS.

    Uses pyobjc AppKit: borderless window at floating level, layer-backed
    contentView. Each frame is converted BGR → RGBA (transparent where near-
    black), encoded as PNG via PIL, decoded to CGImage, and set on the layer.

    Must be created on the main thread (NSWindow requirement). The pipeline's
    update()/pump() calls can come from any thread since CALayer.setContents_
    is safe cross-thread and NSApp.updateWindows() flushes drawing.
    """

    def __init__(self, geometry: tuple[int, int] | None = None):
        from AppKit import (NSApplication, NSWindow, NSScreen, NSColor,
                            NSBorderlessWindowMask, NSFloatingWindowLevel)
        from Foundation import NSData  # noqa: F401 — needed for type

        self._is_macos = True
        self._closed = False

        # Ensure NSApp exists (may not if no tkinter/AppKit app was started)
        app = NSApplication.sharedApplication()
        if app is None:
            NSApplication.sharedApplication()
            app = NSApplication.sharedApplication()
        self._app = app

        # Determine window frame from screen or geometry hint
        screen_frame = NSScreen.mainScreen().frame()
        sw, sh = int(screen_frame.size.width), int(screen_frame.size.height)

        if geometry:
            w, h = geometry
            x = (sw - w) // 2
            y = 0
            frame_rect = ((x, y), (w, h))
        else:
            frame_rect = ((0, 0), (sw, sh))

        # Create borderless window
        win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            frame_rect, NSBorderlessWindowMask, 2, False)  # backing=NSBackingBuffered
        win.setLevel_(NSFloatingWindowLevel)
        win.setOpaque_(False)
        win.setBackgroundColor_(NSColor.clearColor())
        win.setIgnoresMouseEvents_(True)
        win.setHasShadow_(False)
        self._win = win

        # Layer-backed content view
        content_view = win.contentView()
        content_view.setWantsLayer_(True)
        self._layer = content_view.layer()

        # Show the window (orderFront, not makeKey — avoid stealing focus)
        win.orderFront_(None)

    def update(self, frame_bgr: np.ndarray) -> None:
        """Push an annotated BGR frame. Near-black pixels become transparent."""
        from AppKit import NSBitmapImageRep
        from Foundation import NSData
        from PIL import Image

        h, w = frame_bgr.shape[:2]

        # BGR → RGB
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Build RGBA: transparent where all channels < 8 (black bg)
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        mask = np.any(rgb > 8, axis=2)
        rgba[..., :3] = rgb
        rgba[..., 3] = mask.astype(np.uint8) * 255

        # Encode as PNG in memory
        img = Image.fromarray(rgba)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        # Decode to CGImage via NSBitmapImageRep
        nsdata = NSData.dataWithBytes_length_(png_bytes, len(png_bytes))
        reps = NSBitmapImageRep.imageRepsWithData_(nsdata)
        if not reps:
            return
        rep = reps[0]
        cg_img = rep.CGImage()

        # Set on layer (thread-safe for CALayer)
        self._layer.setContents_(cg_img)

    def pump(self) -> bool:
        """Flush AppKit drawing. Returns False if window was closed."""
        if self._closed:
            return False
        try:
            self._app.updateWindows()
        except Exception:
            return False
        return True

    def close(self) -> None:
        try:
            self._win.orderOut_(None)
            self._closed = True
        except Exception:
            pass


# -------------------------------------------------------- Windows overlay ---

class _TkOverlayWindow:
    """Always-on-top transparent tkinter overlay (Windows primary, macOS fallback).

    Usage: create once, then `update(frame_bgr)` each loop with the *annotated*
    frame (same size as the screen region). On Windows run PUBG in borderless
    window mode so the overlay stays visible.
    """

    def __init__(self, geometry: tuple[int, int] | None = None):
        import tkinter as tk

        self._is_macos = False
        self._tk = tk.Tk()
        self._tk.title("aipubg-overlay")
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


# --------------------------------------------------------- public factory ---

def OverlayWindow(geometry: tuple[int, int] | None = None):  # noqa: N802
    """Factory: returns the best overlay window for the current platform.

    macOS → _MacOverlayWindow (pyobjc NSWindow, per-pixel alpha)
    Windows → _TkOverlayWindow (tkinter -transparentcolor)
    """
    if sys.platform == "darwin":
        return _MacOverlayWindow(geometry=geometry)
    else:
        return _TkOverlayWindow(geometry=geometry)


def make_overlay_frame(frame_bgr: np.ndarray, dets: Iterable[Detection],
                       events: Sequence[SoundEvent] = (),
                       cfg: Config | None = None) -> np.ndarray:
    """draw_frame + key-color background so the overlay can punch holes."""
    cfg = cfg or Config()
    img = draw_frame(frame_bgr, dets, events, cfg)
    # background = near-black (becomes transparent via key color / alpha)
    bg = np.zeros_like(img)
    out = np.where(np.any(img > 8, axis=2, keepdims=True), img, bg)
    return out.astype(np.uint8)