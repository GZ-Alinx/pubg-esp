"""Overlay rendering: ESP drawing, preview window, and transparent topmost overlay.

Three output modes:
  * PreviewWindow — cv2.imshow debug window (main thread only on macOS)
  * _MacOverlayWindow — pyobjc NSWindow borderless + layer-backed CGImage
  * _Win32OverlayWindow — ctypes Win32 layered window (UpdateLayeredWindow)

Public API:
  draw_frame(frame, dets, events, cfg) -> annotated BGR frame (preview/debug)
  make_overlay_frame(...)              -> ESP-only on black bg for transparency
  OverlayWindow(geometry=...)          -> factory (macOS/Windows auto-select)
"""

from __future__ import annotations

import io
import math
import sys
import time
from typing import Iterable, Sequence

import cv2
import numpy as np

try:
    from .audio_bearing import SoundEvent
except ImportError:
    SoundEvent = None  # type: ignore[assignment,misc]

from .config import Config
from .detector import Detection
from .logger import get_logger

log = get_logger("aipubg.overlay")


# -------------------------------------------------------- ESP drawing --------

def draw_esp_box(img: np.ndarray, d: Detection, cfg: Config) -> None:
    """Draw detection box (corner style or full rect)."""
    x1, y1, x2, y2 = d.bbox
    color = (0, 255, 80) if d.cls_id == 0 else (80, 200, 255)  # person=green
    thickness = max(1, img.shape[1] // 640)

    style = getattr(cfg, 'overlay_style', 'box')
    if style == "skeleton":
        return  # skeleton mode draws bones instead of box

    if style == "corner":
        # corner brackets (四角描边)
        bw = x2 - x1
        bh = y2 - y1
        arm_x = max(bw // 4, 8)
        arm_y = max(bh // 6, 8)
        t = thickness + 1
        # top-left
        cv2.line(img, (x1, y1), (x1 + arm_x, y1), color, t)
        cv2.line(img, (x1, y1), (x1, y1 + arm_y), color, t)
        # top-right
        cv2.line(img, (x2, y1), (x2 - arm_x, y1), color, t)
        cv2.line(img, (x2, y1), (x2, y1 + arm_y), color, t)
        # bottom-left
        cv2.line(img, (x1, y2), (x1 + arm_x, y2), color, t)
        cv2.line(img, (x1, y2), (x1, y2 - arm_y), color, t)
        # bottom-right
        cv2.line(img, (x2, y2), (x2 - arm_x, y2), color, t)
        cv2.line(img, (x2, y2), (x2, y2 - arm_y), color, t)
    else:
        # full box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness + 1)

    # label
    cx = (x1 + x2) // 2
    label = f"{d.cls_name} {d.conf:.0%}" if d.cls_name else f"{d.conf:.0%}"
    cv2.putText(img, label, (cx - 20, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, color, 1, cv2.LINE_AA)


def draw_bearing_arrows(img: np.ndarray, events: Sequence[SoundEvent],
                        cfg: Config) -> None:
    """Draw directional arrows at screen edges for sound events."""
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2

    for ev in events:
        bearing = ev.bearing_deg  # -90..+90 (left..right)
        intensity = min(ev.strength / 0.5, 1.0)
        alpha = max(0.3, intensity)

        # arrow position on a circle around center
        radius = min(w, h) * 0.42
        angle_rad = math.radians(bearing - 90)  # 0=top
        ax = int(cx + radius * math.cos(angle_rad))
        ay = int(cy + radius * math.sin(angle_rad))

        # draw triangle arrow pointing outward
        size = max(12, min(w, h) // 40)
        color = (50, 200 * alpha, 255 * alpha)
        pts = np.array([
            [ax + int(size * math.cos(angle_rad)),
             ay + int(size * math.sin(angle_rad))],
            [ax + int(size * 0.6 * math.cos(angle_rad + 2.3)),
             ay + int(size * 0.6 * math.sin(angle_rad + 2.3))],
            [ax + int(size * 0.6 * math.cos(angle_rad - 2.3)),
             ay + int(size * 0.6 * math.sin(angle_rad - 2.3))],
        ], dtype=np.int32)
        cv2.fillPoly(img, [pts], color)

        # kind label
        if ev.kind:
            cv2.putText(img, ev.kind[:4], (ax - 10, ay + size + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def draw_skeleton(img: np.ndarray, d: Detection, cfg: Config) -> None:
    """Draw stick-figure skeleton from detection bbox proportions."""
    x1, y1, x2, y2 = d.bbox
    bw = x2 - x1
    bh = y2 - y1

    if bw < 5 or bh < 10:
        return  # too small to bother

    def pt(fy: float, fx_off: float = 0.0) -> tuple[int, int]:
        """Point at vertical fraction fy from top, horizontal offset fx_off."""
        px = (x1 + x2) // 2 + int(bw * fx_off)
        py = y1 + int(bh * fy)
        return (px, py)

    # Proportional keypoints (fractions of bbox height from top)
    head_top = pt(0.0)
    head_bot = pt(0.12)
    neck = pt(0.14)
    l_shoulder = pt(0.16, -0.35)
    r_shoulder = pt(0.16, 0.35)
    l_elbow = pt(0.35, -0.45)
    r_elbow = pt(0.35, 0.45)
    l_hand = pt(0.52, -0.5)
    r_hand = pt(0.52, 0.5)
    spine_mid = pt(0.38)
    hip = pt(0.50)
    l_hip = pt(0.50, -0.2)
    r_hip = pt(0.50, 0.2)
    l_knee = pt(0.72, -0.22)
    r_knee = pt(0.72, 0.22)
    l_foot = pt(0.98, -0.25)
    r_foot = pt(0.98, 0.25)

    # Coverage check: if bbox extends near bottom of screen, might be partial
    img_h = img.shape[0]
    near_bottom = y2 >= img_h * 0.95
    aspect = bh / max(bw, 1)

    # Determine visible bones based on coverage
    color = (0, 230, 120) if d.cls_id == 0 else (80, 200, 255)
    t = max(1, img.shape[1] // 640)

    # Always draw upper body
    bones_upper = [
        (head_top, head_bot),   # head
        (neck, spine_mid),      # neck to mid
        (spine_mid, hip),       # torso
        (l_shoulder, r_shoulder),  # shoulders
        (l_shoulder, l_elbow),  # left upper arm
        (r_shoulder, r_elbow),  # right upper arm
        (l_elbow, l_hand),      # left forearm
        (r_elbow, r_hand),      # right forearm
    ]

    bones_lower = [
        (hip, l_hip),           # hip spread L
        (hip, r_hip),           # hip spread R
        (l_hip, l_knee),        # left thigh
        (r_hip, r_knee),        # right thigh
        (l_knee, l_foot),       # left shin
        (r_knee, r_foot),       # right shin
    ]

    # Full coverage: aspect >= 2.2 and not near bottom edge
    full_coverage = (aspect >= 2.2) and not near_bottom

    bones_to_draw = list(bones_upper)
    if full_coverage or aspect >= 1.8:
        bones_to_draw.extend(bones_lower)

    for a, b in bones_to_draw:
        cv2.line(img, a, b, color, t + 1)

    # Joint dots
    joints = [neck, spine_mid, hip, l_shoulder, r_shoulder,
              l_elbow, r_elbow, l_hip, r_hip]
    if full_coverage:
        joints.extend([l_knee, r_knee])
    for j in joints:
        cv2.circle(img, j, max(2, t + 1), color, -1)


def draw_crosshair(img: np.ndarray, w: int, h: int, cfg: Config | None = None) -> None:
    """Draw a crosshair / small pixel box at screen center (the aim reticle)."""
    cx, cy = w // 2, h // 2
    color = (0, 255, 180)   # cyan-green, visible on most backgrounds
    t = max(1, min(w, h) // 640)

    style = getattr(cfg, 'crosshair_style', 'cross') if cfg else 'cross'

    if style == "box":
        # small square box around center (like a pixel-perfect reticle)
        half = max(8, min(w, h) // 120)
        cv2.rectangle(img, (cx - half, cy - half), (cx + half, cy + half), color, t)
    elif style == "dot":
        # single center dot
        r = max(2, t + 1)
        cv2.circle(img, (cx, cy), r, color, -1)
    else:
        # cross — four lines with a gap in the center
        gap = max(4, min(w, h) // 160)
        arm = max(12, min(w, h) // 50)
        cv2.line(img, (cx - arm, cy), (cx - gap, cy), color, t)   # left
        cv2.line(img, (cx + gap, cy), (cx + arm, cy), color, t)   # right
        cv2.line(img, (cx, cy - arm), (cx, cy - gap), color, t)   # top
        cv2.line(img, (cx, cy + gap), (cx, cy + arm), color, t)   # bottom


def draw_frame(frame_bgr: np.ndarray, dets: Iterable[Detection],
               events: Sequence[SoundEvent] = (), cfg: Config | None = None) -> np.ndarray:
    """Draw all ESP elements onto a copy of the frame (preview/debug mode)."""
    cfg = cfg or Config()
    img = frame_bgr.copy()

    style = getattr(cfg, 'overlay_style', 'box')

    for d in dets:
        if style == "skeleton":
            draw_skeleton(img, d, cfg)
        elif style != "hidden":
            draw_esp_box(img, d, cfg)

    # Sound bearing arrows (always drawn regardless of box/skeleton mode)
    if events:
        draw_bearing_arrows(img, events, cfg)

    return img


def draw_overlay_frame(dets: Iterable[Detection],
                       events: Sequence[SoundEvent] = (),
                       w: int = 1920, h: int = 1080,
                       cfg: Config | None = None) -> np.ndarray:
    """Draw ESP elements + crosshair on a **pure black** background.

    This is the frame fed to the transparent overlay window — only non-black
    pixels (ESP lines, skeleton bones, arrows, crosshair) survive as visible;
    everything else becomes fully transparent via per-pixel alpha.

    Unlike draw_frame(), this does NOT copy the game screen underneath.
    """
    cfg = cfg or Config()
    img = np.zeros((h, w, 3), dtype=np.uint8)   # pure black canvas

    style = getattr(cfg, 'overlay_style', 'box')

    for d in dets:
        if style == "skeleton":
            draw_skeleton(img, d, cfg)
        elif style != "hidden":
            draw_esp_box(img, d, cfg)

    # Sound bearing arrows
    if events:
        draw_bearing_arrows(img, events, cfg)

    # Crosshair at screen center (always visible on overlay)
    draw_crosshair(img, w, h, cfg)

    return img


# -------------------------------------------------------- Preview window -----

class PreviewWindow:
    """cv2.imshow debug preview. Degrades gracefully on non-main threads."""

    def __init__(self, title: str = "aipubg"):
        self.title = title
        self._degraded = False

    def show(self, frame_bgr: np.ndarray) -> bool:
        """Show frame. Returns False if user pressed 'q' to close."""
        if self._degraded:
            return True  # keep running but no display
        try:
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            cv2.imshow(self.title, frame_bgr)
            return (cv2.waitKey(1) & 0xFF) != ord('q')
        except cv2.error:
            # HighGUI not available from this thread — degrade silently
            self._degraded = True
            log.warning("PreviewWindow degraded (no HighGUI in thread)")
            return True

    def close(self) -> None:
        if not self._degraded:
            try:
                cv2.destroyAllWindows()
            except Exception:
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

        # Per-pixel alpha from brightness (smooth ramp for anti-aliased lines)
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        brightness = np.max(rgb, axis=2).astype(np.float32) / 255.0
        a = brightness * 0.92
        rgba[..., :3] = rgb
        rgba[..., 3] = (a * 255).astype(np.uint8)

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

class _Win32OverlayWindow:
    """Transparent always-on-top Win32 layered window (ctypes, no tkinter).

    Uses CreateWindowExW + UpdateLayeredWindow with a 32-bit DIB section.
    Per-pixel alpha via premultiplied ARGB — no color-key hack needed.
    Thread-safe: all Win32 calls are marshalled to the creating thread's
    message pump, but since we call them from one pipeline thread and the
    window has no input handling, it works fine cross-thread on Windows.

    PUBG must be in borderless-window mode for this to show above the game.
    """

    def __init__(self, geometry: tuple[int, int] | None = None):
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        self._closed = False

        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32

        # Screen dimensions
        sw = user32.GetSystemMetrics(0)   # SM_CXSCREEN
        sh = user32.GetSystemMetrics(1)   # SM_CYSCREEN

        if geometry:
            w, h = geometry
            x = (sw - w) // 2
            y = 0
        else:
            w, h = sw, sh
            x, y = 0, 0

        self._w = w
        self._h = h
        self._x = x
        self._y = y

        # --- Create a DIB section for the bitmap (32-bit BGRA) ---
        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),  # positive = bottom-up
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h  # negative = top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0  # BI_RGB

        self._hdc_screen = user32.GetDC(None)
        self._hdc_mem = gdi32.CreateCompatibleDC(self._hdc_screen)

        # Create DIB section
        lpBits = ctypes.c_void_p()
        self._hbm = gdi32.CreateDIBSection(
            self._hdc_mem, ctypes.byref(bmi), 0,
            ctypes.byref(lpBits), None, 0)
        old_bmp = gdi32.SelectObject(self._hdc_mem, self._hbm)

        # Pointer to pixel data (BGRA top-down)
        self._bits_ptr = lpBits
        self._bits_size = w * h * 4

        # --- Create layered window ---
        WS_EX_LAYERED    = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020   # click-through: mouse passes to game
        WS_EX_TOPMOST    = 0x00000008
        WS_POPUP         = 0x80000000

        self._hwnd = user32.CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST,
            "STATIC",          # window class (no interaction needed)
            "aipubg-overlay",
            WS_POPUP,
            x, y, w, h,
            None, None, None, None)

        if not self._hwnd:
            raise RuntimeError("CreateWindowExW failed for overlay")

        # Select our bitmap into the memory DC (already done above)
        gdi32.SelectObject(self._hdc_mem, self._hbm)

        # Show window without activating
        SW_SHOWNOACTIVATE = 4
        user32.ShowWindow(self._hwnd, SW_SHOWNOACTIVATE)

        # Store refs to prevent GC
        self._old_bmp = old_bmp
        log.info("Win32 layered window %dx%d at (%d,%d) hwnd=%s", w, h, x, y, self._hwnd)

    def update(self, frame_bgr: np.ndarray) -> None:
        """Push an annotated BGR frame. Near-black pixels become transparent."""
        if self._closed:
            return

        ctypes = self._ctypes
        wintypes = ctypes.wintypes
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32

        h, w = frame_bgr.shape[:2]

        # Resize if needed (shouldn't normally happen)
        if w != self._w or h != self._h:
            return  # skip mismatched frames for now

        # BGR → BGRA with per-pixel alpha (premultiplied for UpdateLayeredWindow)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Per-pixel alpha: use actual brightness as alpha so ESP lines are
        # semi-transparent and black background is fully transparent.
        # max(R,G,B) gives a natural alpha ramp for anti-aliased lines.
        brightness = np.max(rgb, axis=2).astype(np.float32) / 255.0

        # Build premultiplied BGRA (UpdateLayeredWindow with AC_SRC_ALPHA)
        bgra = np.empty((h, w, 4), dtype=np.uint8)
        a = brightness * 0.92   # slight transparency cap for ESP lines
        bgra[..., 0] = (rgb[..., 2].astype(np.float32) * a).astype(np.uint8)  # B premul
        bgra[..., 1] = (rgb[..., 1].astype(np.float32) * a).astype(np.uint8)  # G premul
        bgra[..., 2] = (rgb[..., 0].astype(np.float32) * a).astype(np.uint8)  # R premul
        bgra[..., 3] = (a * 255).astype(np.uint8)                            # A

        # Copy pixel data to DIB section
        src = bgra.ctypes.data_as(ctypes.c_void_p)
        ctypes.memmove(self._bits_ptr, src, self._bits_size)

        # UpdateLayeredWindow with per-pixel alpha
        class POINT(ctypes.Structure):
            _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

        class SIZE(ctypes.Structure):
            _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]

        class BLENDFUNCTION(ctypes.Structure):
            _fields_ = [
                ("BlendOp", wintypes.BYTE),
                ("AlphaFormat", wintypes.BYTE),
                ("SrcConstant", wintypes.BYTE),
                ("DestConstant", wintypes.BYTE),
            ]

        pt_dst = POINT(self._x, self._y)
        sz = SIZE(w, h)
        pt_src = POINT(0, 0)

        bf = BLENDFUNCTION()
        bf.BlendOp = 0       # AC_SRC_OVER
        bf.AlphaFormat = 1   # AC_SRC_ALPHA — use per-pixel alpha from DIB
        bf.SrcConstant = 255
        bf.DestConstant = 0

        ULW_ALPHA = 0x00000002

        user32.UpdateLayeredWindow(
            self._hwnd,
            self._hdc_screen,
            ctypes.byref(pt_dst),
            ctypes.byref(sz),
            self._hdc_mem,
            ctypes.byref(pt_src),
            0,                    # DC color key (unused with ULW_ALPHA)
            ctypes.byref(bf),
            ULW_ALPHA)

    def pump(self) -> bool:
        """Process messages. Returns False if closed."""
        return not self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            user32 = ctypes.windll.user32
            gdi32 = ctypes.windll.gdi32
            user32.DestroyWindow(self._hwnd)
            gdi32.DeleteObject(self._hbm)
            gdi32.DeleteDC(self._hdc_mem)
            user32.ReleaseDC(None, self._hdc_screen)
        except Exception:
            pass


# -------------------------------------------------- Windows tkinter fallback -

class _TkOverlayWindow:
    """Always-on-top transparent tkinter overlay (fallback if Win32 fails).

    NOTE: Requires being created on the same thread that calls update()/pump().
    In GUI mode this means it must run in the pipeline thread. Works but may
    conflict with a parent Tk root — prefer _Win32OverlayWindow when possible.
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
        brightness = np.max(rgb, axis=2)
        mask = brightness < 8   # very dark → transparent via chroma key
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
    Windows → _Win32OverlayWindow (ctypes layered window, no tkinter needed)
              falls back to _TkOverlayWindow if Win32 creation fails
    """
    if sys.platform == "darwin":
        return _MacOverlayWindow(geometry=geometry)

    # Windows: try native Win32 first, fall back to tkinter
    try:
        win = _Win32OverlayWindow(geometry=geometry)
        log.info("using Win32 layered window (native)")
        return win
    except Exception as e:
        log.warning("Win32 failed (%s), falling back to tkinter", e)
        return _TkOverlayWindow(geometry=geometry)


def make_overlay_frame(frame_bgr: np.ndarray, dets: Iterable[Detection],
                       events: Sequence[SoundEvent] = (),
                       cfg: Config | None = None) -> np.ndarray:
    """ESP-only overlay frame on black background (for transparent window).

    Only ESP elements (box/skeleton/arrows/crosshair) are drawn — the game
    screen is NOT copied underneath.  Black pixels become fully transparent
    via per-pixel alpha in the Win32/macOS overlay windows.

    Signature kept compatible with old callers that pass frame_bgr for size;
    the actual content comes from dets/events/cfg only.
    """
    cfg = cfg or Config()
    h, w = frame_bgr.shape[:2] if frame_bgr is not None else (1080, 1920)
    return draw_overlay_frame(dets, events, w=w, h=h, cfg=cfg)