"""Main loop: capture -> YOLO detect -> sound bearing / aim / recoil -> overlay.

Usage examples:
  pubg-esp --source image --image shot.jpg --preview        # offline test
  pubg-esp --source screen --audio                          # live on Windows
  pubg-esp --source screen --aim --recoil                   # + aim assist
  pubg-esp --source screen --overlay                        # transparent topmost win

Data flow per tick:
  frame -> detector (every N frames) -> dets
        -> audio ring (sound events, TTL)
        -> AimController.update(dets)      -> mouse counts   [if --aim]
        -> RecoilCompensator.update(frame) -> pull px        [if --recoil]
        -> draw_frame + AIM label          -> preview / overlay / headless save
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from .aim import AimConfig, AimController, MouseInjector
from .audio_bearing import AudioBearingAnalyzer, SoundEventRing, start_loopback_capture
from .capture import get_source
from .config import Config
from .detector import PlayerDetector
from .overlay import PreviewWindow, draw_frame, make_overlay_frame
from .recoil import RecoilCompensator


def build_cfg(args: argparse.Namespace) -> Config:
    return Config(
        model=args.model,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        detect_every_n_frames=args.detect_every,
    )


class FiringDetector:
    """Decides the `firing` flag for recoil compensation.

    v1 (audio): any gunshot SoundEvent in the ring => firing. Works when a
    WASAPI loopback device is available; coarse but zero extra wiring.
    v2 (pixel): center-crop brightness jump between ticks — catches trigger
    pulls even with audio off, and muzzle flash/hit markers pop the metric.
    """

    def __init__(self, ring: SoundEventRing | None = None,
                 pixel_ratio: float = 2.5, min_px: float = 6.0):
        self.ring = ring
        self.pixel_ratio = pixel_ratio   # jump must exceed ema * (ratio - 1)
        self.min_px = min_px             # ... and this many gray levels
        self._ema: float | None = None

    def _center_brightness(self, frame_bgr: np.ndarray) -> float:
        h, w = frame_bgr.shape[:2]
        cw, ch = int(w * 0.15), int(h * 0.15)
        crop = frame_bgr[h // 2 - ch: h // 2 + ch, w // 2 - cw: w // 2 + cw]
        if crop.size == 0 or crop.ndim != 3:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # top-half brightness: muzzle flash / hit marker pop out of the scene
        thr = np.percentile(gray, 50)
        bright = gray[gray > thr]
        return float(np.mean(bright)) if bright.size else 0.0

    def update(self, frame_bgr: np.ndarray | None = None) -> bool:
        audio_hit = (self.ring is not None
                     and any(e.kind == "gunshot" for e in self.ring.active(0.6)))
        if audio_hit:
            return True

        if frame_bgr is None:
            return False
        b = self._center_brightness(frame_bgr)
        if self._ema is None:
            self._ema = b
            return False
        jump = b - self._ema
        threshold = max(self.min_px, self._ema * (self.pixel_ratio - 1.0))
        self._ema = 0.85 * self._ema + 0.15 * b   # slow follow, flash pops out
        return bool(jump > threshold)


def run(cfg: Config, args: argparse.Namespace) -> None:
    src = get_source(args.source, image_path=args.image, monitor=args.monitor)

    print(f"[capture] {src.name}")
    detector = PlayerDetector(cfg)
    print(f"[model]   {cfg.model}  conf={cfg.conf} imgsz={cfg.imgsz} device={cfg.device or 'auto'}")

    ring: SoundEventRing | None = None
    if args.audio:
        analyzer = AudioBearingAnalyzer(cfg)
        ring = SoundEventRing()
        start_loopback_capture(analyzer, ring, device=args.audio_device)
        print(f"[audio]   loopback capture started (device={args.audio_device})")

    aim: AimController | None = None
    injector: MouseInjector | None = None
    if args.aim:
        aim = AimController(AimConfig(
            strategy=args.aim_strategy,
            sens_x=args.sens_x, sens_y=args.sens_y,
            scope_zoom=args.scope_zoom,
        ))
        injector = MouseInjector()
        print(f"[aim]     assist on (strategy={args.aim_strategy} "
              f"sens=({args.sens_x},{args.sens_y}) zoom={args.scope_zoom})")

    recoil: RecoilCompensator | None = None
    firing_det: FiringDetector | None = None
    if args.recoil:
        recoil = RecoilCompensator()
        firing_det = FiringDetector(ring=ring)
        print("[recoil]  compensation on "
              f"(firing={'audio+pixel' if ring else 'pixel'})")

    overlay_win = None
    if args.overlay:
        from .overlay import OverlayWindow
        h, w = src.read().shape[:2]
        overlay_win = OverlayWindow(geometry=(w, h))
        print("[overlay] transparent topmost window up")

    dets = []
    frame_no = 0
    fps_t0, fps_n = time.time(), 0
    preview = PreviewWindow() if args.preview else None

    try:
        while True:
            t0 = time.time()
            frame = src.read()
            frame_no += 1
            h, w = frame.shape[:2]

            # detect every N frames; reuse last boxes in between
            if frame_no % cfg.detect_every_n_frames == 1 or not dets:
                dets = detector.detect(frame)

            events = ring.active(cfg.event_ttl_s) if ring else []

            # aim assist: target -> mouse counts (injected when live)
            if aim is not None and injector is not None:
                dx, dy = aim.update(dets, w, h)
                if args.aim_inject or args.preview:
                    injector.move(dx, dy)   # preview: log only unless --aim-inject

            # recoil: center drift while firing; pull injected via SendInput
            pull = 0.0
            if recoil is not None and firing_det is not None:
                firing = firing_det.update(frame)
                pull = recoil.update(frame, firing)
                if pull > 0 and injector is not None and args.recoil_inject:
                    injector.move(0, pull)

            out = draw_frame(frame, dets, events, cfg)
            if aim is not None and aim.st.target_tid is not None:
                cv2.putText(out, f"AIM tid={aim.st.target_tid}", (12, h - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 90, 255), 2, cv2.LINE_AA)

            fps_n += 1
            if time.time() - fps_t0 >= 2.0:
                print(f"[fps]     {fps_n / (time.time() - fps_t0):.1f}  "
                      f"targets={len(dets)} sounds={len(events)}")
                fps_t0, fps_n = time.time(), 0

            if args.headless and not args.preview:
                cv2.imwrite(args.save or "out.jpg", out)
                print(f"[save]    {args.save or 'out.jpg'}")
                break

            if overlay_win is not None:
                overlay_win.update(make_overlay_frame(frame, dets, events, cfg))
                if not overlay_win.pump():
                    break

            if preview is not None:
                if not preview.show(out):
                    break
            else:
                time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if preview:
            preview.close()
        if overlay_win is not None:
            overlay_win.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pubg-esp", description="PUBG vision ESP")
    p.add_argument("--source", choices=["screen", "image"], default="screen")
    p.add_argument("--image", help="image path when --source image")
    p.add_argument("--monitor", type=int, default=1)
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None, help="cuda/mps/cpu/0")
    p.add_argument("--detect-every", type=int, default=2)
    # audio
    p.add_argument("--audio", action="store_true", help="enable sound bearing")
    p.add_argument("--audio-device", default=None, help="sounddevice index (WASAPI loopback)")
    # aim assist
    p.add_argument("--aim", action="store_true", help="enable aim assist")
    p.add_argument("--aim-strategy", choices=["nearest", "largest", "lowest"], default="nearest")
    p.add_argument("--sens-x", type=float, default=1.0)
    p.add_argument("--sens-y", type=float, default=1.0)
    p.add_argument("--scope-zoom", type=float, default=1.0)
    p.add_argument("--aim-inject", action="store_true", help="actually move the mouse")
    # recoil
    p.add_argument("--recoil", action="store_true", help="enable recoil compensation")
    p.add_argument("--recoil-inject", action="store_true", help="inject pull via SendInput")
    # output
    p.add_argument("--preview", action="store_true", help="cv2 preview window")
    p.add_argument("--overlay", action="store_true", help="transparent topmost overlay (Windows)")
    p.add_argument("--headless", action="store_true", help="detect once, save image")
    p.add_argument("--save", default=None)
    args = p.parse_args(argv)

    if args.source == "image" and not args.image:
        p.error("--source image requires --image PATH")

    run(build_cfg(args), args)


if __name__ == "__main__":
    main()