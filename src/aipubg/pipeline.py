"""Main loop: capture -> YOLO detect -> sound bearing / aim / recoil -> overlay.

Usage examples:
  aipubg --source image --image shot.jpg --preview        # offline test
  aipubg --source video --video clip.mp4 --audio          # offline replay + audio
  aipubg --source screen --audio                          # live on Windows
  aipubg --source screen --aim --recoil                   # + aim assist
  aipubg --source screen --overlay                        # transparent topmost win

Data flow per tick:
  frame -> detector (every N frames) -> dets
        -> audio ring (sound events, TTL)
        -> AimController.update(dets)      -> mouse counts   [if --aim]
        -> RecoilCompensator.update(frame) -> pull px        [if --recoil]
        -> draw_frame + AIM label          -> preview / overlay / headless save

Firing signal (v2): three channels, OR-ed — real trigger key state (--trigger-key),
gunshot events in the audio ring, and the center-crop brightness jump. The key
channel is exact while held; the others cover setups without a readable key.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time

import cv2
import numpy as np

from .aim import AimConfig, AimController, MouseInjector
from .capture import get_source
from .config import Config
from .detector import PlayerDetector
from .logger import get_logger
from .overlay import PreviewWindow, draw_frame, make_overlay_frame
from .recoil import RecoilCompensator
from .weapon_detect import WeaponDetectConfig, WeaponDetector

# Audio bearing — optional (may not be bundled in all builds)
try:
    from .audio_bearing import AudioBearingAnalyzer, SoundEventRing, start_loopback_capture
    _HAS_AUDIO = True
except ImportError:
    _HAS_AUDIO = False

log = get_logger("pipeline")


def build_cfg(args: argparse.Namespace) -> Config:
    return Config(
        model=args.model,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        detect_every_n_frames=args.detect_every,
        spray_pattern=getattr(args, "spray", "none"),
        spray_blend=getattr(args, "spray_blend", 0.5),
    )


# ------------------------------------------------------------- trigger key ----

class TriggerKeyState:
    """Real mouse-button state via GetAsyncKeyState (Windows only).

    v1 firing was inferred from audio/pixels; this reads the actual button so a
    held trigger is exact and a tap is not missed between frames. Non-Windows
    dev boxes report "unknown" and the other channels take over.
    """

    VK_LBUTTON = 0x01
    VK_RBUTTON = 0x02

    def __init__(self, button: str = "left"):
        self.vk = self.VK_RBUTTON if button == "right" else self.VK_LBUTTON
        self._get_state = None
        try:
            import ctypes

            user32 = ctypes.windll.user32
            user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
            user32.GetAsyncKeyState.restype = ctypes.c_short
            self._get_state = user32.GetAsyncKeyState
        except Exception:
            pass  # non-Windows dev box

    @property
    def available(self) -> bool:
        return self._get_state is not None

    def pressed(self) -> bool | None:
        """True/False when readable, None on a dev box without user32."""
        if self._get_state is None:
            return None
        return bool(self._get_state(self.vk) & 0x8000)


class FiringDetector:
    """Decides the `firing` flag for recoil compensation.

    Channels, OR-ed (first exact one wins):
      * trigger key (--trigger-key): GetAsyncKeyState of L/R mouse button —
        exact while held; the v2 upgrade over inference.
      * audio: any gunshot SoundEvent in the ring => firing. Works when a
        WASAPI loopback device is available; coarse but zero extra wiring.
      * pixel: center-crop brightness jump between ticks — catches trigger
        pulls even with audio off, and muzzle flash/hit markers pop the metric.
    """

    def __init__(self, ring: SoundEventRing | None = None,
                 pixel_ratio: float = 2.5, min_px: float = 6.0,
                 key_state: TriggerKeyState | None = None):
        self.ring = ring
        self.key_state = key_state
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
        # channel 1: real trigger key state (exact while held)
        if self.key_state is not None:
            ks = self.key_state.pressed()
            if ks is True:
                return True

        # channel 2: gunshot events in the audio ring
        audio_hit = (self.ring is not None
                     and any(e.kind == "gunshot" for e in self.ring.active(0.6)))
        if audio_hit:
            return True

        # channel 3: pixel jump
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


def run(cfg: Config, args: argparse.Namespace, status_callback=None) -> None:
    """Main pipeline loop.

    status_callback: optional callable(status_dict) invoked every ~2s with keys:
        fps, targets, sounds, firing, weapon — for GUI live display.
    """
    log.info("=" * 60)
    log.info("AIPUBG pipeline starting")
    log.info("  source=%s  model=%s  conf=%.2f  imgsz=%d  device=%s",
             args.source, cfg.model, cfg.conf, cfg.imgsz, cfg.device or "auto")
    log.info("  detect_every=%d  audio=%s  aim=%s  recoil=%s  overlay=%s  preview=%s",
             cfg.detect_every_n_frames, args.audio, args.aim, args.recoil,
             args.overlay, args.preview)

    src = get_source(args.source, image_path=args.image, monitor=args.monitor,
                     video_path=getattr(args, "video", None))

    log.info("[capture] %s", src.name)
    detector = PlayerDetector(cfg)
    log.info("[model]   loaded %s  (names=%d classes)", cfg.model, len(detector.names))

    ring = None
    if args.audio and _HAS_AUDIO:
        analyzer = AudioBearingAnalyzer(cfg)
        ring = SoundEventRing()
        log.info("[audio]   enabled  sr=%d  win=%dms  kind_win=%dms",
                 cfg.sample_rate, cfg.window_ms, cfg.kind_window_ms)
        if getattr(args, "video", None):
            from .capture.video import VideoSource, decode_audio

            assert isinstance(src, VideoSource)
            audio = decode_audio(args.video, cfg.sample_rate)
            if len(audio) == 0:
                log.warning("[audio]   file has no track — bearing off")
                ring = None
            else:
                win = analyzer.win
                sr = cfg.sample_rate

                def _feed() -> None:
                    for start in range(0, len(audio), win):
                        blk = audio[start:start + win]
                        ev = analyzer.process_block(blk, t=start / sr)
                        if ev is not None:
                            ring.push(ev)

                threading.Thread(target=_feed, daemon=True).start()
                log.info("[audio]   file track %.1fs feeding on video timeline", len(audio) / sr)
        else:
            start_loopback_capture(analyzer, ring, device=args.audio_device)
            log.info("[audio]   loopback capture started (device=%s)", args.audio_device)

    aim: AimController | None = None
    injector: MouseInjector | None = None
    if args.aim:
        aim = AimController(AimConfig(
            strategy=getattr(args, 'aim_strategy', cfg.aim_strategy),
            sens_x=getattr(args, 'sens_x', cfg.sens_x),
            sens_y=getattr(args, 'sens_y', cfg.sens_y),
            scope_zoom=getattr(args, 'scope_zoom', cfg.scope_zoom),
            aim_point_ratio=cfg.aim_point_ratio,
            smoothing_alpha=cfg.aim_smoothing_alpha,
            deadzone_px=cfg.deadzone_px,
            max_counts_per_tick=cfg.max_counts_per_tick,
        ))
        injector = MouseInjector()
        log.info("[aim]     assist on  strategy=%s  sens=(%.2f,%.2f)  zoom=%.1f",
                 args.aim_strategy, args.sens_x, args.sens_y, args.scope_zoom)

    recoil: RecoilCompensator | None = None
    firing_det: FiringDetector | None = None
    if args.recoil:
        recoil = RecoilCompensator(spray_pattern=cfg.spray_pattern,
                                   spray_blend=cfg.spray_blend)
        key_state = TriggerKeyState(args.trigger_key) if args.trigger_key else None
        firing_det = FiringDetector(ring=ring, key_state=key_state)
        chans = []
        if key_state is not None and key_state.available:
            chans.append(f"key:{args.trigger_key}")
        if ring is not None:
            chans.append("audio")
        chans.append("pixel")
        log.info("[recoil]  compensation on  spray=%s  blend=%.2f  firing=%s",
                 cfg.spray_pattern, cfg.spray_blend, "|".join(chans))

    # weapon auto-detect (v0.3)
    wd: WeaponDetector | None = None
    if getattr(args, "weapon_detect", True):
        wd = WeaponDetector(WeaponDetectConfig())
        log.info("[weapon]  auto-detect on")

    # aim assist trigger key — only inject mouse move when this button is held.
    # Reuse the same TriggerKeyState as recoil; create one if not already made.
    aim_key_state: TriggerKeyState | None = None
    if args.aim and args.aim_inject:
        aim_trigger = getattr(args, 'aim_trigger_key', None) or getattr(args, 'trigger_key', None)
        if aim_trigger:
            aim_key_state = TriggerKeyState(aim_trigger)
            log.info("[aim]     trigger key = %s (inject only while held)", aim_trigger)

    overlay_win = None
    if args.overlay:
        from .overlay import OverlayWindow
        init_frame = src.read()
        if init_frame is not None:
            h, w = init_frame.shape[:2]
        else:
            for _ in range(10):
                time.sleep(0.05)
                init_frame = src.read()
                if init_frame is not None:
                    h, w = init_frame.shape[:2]
                    break
            else:
                log.warning("[overlay] dxcam cold start, using 1920x1080 default")
                h, w = 1920, 1080
        overlay_win = OverlayWindow(geometry=(w, h))
        log.info("[overlay] transparent topmost window up (%dx%d)", w, h)

    dets = []
    frame_no = 0
    fps_t0, fps_n = time.time(), 0
    preview = PreviewWindow() if args.preview else None

    # Overlay dirty tracking: only push a new overlay frame when something
    # actually changed (bbox positions moved, events appeared/disappeared).
    # This avoids redundant UpdateLayeredWindow calls that cause flicker.
    # We hash the bbox coordinates so we detect position changes even when
    # the count stays the same.
    _prev_overlay_sig: str = ""   # signature of last drawn overlay state
    _overlay_dirty = True         # first frame always draws (crosshair)

    try:
        while True:
            t0 = time.time()
            try:
                frame = src.read()
            except StopIteration:
                log.info("[capture] source ended after %d frames", frame_no)
                break
            if frame is None:
                # dxcam cold start or no new frame — skip this tick
                time.sleep(0.01)
                continue
            frame_no += 1
            h, w = frame.shape[:2]

            # detect every N frames; reuse last boxes in between
            detected_this_tick = False
            if frame_no % cfg.detect_every_n_frames == 1 or not dets:
                dets = detector.detect(frame)
                detected_this_tick = True

            events = ring.active(cfg.event_ttl_s) if ring else []

            # aim assist: target -> mouse counts (injected when trigger held)
            if aim is not None and injector is not None:
                dx, dy = aim.update(dets, w, h)
                should_inject = False
                if args.aim_inject:
                    # gate on trigger key: only move mouse while button is held
                    if aim_key_state is not None:
                        ks = aim_key_state.pressed()
                        # True=held, False=released, None=no user32 (dev box)
                        should_inject = (ks is True or ks is None)
                    else:
                        # no trigger key configured — inject every frame (--aim-inject only)
                        should_inject = True

                if should_inject and (dx != 0 or dy != 0):
                    injector.move(dx, dy)

            # recoil: center drift while firing; pull injected via SendInput
            pull = 0.0
            firing_now = False
            if recoil is not None and firing_det is not None:
                firing_now = firing_det.update(frame)
                pull = recoil.update(frame, firing_now)
                if pull > 0 and injector is not None and args.recoil_inject:
                    injector.move(0, pull)

            # weapon auto-detect (v0.3): feed shots + drift, classify per tick
            current_weapon: str | None = None
            if wd is not None:
                if firing_now:
                    wd.on_shot(t0)
                detected = wd.detect(frame)
                current_weapon = detected or wd.current

                # switch spray pattern when weapon changes (with fallback mapping)
                if detected and recoil is not None:
                    from .weapon_detect import get_spray_for_weapon, resolve_pattern_key, weapon_needs_spray
                    if weapon_needs_spray(detected):
                        matched_key = resolve_pattern_key(detected)
                        curve = get_spray_for_weapon(detected)
                        if recoil.spray_pattern_key != matched_key and curve:
                            recoil.set_spray(matched_key)
                            log.info("[weapon]  switched to %s -> spray=%s", detected, matched_key)

            out = draw_frame(frame, dets, events, cfg)
            if aim is not None and aim.st.target_tid is not None:
                cv2.putText(out, f"AIM tid={aim.st.target_tid}", (12, h - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 90, 255), 2, cv2.LINE_AA)

            fps_n += 1
            if time.time() - fps_t0 >= 2.0:
                cur_fps = fps_n / (time.time() - fps_t0)
                log.info("[fps]     %.1f  targets=%d  sounds=%d  firing=%s  weapon=%s",
                         cur_fps, len(dets), len(events), firing_now,
                         current_weapon or (wd.current_name if wd else None))
                if status_callback is not None:
                    try:
                        status_callback({
                            "fps": round(cur_fps, 1),
                            "targets": len(dets),
                            "sounds": len(events),
                            "firing": firing_now,
                            "weapon": current_weapon or (wd.current_name if wd else None),
                        })
                    except Exception:
                        pass
                fps_t0, fps_n = time.time(), 0

            if args.headless and not args.preview:
                cv2.imwrite(args.save or "out.jpg", out)
                log.info("[save]    %s", args.save or "out.jpg")
                break

            # --- Overlay update (dirty-gated by content signature) ---
            # Build a lightweight signature from bbox coords + event count.
            # Only redraw when the visual content actually changes — avoids
            # redundant UpdateLayeredWindow calls that cause compositor flicker.
            if overlay_win is not None:
                sig_parts = [f"{d.tid}:{d.x1},{d.y1},{d.x2},{d.y2}" for d in dets]
                sig_parts.append(f"ev:{len(events)}")
                cur_sig = "|".join(sig_parts)

                if cur_sig != _prev_overlay_sig:
                    _overlay_dirty = True
                    _prev_overlay_sig = cur_sig

                if _overlay_dirty:
                    overlay_win.update(make_overlay_frame(frame, dets, events, cfg))
                    _overlay_dirty = False
                # pump is cheap — always call to keep the window alive
                if not overlay_win.pump():
                    break

            if preview is not None:
                if not preview.show(out):
                    break
            else:
                time.sleep(0.005)
    except KeyboardInterrupt:
        log.info("[pipeline] interrupted by user")
    except Exception as e:
        import traceback
        log.error("[pipeline] crash: %s\n%s", e, traceback.format_exc())
    finally:
        src.close()
        if preview:
            preview.close()
        if overlay_win is not None:
            overlay_win.close()
        log.info("[pipeline] stopped after %d frames", frame_no)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="aipubg", description="PUBG vision ESP")
    p.add_argument("--source", choices=["screen", "image", "video"], default="screen")
    p.add_argument("--image", help="image path when --source image")
    p.add_argument("--video", help="video path when --source video (offline replay)")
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
    p.add_argument("--aim-trigger-key", choices=["left", "right"], default=None,
                   help="mouse button that gates aim inject (default: same as --trigger-key)")
    # recoil
    p.add_argument("--recoil", action="store_true", help="enable recoil compensation")
    p.add_argument("--recoil-inject", action="store_true", help="inject pull via SendInput")
    p.add_argument("--trigger-key", choices=["left", "right"], default=None,
                   help="read real mouse-button state (Windows GetAsyncKeyState)")
    # spray pattern (v2)
    p.add_argument("--spray", choices=["none", "m416", "akm", "beryl762"], default="none",
                   help="open-loop per-weapon pull curve")
    p.add_argument("--spray-blend", type=float, default=0.5,
                   help="weight of the open-loop curve (0..1)")
    # weapon detect
    p.add_argument("--no-weapon-detect", action="store_true",
                   help="disable automatic weapon identification")
    # output
    p.add_argument("--preview", action="store_true", help="cv2 preview window")
    p.add_argument("--overlay", action="store_true", help="transparent topmost overlay (Windows)")
    p.add_argument("--headless", action="store_true", help="detect once, save image")
    p.add_argument("--save", default=None)
    # GUI
    p.add_argument("--gui", action="store_true", help="launch tkinter control panel")
    args = p.parse_args(argv)

    if not getattr(args, "no_weapon_detect", False):
        args.weapon_detect = True
    else:
        args.weapon_detect = False

    if args.source == "image" and not args.image:
        p.error("--source image requires --image PATH")
    if args.source == "video" and not args.video:
        p.error("--source video requires --video PATH")

    if args.gui:
        launch_gui(cfg=build_cfg(args))
    else:
        run(build_cfg(args), args)


def launch_gui(cfg=None):
    """Launch the tkinter GUI control panel (entry point for `aipubg --gui`)."""
    from .gui import ControlPanel
    panel = ControlPanel(cfg)
    panel.run()
    return panel


if __name__ == "__main__":
    main()
