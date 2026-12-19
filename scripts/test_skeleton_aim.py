"""Test script: video source + skeleton ESP + aim assist visualization.

Runs the full pipeline on a video file with:
  * overlay_style = "skeleton" (bone lines)
  * aim assist ON (draws crosshair-to-target line, no mouse injection)
  * outputs annotated mp4 for review

Usage:
    python scripts/test_skeleton_aim.py [video_path] [--style skeleton|box]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Add src to path when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pubg_esp.config import Config
from pubg_esp.detector import PlayerDetector
from pubg_esp.aim import AimConfig, AimController
from pubg_esp.overlay import draw_frame


def draw_aim_line(img: np.ndarray, aim: AimController, w: int, h: int) -> None:
    """Draw a line from screen center to the locked target's aim point."""
    if aim.st.target_tid is None:
        return
    # Find the target detection in current frame (we pass it via closure below)
    pass  # handled inline


def main():
    p = argparse.ArgumentParser(description="Skeleton ESP + Aim test")
    p.add_argument("video", nargs="?", default=None, help="Video file path")
    p.add_argument("--style", choices=["skeleton", "box"], default="skeleton")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--detect-every", type=int, default=2)
    p.add_argument("--output", default=None, help="Output video path")
    args = p.parse_args()

    # Default to sample_person_shots.mp4 if no video given
    video_path = args.video or str(
        Path(__file__).resolve().parent.parent / "assets" / "sample_person_shots.mp4"
    )
    print(f"[test] source: {video_path}")
    print(f"[test] style:  {args.style}")

    # --- Config ---
    cfg = Config(
        model="yolo26n.pt",
        conf=args.conf,
        imgsz=args.imgsz,
        detect_every_n_frames=args.detect_every,
        overlay_style=args.style,
    )

    # --- Detector ---
    detector = PlayerDetector(cfg)
    print(f"[test] model loaded: {cfg.model}")

    # --- Aim assist (no injection, just visualization) ---
    aim_cfg = AimConfig(
        strategy="nearest",
        aim_point_ratio=0.35,
        smoothing_alpha=0.45,
        deadzone_px=12.0,
        max_counts_per_tick=60.0,
    )
    aim = AimController(aim_cfg)
    print("[test] aim assist: ON (visualization only)")

    # --- Open video ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] cannot open {video_path}")
        sys.exit(1)

    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[test] video: {vw}x{vh}, {fps:.1f}fps, {total_frames} frames")

    # --- Output writer ---
    out_path = args.output or str(
        Path(video_path).parent.parent / "out" / f"skeleton_aim_{args.style}.mp4"
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (vw, vh))
    print(f"[test] output: {out_path}")

    # --- Main loop ---
    dets = []
    frame_no = 0
    t_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_no += 1
        h, w = frame.shape[:2]

        # Detect every N frames
        if frame_no % cfg.detect_every_n_frames == 1 or not dets:
            dets = detector.detect(frame)

        # Aim assist update (computes dx/dy but we don't inject)
        aim_dx, aim_dy = aim.update(dets, w, h)

        # Draw ESP overlay (skeleton or box)
        out = draw_frame(frame, dets, events=(), cfg=cfg)

        # --- Aim visualization: crosshair + line to target ---
        cx, cy = w // 2, h // 2

        # Screen center crosshair
        ch_len = 16
        cv2.line(out, (cx - ch_len, cy), (cx + ch_len, cy), (0, 255, 255), 1)
        cv2.line(out, (cx, cy - ch_len), (cx, cy + ch_len), (0, 255, 255), 1)

        # Line from center to locked target aim point
        if aim.st.target_tid is not None and dets:
            # Find the target detection
            for d in dets:
                if d.tid == aim.st.target_tid:
                    # Aim point = upper portion of box (chest/head)
                    bx1, by1, bx2, by2 = d.x1, d.y1, d.x2, d.y2
                    bw, bh = bx2 - bx1, by2 - by1
                    aim_x = int(bx1 + bw * 0.5)
                    aim_y = int(by1 + bh * aim_cfg.aim_point_ratio)

                    # Draw line from crosshair to aim point
                    cv2.line(out, (cx, cy), (aim_x, aim_y), (70, 90, 255), 2, cv2.LINE_AA)
                    # Small circle at target aim point
                    cv2.circle(out, (aim_x, aim_y), 6, (70, 90, 255), 2)

                    # Label: dx/dy in counts
                    label = f"dx={aim_dx:.1f} dy={aim_dy:.1f}"
                    cv2.putText(out, label, (cx + 20, cy - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 90, 255), 1)
                    break

        # HUD info
        hud_y = h - 12
        targets_txt = f"targets={len(dets)} frame={frame_no}/{total_frames}"
        cv2.putText(out, targets_txt, (8, hud_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        style_txt = f"style={args.style} aim={'LOCK' if aim.st.target_tid else 'idle'}"
        cv2.putText(out, style_txt, (8, hud_y - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        writer.write(out)

        # Progress every 100 frames
        if frame_no % 100 == 0:
            elapsed = time.time() - t_start
            print(f"  [{frame_no}/{total_frames}] {elapsed:.1f}s "
                  f"targets={len(dets)} aim={'LOCK' if aim.st.target_tid else '-'}")

    # --- Done ---
    cap.release()
    writer.release()
    elapsed = time.time() - t_start
    print(f"\n[test] done: {frame_no} frames in {elapsed:.1f}s "
          f"({frame_no/elapsed:.1f} fps)")
    print(f"[test] output: {out_path}")


if __name__ == "__main__":
    main()