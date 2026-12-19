"""Smoke test: YOLO person detection on a known image + overlay draw.

Downloads ultralytics' bus.jpg (has 2 people) if not present locally.
Usage: uv run python scripts/test_detect.py [image.jpg]
"""

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

from pubg_esp.config import Config
from pubg_esp.detector import PlayerDetector
from pubg_esp.overlay import draw_frame

ASSETS = [
    "https://ultralytics.com/images/bus.jpg",
    "https://raw.githubusercontent.com/ultralytics/assets/main/zidane.jpg",
]


def get_image() -> Path:
    local = Path(__file__).parent / "bus.jpg"
    if local.exists():
        return local
    for url in ASSETS:
        try:
            print(f"downloading {url} ...")
            urllib.request.urlretrieve(url, local)
            return local
        except Exception as e:
            print(f"  failed: {e}")
    raise SystemExit("no test image available (offline?) — drop bus.jpg into scripts/")


def main() -> None:
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else get_image()
    frame = cv2.imread(str(img_path))
    assert frame is not None, f"cannot read {img_path}"
    print(f"image: {img_path}  shape={frame.shape}")

    det = PlayerDetector(Config(model="yolo26n.pt", conf=0.25))
    dets = det.detect(frame)
    print(f"detections: {len(dets)}")
    for d in dets:
        print(f"  tid={d.tid} box=({d.x1},{d.y1})-({d.x2},{d.y2}) conf={d.conf:.2f}")

    assert len(dets) >= 1, "expected at least one person (bus.jpg has two)"

    out = draw_frame(frame, dets, cfg=Config())
    out_path = Path(__file__).parent / "detect_out.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"saved -> {out_path}")
    print("\nDETECT TEST PASSED")


if __name__ == "__main__":
    main()