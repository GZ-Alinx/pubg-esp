"""End-to-end pipeline test: FiringDetector channels + headless runs.

1. FiringDetector pixel mode: synthetic frames with a center brightness jump
   must report firing=True right after the flash, then settle back to False.
2. TriggerKeyState channel: a stubbed key state (held) forces firing even on
   an idle frame; None (dev box) falls through to the other channels.
3. Headless --source image run on bus.jpg must produce an annotated out file.
4. Headless --source video replay of assets/sample_person_shots.mp4 with
   --audio --recoil --spray m416 must exit 0 and log the audio feed + spray.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pubg_esp.pipeline import FiringDetector, TriggerKeyState  # noqa: E402


def make_frame(brightness: float) -> np.ndarray:
    """720p BGR frame with a bright center blob of given level."""
    img = np.full((720, 1280, 3), 30, dtype=np.uint8)
    cx, cy = 640, 360
    cv2.circle(img, (cx, cy), 90, (int(brightness),) * 3, -1)
    return img


class StubKeyState:
    """TriggerKeyState stand-in with a settable pressed() answer."""

    def __init__(self, value):
        self.value = value
        self.available = True

    def pressed(self):
        return self.value


def test_firing_detector_pixel() -> None:
    fd = FiringDetector(ring=None)

    # idle frames: no firing expected after warmup
    for _ in range(6):
        fd.update(make_frame(40))
    assert not fd.update(make_frame(40)), "idle frame reported firing"

    # muzzle flash / hit marker: center brightness jumps -> firing
    fired = fd.update(make_frame(230))
    assert fired, "brightness jump did not trigger firing"

    # back to idle: EMA re-absorbs the flash, no more firing
    for _ in range(10):
        fd.update(make_frame(45))
    assert not fd.update(make_frame(45)), "firing stuck on after flash decayed"

    print("pixel-mode  : jump triggers, idle quiet ok")


def test_firing_detector_key_channel() -> None:
    # real TriggerKeyState on a dev box (no user32): unavailable, pressed=None
    ks = TriggerKeyState("left")
    assert not ks.available and ks.pressed() is None, \
        "dev-box key state should report unknown"

    # stubbed held button: exact firing even on an idle frame
    fd = FiringDetector(ring=None, key_state=StubKeyState(True))
    for _ in range(4):
        fd.update(make_frame(40))
    assert fd.update(make_frame(40)), "held trigger did not force firing"

    # stubbed released: falls through to pixel channel (idle frame -> quiet)
    fd2 = FiringDetector(ring=None, key_state=StubKeyState(False))
    for _ in range(6):
        fd2.update(make_frame(40))
    assert not fd2.update(make_frame(40)), "released stub should not fire"

    # stubbed None (unknown): same fall-through as no key state at all —
    # the pixel jump still triggers after warmup
    fd3 = FiringDetector(ring=None, key_state=StubKeyState(None))
    for _ in range(6):
        fd3.update(make_frame(40))
    assert fd3.update(make_frame(230)), "None stub broke the pixel channel"

    print("key-channel : held forces fire, released/None fall through ok")


def test_headless_image() -> None:
    out = ROOT / "out_pipeline.jpg"
    if out.exists():
        out.unlink()
    r = subprocess.run(
        [sys.executable, "-m", "pubg_esp.pipeline",
         "--source", "image", "--image", str(ROOT / "scripts/bus.jpg"),
         "--aim", "--recoil", "--headless", "--save", str(out)],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert r.returncode == 0, f"pipeline failed:\n{r.stdout}\n{r.stderr}"
    assert out.exists(), "no output image written"

    img = cv2.imread(str(out))
    assert img is not None and img.shape[0] > 500, "output image unreadable"

    log = r.stdout
    for tag in ("[capture]", "[model]", "[aim]", "[recoil]", "[save]"):
        assert tag in log, f"missing {tag} in pipeline log:\n{log}"
    print(f"headless img: exit=0 out={out.name} ({out.stat().st_size//1024} KB) ok")


def test_headless_video() -> None:
    video = ROOT / "assets" / "sample_person_shots.mp4"
    assert video.exists(), f"missing {video}"
    r = subprocess.run(
        [sys.executable, "-m", "pubg_esp.pipeline",
         "--source", "video", "--video", str(video),
         "--audio", "--recoil", "--spray", "m416", "--spray-blend", "0.5",
         "--headless"],
        capture_output=True, text=True, cwd=ROOT, timeout=300,
    )
    assert r.returncode == 0, f"video pipeline failed:\n{r.stdout}\n{r.stderr}"
    log = r.stdout
    for tag in ("[capture]", "[audio]", "[recoil]"):
        assert tag in log, f"missing {tag} in video log:\n{log}"
    assert "spray=m416" in log, f"spray not logged:\n{log}"
    print("headless vid: exit=0 audio+spray path ok")


if __name__ == "__main__":
    test_firing_detector_pixel()
    test_firing_detector_key_channel()
    test_headless_image()
    test_headless_video()
    print("\nALL PIPELINE TESTS PASSED")
