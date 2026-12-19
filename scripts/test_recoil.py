"""Smoke test: synthetic 'gun climb' frames -> compensator pulls down."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pubg_esp.recoil import RecoilCompensator


def frame_with_blob(y_center: int, size: int = 720) -> np.ndarray:
    """Dark frame with a bright blob at y_center (aim-point proxy)."""
    img = np.zeros((size, size), dtype=np.uint8)
    r = 12
    ys, xs = np.mgrid[0:size, 0:size]
    mask = ((ys - y_center) ** 2 + (xs - size // 2) ** 2) < r * r
    img[mask] = 255
    return cv2_bgr(img)


def cv2_bgr(g: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def main() -> None:
    comp = RecoilCompensator(max_pull_per_tick=6.0)

    # 1) not firing -> zero pull even with drift
    pulls = [comp.update(frame_with_blob(360 - i * 5), False) for i in range(5)]
    assert all(p == 0.0 for p in pulls), f"idle should be 0, got {pulls}"
    print("idle       : pull=0 ok")

    # 2) firing + blob climbing UP (360 -> 340 -> ...) -> positive pull
    seq = [frame_with_blob(y) for y in (360, 358, 355, 351, 347, 343, 340)]
    total = 0.0
    for i, f in enumerate(seq):
        p = comp.update(f, True)
        total += p
        print(f"tick {i}: pull={p:.2f}px")
    assert total > 5.0, f"expected sustained downward pull, got {total:.1f}"
    print(f"firing     : cumulative pull={total:.1f}px over climb ok")

    # 3) firing but steady aim -> small/no pull after initial settle
    comp2 = RecoilCompensator()
    pulls2 = [comp2.update(frame_with_blob(360), True) for _ in range(8)]
    tail = sum(pulls2[4:])
    assert tail < 1.0, f"steady aim should stop pulling, got {tail:.2f}"
    print(f"steady     : tail pull={tail:.2f}px ok")

    # 4) fire stops -> reset
    p = comp.update(frame_with_blob(360), False)
    assert p == 0.0 and comp.st.baseline_y is None
    print("release    : reset ok")

    print("\nALL RECOIL TESTS PASSED")


if __name__ == "__main__":
    main()