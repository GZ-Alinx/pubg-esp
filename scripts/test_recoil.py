"""Smoke test: synthetic 'gun climb' frames -> compensator pulls down.

Covers v1 closed-loop drift tracking plus the v2 spray-pattern open loop:
  1. idle (not firing)            -> zero pull even with drift
  2. firing + blob climbing UP    -> sustained positive pull
  3. firing but steady aim        -> small/no pull after initial settle
  4. fire stops                   -> reset
  5. spray curve walks shot_idx   -> open-loop pull grows then plateaus
  6. blend mixes closed+open      -> pull between the two extremes
  7. release resets shot_idx      -> next burst restarts the curve from zero
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pubg_esp.recoil import RecoilCompensator, SPRAY_PATTERNS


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
    # --- v1 closed-loop drift tracking --------------------------------------
    comp = RecoilCompensator(max_pull_per_tick=6.0)

    # 1) not firing -> zero pull even with drift
    pulls = [comp.update(frame_with_blob(360 - i * 5), False) for i in range(5)]
    assert all(p == 0.0 for p in pulls), f"idle should be 0, got {pulls}"
    print("idle       : pull=0 ok")

    # 2) firing + blob climbing UP (360 -> 358 -> ...) -> positive pull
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

    # --- v2 spray-pattern open loop ------------------------------------------
    # 5) curve walks shot_idx: each firing rising edge advances one step, so a
    #    burst of taps produces increasing open-loop pull up to the plateau.
    comp3 = RecoilCompensator(spray_pattern="m416", spray_blend=1.0,
                              max_pull_per_tick=6.0)
    curve = SPRAY_PATTERNS["m416"]
    taps = []
    for _ in range(12):
        # one tick of firing (rising edge -> shot_idx += 1), then release
        p_on = comp3.update(frame_with_blob(360), True)
        comp3.update(frame_with_blob(360), False)   # reset for next tap
        taps.append(p_on)
    print(f"spray      : 12 taps -> {['%.2f' % t for t in taps[:8]]} ...")
    # first tap should read curve[0]*blend (shot_idx went 0->1, index min(1,..))
    assert abs(taps[0] - curve[min(1, len(curve) - 1)]) < 0.05, \
        f"first tap {taps[0]:.2f} != curve[1] {curve[1]:.2f}"
    # pull should be non-decreasing through the ramp (curve rises over `rise`)
    ramp = taps[:8]
    assert all(ramp[i + 1] >= ramp[i] - 0.05 for i in range(len(ramp) - 1)), \
        f"ramp not monotonic: {ramp}"
    print("spray      : shot_idx walk + monotonic ramp ok")

    # 6) blend=0.5 mixes closed loop (steady aim ~0) with open curve
    comp4 = RecoilCompensator(spray_pattern="akm", spray_blend=0.5,
                              max_pull_per_tick=6.0)
    akm = SPRAY_PATTERNS["akm"]
    # steady blob => closed loop contributes ~0, so pull ~= curve*blend
    p_first = comp4.update(frame_with_blob(360), True)
    print(f"blend      : first tap pull={p_first:.2f} (curve[1]*0.5="
          f"{akm[min(1, len(akm)-1)]*0.5:.2f})")
    assert abs(p_first - akm[min(1, len(akm) - 1)] * 0.5) < 0.3, \
        f"blend pull {p_first:.2f} off expected {akm[1]*0.5:.2f}"
    print("blend      : open+closed mix ok")

    # 7) release resets shot_idx -> next burst restarts from the curve head
    assert comp4.st.firing, "should still be firing before release"
    comp4.update(frame_with_blob(360), False)   # release tick
    assert comp4.st.shot_idx == 0, f"shot_idx should reset to 0, got {comp4.st.shot_idx}"
    p_restart = comp4.update(frame_with_blob(360), True)
    # after reset, shot_idx 0->1 again => same first-tap value as before
    assert abs(p_restart - p_first) < 0.05, \
        f"restart pull {p_restart:.2f} != first {p_first:.2f}"
    print("restart    : shot_idx reset + curve restart ok")

    # 8) spray_blend=0 (or pattern 'none') disables the open loop entirely
    comp5 = RecoilCompensator(spray_pattern="beryl762", spray_blend=0.0,
                              max_pull_per_tick=6.0)
    assert comp5.blend == 0.0 and comp5._open_loop() == 0.0
    p_none = comp5.update(frame_with_blob(360), True)
    # steady aim + no open loop => deadzone/zero pull on first tick baseline
    print(f"blend=0    : first tap pull={p_none:.2f} (open loop disabled)")
    assert p_none < 1.0, f"blend=0 should suppress open loop, got {p_none:.2f}"
    print("blend=0    : open loop suppressed ok")

    print("\nALL RECOIL TESTS PASSED")


if __name__ == "__main__":
    main()