"""Smoke test: fake detections -> target selection + mouse delta direction."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pubg_esp.aim import AimConfig, AimController
from pubg_esp.detector import Detection


def det(x1, y1, x2, y2, tid=None) -> Detection:
    return Detection(x1, y1, x2, y2, conf=0.9, tid=tid)


W, H = 1920, 1080
CX, CY = W // 2, H // 2


def main() -> None:
    # NOTE: EMA smoothing means the first tick only moves alpha * delta;
    # feed a few ticks like the real loop does (detections every frame).

    def settle(ctrl, dets, n=6):
        out = (0.0, 0.0)
        for _ in range(n):
            out = ctrl.update(dets, W, H)
        return out

    # 1) target LEFT of center -> dx negative (move left)
    c = AimController(AimConfig(sens_x=1.0, sens_y=1.0))
    dets = [det(CX - 300, CY - 200, CX - 150, CY + 200, tid=1)]
    dx, dy = settle(c, dets)
    print(f"left target : dx={dx:+.1f} dy={dy:+.1f}")
    assert dx < -50 and abs(dy) < 60, "expected strong left pull"

    # 2) target RIGHT -> dx positive
    c2 = AimController(AimConfig())
    dets = [det(CX + 200, CY - 150, CX + 340, CY + 180, tid=2)]
    dx, dy = settle(c2, dets)
    print(f"right target: dx={dx:+.1f} dy={dy:+.1f}")
    assert dx > 50

    # 3) nearest strategy picks the box closest to crosshair among several
    c3 = AimController(AimConfig(strategy="nearest"))
    far = det(CX - 700, CY - 200, CX - 560, CY + 200, tid=10)   # aim pt ~CX-630
    near = det(CX + 40, CY - 100, CX + 180, CY + 300, tid=11)   # aim pt ~CX+110
    t = c3.select_target([far, near], W, H)
    assert t is not None and t.tid == 11, f"expected nearest tid=11 got {t}"
    print("nearest     : picked tid=11 ok")

    # 4) largest strategy picks biggest box
    c4 = AimController(AimConfig(strategy="largest"))
    small = det(CX - 500, CY - 80, CX - 420, CY + 80, tid=20)
    big = det(100, 100, 700, 900, tid=21)
    t = c4.select_target([small, big], W, H)
    assert t is not None and t.tid == 21
    print("largest     : picked tid=21 ok")

    # 5) deadzone: target within 12px -> no move
    c5 = AimController(AimConfig())
    dets = [det(CX - 7, CY - 100, CX + 60, CY + 200, tid=3)]  # aim pt ~CX+26? adjust
    # aim point x = (CX-7+CX+60)//2 = CX+26 -> outside deadzone; make tighter:
    dets = [det(CX - 14, CY - 100, CX + 8, CY + 200, tid=3)]   # aim pt ~CX-3
    dx, dy = c5.update(dets, W, H)
    print(f"deadzone    : dx={dx:+.1f} dy={dy:+.1f}")
    assert abs(dx) < 1 and abs(dy) < 1

    # 6) scope zoom reduces vertical counts (4x scope: same px -> fewer counts)
    cz = AimController(AimConfig(scope_zoom=3.5))
    dets = [det(CX + 200, CY - 150, CX + 340, CY + 180, tid=4)]
    dxz, dyz = settle(cz, dets)
    _, dyno = settle(AimController(AimConfig()),
                     [det(CX + 200, CY - 150, CX + 340, CY + 180, tid=4)])
    print(f"zoom 4x     : dy={dyz:+.1f} vs hipfire dy={dyno:+.1f}")
    assert abs(dyz) < abs(dyno)

    # 7) no detections -> zero move + EMA decay
    dx, dy = c2.update([], W, H)
    print(f"empty       : dx={dx:+.1f} dy={dy:+.1f}")
    assert dx == 0.0 and dy == 0.0

    # 8) clamp: huge delta capped at max_counts_per_tick
    cc = AimController(AimConfig(max_counts_per_tick=60.0))
    dets = [det(0, 0, 100, 900, tid=5)]  # aim pt near (50, 315) -> dx ~ -910
    dx, dy = settle(cc, dets)
    print(f"clamp       : dx={dx:+.1f} (cap 60)")
    assert abs(dx) <= 60.0

    print("\nALL AIM TESTS PASSED")


if __name__ == "__main__":
    main()