"""PyInstaller build script for Windows onefile exe.

Usage (on a Windows machine with Python 3.11+):
    pip install pyinstaller
    python build_windows.py

Output:
    dist/AIPUBG.exe       (~250 MB, torch + ultralytics)
    dist/yolo26n.pt       (model file, placed next to exe)
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def main():
    # Clean previous builds
    for d in ("build", "dist"):
        p = ROOT / d
        if p.exists():
            shutil.rmtree(p)

    dist_dir = ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)

    # Collect model files: copy to dist/ (next to exe, not inside onefile)
    bundled_models = []
    for pt in ROOT.glob("*.pt"):
        dest = dist_dir / pt.name
        shutil.copy2(pt, dest)
        bundled_models.append(pt.name)
        print(f"[model] {pt.name} -> dist/{pt.name}")

    # Ensure yolo26n.pt exists (required); warn if missing
    if "yolo26n.pt" not in bundled_models:
        print("[WARN] yolo26n.pt not found in project root!")
        url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
        dest = dist_dir / "yolo26n.pt"
        try:
            import urllib.request
            print(f"[model] Downloading {url} ...")
            urllib.request.urlretrieve(url, str(dest))
            bundled_models.append("yolo26n.pt")
            print("[model] Done.")
        except Exception as e:
            print(f"[ERROR] Download failed: {e}")
            sys.exit(1)

    # Hidden imports that PyInstaller often misses
    hidden_imports = [
        "ultralytics",
        "ultralytics.nn.tasks",
        "torch",
        "torchvision",
        "cv2",
        "numpy",
        "mss",
        "dxcam",
        "sounddevice",
        "PIL",
        "tkinter",
        "tkinter.ttk",
        "tkinter.filedialog",
        "tkinter.messagebox",
        "tkinter.simpledialog",
        "ctypes",
        "ctypes.wintypes",
        # aipubg submodules (ensure all bundled)
        "aipubg",
        "aipubg.config",
        "aipubg.logger",
        "aipubg.profiles",
        "aipubg.gui",
        "aipubg.pipeline",
        "aipubg.detector",
        "aipubg.overlay",
        "aipubg.audio_bearing",
        "aipubg.aim",
        "aipubg.recoil",
        "aipubg.weapon_detect",
        "aipubg.capture",
        "aipubg.capture.base",
        "aipubg.capture.video",
    ]

    print()
    print("=" * 60)
    print("Building AIPUBG.exe (onefile, model external)...")
    print(f"Models: {', '.join(bundled_models)}")
    print("=" * 60)
    print()

    result = subprocess.run(
        [sys.executable, "-m", "PyInstaller",
         "--onefile",
         "--name", "AIPUBG",
         "--console",
         "--noconfirm",
         *[f"--hidden-import={m}" for m in hidden_imports],
         "--collect-all", "ultralytics",
         "--collect-submodules", "torch",
         "--collect-submodules", "aipubg",
         "--paths", str(ROOT / "src"),
         "src/aipubg/__main__.py"],
        cwd=ROOT,
    )

    if result.returncode == 0:
        exe = dist_dir / "AIPUBG.exe"
        size_mb = exe.stat().st_size / (1024 * 1024) if exe.exists() else 0
        print(f"\n{'=' * 60}")
        print(f"  BUILD SUCCESS")
        print(f"  {exe}")
        print(f"  Size: {size_mb:.0f} MB")
        for m in bundled_models:
            mp = dist_dir / m
            if mp.exists():
                print(f"  {mp.name} ({mp.stat().st_size / (1024*1024):.1f} MB)")
        print(f"{'=' * 60}")
    else:
        print("\n[ERROR] Build failed")
        sys.exit(1)


if __name__ == "__main__":
    main()