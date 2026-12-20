"""PyInstaller build script for Windows onefile exe.

Usage (on a Windows machine with Python 3.11+):
    pip install pyinstaller
    python build_windows.py

Output: dist/AIPUBG.exe  (~1.5 GB, includes torch + model)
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

    # Collect model files to bundle (only those that exist)
    models_dir = ROOT / "_models"
    models_dir.mkdir(exist_ok=True)
    bundled_models = []
    for pt in ROOT.glob("*.pt"):
        shutil.copy2(pt, models_dir / pt.name)
        bundled_models.append(pt.name)

    # Ensure yolo26n.pt exists (required); warn if missing
    if "yolo26n.pt" not in bundled_models:
        print("[WARN] yolo26n.pt not found in project root!")
        print("       Download from: https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt")
        # Try to download it
        import urllib.request
        url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
        dest = models_dir / "yolo26n.pt"
        try:
            print(f"       Downloading {url} ...")
            urllib.request.urlretrieve(url, str(dest))
            bundled_models.append("yolo26n.pt")
            print("       Done.")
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
        "PIL._imagingtk",
        "tkinter",
        "tkinter.ttk",
        "tkinter.filedialog",
        "tkinter.messagebox",
        # Windows overlay (ctypes Win32)
        "ctypes",
        "ctypes.wintypes",
    ]

    # Data files to include (models that were actually collected)
    datas = [f"{models_dir}{os.sep}{m};." for m in bundled_models]

    hidden_args = " ".join(f'--hidden-import="{m}"' for m in hidden_imports)
    data_args = " ".join(f'--add-data="{d}"' for d in datas)

    cmd = f"""pyinstaller --onefile \
        --name "AIPUBG" \
        --console \
        --noconfirm \
        {data_args} \
        {" ".join(f'--hidden-import={m}' for m in hidden_imports)} \
        --collect-all ultralytics \
        --collect-submodules torch \
        src/aipubg/__main__.py"""

    print("=" * 60)
    print("Building AIPUBG.exe (onefile)...")
    print("=" * 60)
    print(cmd)
    print()

    result = subprocess.run(
        [sys.executable, "-m", "PyInstaller",
         "--onefile",
         "--name", "AIPUBG",
         "--console",
         "--noconfirm",
         *[f"--add-data={models_dir / m};." for m in bundled_models],
         *[f"--hidden-import={m}" for m in hidden_imports],
         "--collect-all", "ultralytics",
         "--collect-submodules", "torch",
         "src/aipubg/__main__.py"],
        cwd=ROOT,
    )

    # Cleanup temp models dir
    shutil.rmtree(models_dir, ignore_errors=True)

    if result.returncode == 0:
        exe = ROOT / "dist" / "AIPUBG.exe"
        size_mb = exe.stat().st_size / (1024 * 1024) if exe.exists() else 0
        print(f"\n✓ Build success: {exe}")
        print(f"  Size: {size_mb:.0f} MB")
    else:
        print("\n✗ Build failed")
        sys.exit(1)


if __name__ == "__main__":
    main()