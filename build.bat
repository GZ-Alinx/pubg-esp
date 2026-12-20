@echo off
setlocal enabledelayedexpansion

echo.
echo  ============================================
echo    AIPUBG Windows Build Script
echo  ============================================
echo.

:: ---------- Step 0: Check Python ----------
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] python not found. Install Python 3.11+ and check "Add to PATH"
    pause
    exit /b 1
)

for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo [INFO] Python: %PYVER%

:: ---------- Step 1: Create venv ----------
set VENV_DIR=.venv_build
if exist "%VENV_DIR%\Scripts\python.exe" (
    echo [SKIP] venv exists, reusing %VENV_DIR%
) else (
    echo.
    echo [Step 1/4] Creating virtual environment...
    python -m venv "%VENV_DIR%"
    if !errorlevel! neq 0 (
        echo [ERROR] venv creation failed
        pause
        exit /b 1
    )
)

set PY="%VENV_DIR%\Scripts\python.exe"
set PIP="%VENV_DIR%\Scripts\pip.exe"

:: ---------- Step 2: Install dependencies ----------
echo.
echo [Step 2/4] Installing dependencies + PyInstaller...
echo          (using Tsinghua mirror for speed)

set MIRROR=-i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn

%PIP% install --upgrade pip %MIRROR% >nul 2>&1
%PIP% install -e ".[windows]" pyinstaller %MIRROR% --timeout 120 --retries 5
if !errorlevel! neq 0 (
    echo.
    echo [WARN] Tsinghua mirror failed, retrying with default PyPI...
    %PIP% install -e ".[windows]" pyinstaller --timeout 60 --retries 3
    if !errorlevel! neq 0 (
        echo [ERROR] Dependency install failed
        pause
        exit /b 1
    )
)

:: ---------- Step 3: Build exe ----------
echo.
echo [Step 3/4] PyInstaller building (5-10 min)...
echo.
%PY% build_windows.py
if !errorlevel! neq 0 (
    echo.
    echo [ERROR] Build failed, check logs above
    pause
    exit /b 1
)

:: ---------- Step 4: Verify output ----------
echo.
echo [Step 4/4] Verifying...
if exist "dist\AIPUBG.exe" (
    for %%F in ("dist\AIPUBG.exe") do set EXE_SIZE=%%~zF
    set /a EXE_MB=!EXE_SIZE! / 1048576
    echo.
    echo  ============================================
    echo    BUILD SUCCESS
    echo    Output: dist\AIPUBG.exe
    echo    Size: !EXE_MB! MB
    if exist "dist\yolo26n.pt" (
        echo    Model: dist\yolo26n.pt (bundled)
    )
    echo  ============================================
) else (
    echo [WARN] dist\AIPUBG.exe not found, check logs
)

echo.
pause