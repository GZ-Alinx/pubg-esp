@echo off
:: ============================================================
::  AIPUBG Windows 一键打包脚本
::  用法: 双击运行或在终端执行 build.bat
::  前提: 系统已安装 Python 3.11+ (勾选 Add to PATH)
::  产出: dist\AIPUBG.exe
:: ============================================================

setlocal enabledelayedexpansion
chcp 65001 >nul 2>&1

echo.
echo  ╔══════════════════════════════════════════╗
echo  ║   AIPUBG Windows Build Script            ║
echo  ║   一键打包 AIPUBG.exe                    ║
echo  ╚══════════════════════════════════════════╝
echo.

:: ---------- Step 0: 检查 Python ----------
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 找不到 python，请先安装 Python 3.11+ 并勾选 "Add to PATH"
    pause
    exit /b 1
)

for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo [信息] Python 版本: %PYVER%

:: ---------- Step 1: 创建 venv ----------
set VENV_DIR=.venv_build
if exist "%VENV_DIR%\Scripts\python.exe" (
    echo [跳过] venv 已存在，复用 %VENV_DIR%
) else (
    echo.
    echo [Step 1/4] 创建虚拟环境...
    python -m venv "%VENV_DIR%"
    if !errorlevel! neq 0 (
        echo [错误] venv 创建失败
        pause
        exit /b 1
    )
)

set PY="%VENV_DIR%\Scripts\python.exe"
set PIP="%VENV_DIR%\Scripts\pip.exe"

:: ---------- Step 2: 安装依赖 ----------
echo.
echo [Step 2/4] 安装项目依赖 + PyInstaller...
%PIP% install --upgrade pip >nul 2>&1
%PIP% install -e ".[windows]" pyinstaller
if !errorlevel! neq 0 (
    echo [错误] 依赖安装失败，请检查网络或 Python 版本
    pause
    exit /b 1
)

:: ---------- Step 3: 打包 exe ----------
echo.
echo [Step 3/4] PyInstaller 打包中（约 5-10 分钟）...
echo.
%PY% build_windows.py
if !errorlevel! neq 0 (
    echo.
    echo [错误] 打包失败，请检查上方日志
    pause
    exit /b 1
)

:: ---------- Step 4: 验证产出 ----------
echo.
echo [Step 4/4] 验证产出...
if exist "dist\AIPUBG.exe" (
    for %%F in ("dist\AIPUBG.exe") do set EXE_SIZE=%%~zF
    set /a EXE_MB=!EXE_SIZE! / 1048576
    echo.
    echo  ╔══════════════════════════════════════════╗
    echo  ║   ✓ 打包成功！                          ║
    echo  ║   产出: dist\AIPUBG.exe                 ║
    echo  ║   大小: !EXE_MB! MB                     ║
    echo  ╚══════════════════════════════════════════╝
) else (
    echo [警告] dist\AIPUBG.exe 未找到，请检查日志
)

echo.
pause