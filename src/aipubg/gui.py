"""Tkinter GUI control panel for aipubg.

Launches with `aipubg --gui` or `python -m aipubg.gui`.

Features:
  * Four tabs: Detection, Audio Bearing, Aim Assist, Recoil/Spray + Weapon Detect
  * Real-time status (FPS, targets, sounds) via callback from pipeline thread
  * Profile save/load (JSON presets)
  * Start/Stop controls the pipeline in a background daemon thread
  * All parameters update live — pipeline reads cfg on each tick

Dark theme with warm gold accent, Chinese labels throughout.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog, messagebox
from typing import Callable

from .config import Config
from .logger import get_logger, setup_logging
from .profiles import ProfileManager, config_to_dict, config_from_dict

log = get_logger("gui")


# --- Font constants -----------------------------------------------------------

_IS_MACOS = sys.platform == "darwin"

if _IS_MACOS:
    FONT_CN = ("PingFang SC", 10)
    FONT_CN_BOLD = ("PingFang SC", 10, "bold")
    FONT_CN_LG = ("PingFang SC", 12, "bold")
    FONT_CN_XL = ("PingFang SC", 15, "bold")
    FONT_MONO = ("Menlo", 10)
    FONT_MONO_SM = ("Menlo", 9)
else:
    FONT_CN = ("Microsoft YaHei UI", 10)
    FONT_CN_BOLD = ("Microsoft YaHei UI", 10, "bold")
    FONT_CN_LG = ("Microsoft YaHei UI", 12, "bold")
    FONT_CN_XL = ("Microsoft YaHei UI", 15, "bold")
    FONT_MONO = ("Consolas", 10)
    FONT_MONO_SM = ("Consolas", 9)


# --- Theme constants ---------------------------------------------------------

BG_DARK    = "#181b20"   # deep blue-black background
BG_CARD    = "#1e2228"   # card / panel surface
BG_TAB     = "#252a32"   # tab bar background
BG_TAB_ACT = "#2c3440"   # active/selected tab
ACCENT     = "#4ea8f7"   # cool blue accent (sections, highlights)
ACCENT_DIM = "#36709e"   # dimmed accent for selections
TEXT_W     = "#e4e8ee"   # primary text (cool white)
TEXT_G     = "#8b95a5"   # secondary / muted text
TEXT_D     = "#5c6575"   # tertiary / disabled text
GREEN      = "#3dd68c"   # start button, status active dot
RED        = "#f06050"   # stop button
BORDER     = "#2e3540"   # subtle separators
SLIDER_BG  = "#2a3040"   # slider trough


# --- Custom styled widgets ---------------------------------------------------

class Slider(tk.Frame):
    """Labeled slider with value display."""

    def __init__(self, parent, label: str, from_: float, to: float,
                 default: float, resolution: float = 0.01,
                 command: Callable | None = None, **kwargs):
        super().__init__(parent, bg=BG_CARD, **kwargs)
        self.command = command
        self.var = tk.DoubleVar(value=default)

        # Label row
        top = tk.Frame(self, bg=BG_CARD)
        top.pack(fill=tk.X)
        tk.Label(top, text=label, font=FONT_CN, fg=TEXT_G,
                 bg=BG_CARD).pack(side=tk.LEFT)
        self.val_lbl = tk.Label(top, text=f"{default:.2f}", font=FONT_MONO,
                                fg=TEXT_W, bg=BG_CARD, width=6, anchor=tk.E)
        self.val_lbl.pack(side=tk.RIGHT)

        # Slider
        s = ttk.Scale(self, from_=from_, to=to, variable=self.var,
                      command=self._on_move, orient=tk.HORIZONTAL)
        s.pack(fill=tk.X, pady=(2, 0))

    def _on_move(self, val):
        v = float(val)
        self.val_lbl.config(text=f"{v:.2f}")
        if self.command:
            self.command(v)

    def get(self) -> float:
        return self.var.get()

    def set(self, v: float):
        self.var.set(v)
        self.val_lbl.config(text=f"{v:.2f}")


class Dropdown(tk.Frame):
    """Labeled dropdown."""

    def __init__(self, parent, label: str, options: list[str],
                 default: str | None = None, command: Callable | None = None, **kwargs):
        super().__init__(parent, bg=BG_CARD, **kwargs)
        self.command = command
        self.options = options

        top = tk.Frame(self, bg=BG_CARD)
        top.pack(fill=tk.X)
        tk.Label(top, text=label, font=FONT_CN, fg=TEXT_G,
                 bg=BG_CARD).pack(side=tk.LEFT)

        self.var = tk.StringVar(value=default or options[0])
        self.combo = ttk.Combobox(top, textvariable=self.var, values=options,
                                  state="readonly", width=14, font=FONT_CN)
        self.combo.pack(side=tk.RIGHT)
        if command:
            self.combo.bind("<<ComboboxSelected>>", lambda e: command(self.get()))

    def get(self) -> str:
        return self.var.get()

    def set(self, v: str):
        self.var.set(v)


class CheckRow(tk.Frame):
    """Toggle-style checkbox: green ✓ when on, red ✗ when off."""

    def __init__(self, parent, label: str, default: bool = False,
                 command: Callable | None = None, **kwargs):
        super().__init__(parent, bg=BG_CARD, **kwargs)
        self.command = command
        self.var = tk.BooleanVar(value=default)

        # Indicator dot + label as clickable button
        self._indicator = tk.Label(self, text="✓" if default else "✗",
                                   fg=GREEN if default else RED, bg=BG_CARD,
                                   font=("Menlo", 12, "bold"), width=2)
        self._indicator.pack(side=tk.LEFT)

        self._label = tk.Label(self, text=label, font=FONT_CN,
                               fg=TEXT_W if default else TEXT_D, bg=BG_CARD)
        self._label.pack(side=tk.LEFT)

        # Click anywhere to toggle
        for w in (self, self._indicator, self._label):
            w.bind("<Button-1>", lambda e: self._toggle())

    def _toggle(self):
        new_val = not self.var.get()
        self.var.set(new_val)
        if new_val:
            self._indicator.config(text="✓", fg=GREEN)
            self._label.config(fg=TEXT_W)
        else:
            self._indicator.config(text="✗", fg=RED)
            self._label.config(fg=TEXT_D)
        if self.command:
            self.command(self.get())

    def get(self) -> bool:
        return self.var.get()

    def set(self, v: bool):
        self.var.set(v)
        if v:
            self._indicator.config(text="✓", fg=GREEN)
            self._label.config(fg=TEXT_W)
        else:
            self._indicator.config(text="✗", fg=RED)
            self._label.config(fg=TEXT_D)


class SectionHeader(tk.Frame):
    """Section title with accent line."""

    def __init__(self, parent, title: str, **kwargs):
        super().__init__(parent, bg=BG_CARD, **kwargs)
        tk.Label(self, text=title, font=FONT_CN_LG, fg=ACCENT,
                 bg=BG_CARD).pack(side=tk.LEFT, padx=(0, 12))
        sep = tk.Frame(self, height=1, bg=BORDER)
        sep.pack(side=tk.LEFT, fill=tk.X, expand=True, pady=(7, 0))


# --- Main GUI window ---------------------------------------------------------

class ControlPanel:
    """Main control panel window."""

    def __init__(self, cfg: Config | None = None):
        setup_logging()  # ensure log file + console handlers exist early
        log.info("=" * 60)
        log.info("AIPUBG GUI starting")

        self.cfg = cfg or Config()
        self.pm = ProfileManager()
        self._pipeline_thread: threading.Thread | None = None
        self._running = False
        self._status_callback: Callable | None = None

        # Build window
        self.root = tk.Tk()
        self.root.title("AIPUBG 控制面板")
        self.root.geometry("960x720")
        self.root.configure(bg=BG_DARK)
        self.root.minsize(800, 600)

        self._setup_styles()
        self._build_ui()

    def _setup_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")

        # Notebook (tabs)
        style.configure("Dark.TNotebook", background=BG_DARK, borderwidth=0)
        style.configure("Dark.TNotebook.Tab", background=BG_TAB, foreground=TEXT_G,
                        padding=[18, 10], font=FONT_CN_BOLD, borderwidth=0)
        style.map("Dark.TNotebook.Tab",
                  background=[("selected", BG_TAB_ACT)],
                  foreground=[("selected", ACCENT)])

        # Combobox
        style.configure("TCombobox", fieldbackground=BG_CARD, background=BG_TAB,
                        foreground=TEXT_W, arrowcolor=ACCENT, borderwidth=1,
                        lightcolor=BG_CARD, darkcolor=BG_CARD)
        style.map("TCombobox",
                  fieldbackground=[("readonly", BG_CARD)],
                  selectbackground=[("readonly", ACCENT_DIM)])

        # Scale (slider track + thumb)
        style.configure("Horizontal.TScale", background=BG_CARD,
                        troughcolor=SLIDER_BG, borderwidth=0,
                        lightcolor=ACCENT, darkcolor=ACCENT)
        style.map("Horizontal.TScale.Traveler",
                  background=[("active", ACCENT), ("pressed", "#6dc0ff")],
                  bordercolor=[("!active", BG_CARD)])

        # Checkbutton styling
        style.configure("TCheckbutton", background=BG_CARD, foreground=TEXT_G,
                        font=FONT_CN)
        style.map("TCheckbutton",
                  background=[("active", BG_CARD)],
                  foreground=[("active", TEXT_W)])

    def _build_ui(self):
        # --- Title bar ---
        title_bar = tk.Frame(self.root, bg=BG_DARK, height=40)
        title_bar.pack(fill=tk.X, padx=16, pady=(8, 0))
        tk.Label(title_bar, text="●", fg=ACCENT, bg=BG_DARK,
                 font=("Menlo", 12)).pack(side=tk.LEFT)
        tk.Label(title_bar, text=" AIPUBG ", fg=TEXT_W, bg=BG_DARK,
                 font=FONT_CN_XL).pack(side=tk.LEFT)
        from . import __version__ as _ver
        tk.Label(title_bar, text=f"控制面板 v{_ver}", fg=TEXT_D, bg=BG_DARK,
                 font=FONT_CN).pack(side=tk.LEFT, padx=(4, 0))

        # --- Bottom bar (pack FIRST so it stays visible) ---
        self._build_bottom_bar()

        # --- Main layout: left (tabs) + right (status panel) ---
        main = tk.Frame(self.root, bg=BG_DARK)
        main.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 4))

        left = tk.Frame(main, bg=BG_DARK)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right = tk.Frame(main, bg=BG_CARD, width=240)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(12, 0))
        right.pack_propagate(False)

        # --- Notebook tabs ---
        nb = ttk.Notebook(left, style="Dark.TNotebook")
        nb.pack(fill=tk.BOTH, expand=True)

        self._build_detection_tab(nb)
        self._build_audio_tab(nb)
        self._build_aim_tab(nb)
        self._build_recoil_tab(nb)

        # --- Right panel: status + profiles ---
        self._build_status_panel(right)
        self._build_profile_panel(right)

    # === Tab builders ========================================================

    def _build_detection_tab(self, nb):
        f = tk.Frame(nb, bg=BG_CARD)
        nb.add(f, text=" 检测识别 ")

        SectionHeader(f, "AI 模型设置").pack(fill=tk.X, padx=16, pady=(14, 6))

        self.dd_model = Dropdown(f, "用哪个模型文件", ["yolo26n.pt", "best.pt", "yolov8n.pt"],
                                 default=self.cfg.model)
        self.dd_model.pack(fill=tk.X, padx=16, pady=5)

        self.dd_device = Dropdown(f, "跑在什么设备上（显卡还是CPU）", ["自动", "mps", "cpu", "0"],
                                  default="自动")
        self.dd_device.pack(fill=tk.X, padx=16, pady=5)

        self.sl_conf = Slider(f, "识别门槛（越高越严，宁可漏也不误报）", 0.05, 0.95, self.cfg.conf,
                              command=lambda v: setattr(self.cfg, 'conf', v))
        self.sl_conf.pack(fill=tk.X, padx=16, pady=5)

        self.sl_iou = Slider(f, "重复框合并力度（越低，重叠的框合得越狠）", 0.20, 0.80, self.cfg.iou,
                             command=lambda v: setattr(self.cfg, 'iou', v))
        self.sl_iou.pack(fill=tk.X, padx=16, pady=5)

        self.dd_imgsz = Dropdown(f, "画面分析精度（越大越准但更卡）", ["640", "960", "1280"],
                                 default=str(self.cfg.imgsz),
                                 command=lambda v: setattr(self.cfg, 'imgsz', int(v)))
        self.dd_imgsz.pack(fill=tk.X, padx=16, pady=5)

        SectionHeader(f, "性能调节").pack(fill=tk.X, padx=16, pady=(14, 6))

        self.sl_detect_every = Slider(f, "隔几帧扫一次（越大越省资源，但反应慢）", 1, 5, float(self.cfg.detect_every_n_frames),
                                      resolution=1, command=lambda v: setattr(self.cfg, 'detect_every_n_frames', int(v)))
        self.sl_detect_every.pack(fill=tk.X, padx=16, pady=5)

        self.sl_track_smooth = Slider(f, "框的平滑度（越高框越稳不抖）", 0.1, 0.95, self.cfg.track_smoothing,
                                      command=lambda v: setattr(self.cfg, 'track_smoothing', v))
        self.sl_track_smooth.pack(fill=tk.X, padx=16, pady=5)

        SectionHeader(f, "敌人身上画什么").pack(fill=tk.X, padx=16, pady=(14, 6))

        style_options = ["box", "skeleton", "hidden"]
        self._style_labels = {"box": "方框（四角描边）", "skeleton": "骨骼线（人形骨架）", "hidden": "不画（只给瞄准和压枪用数据）"}
        style_labels = self._style_labels

        self.dd_overlay_style = Dropdown(
            f, "显示效果", style_options,
            default=self.cfg.overlay_style if hasattr(self.cfg, 'overlay_style') else "box")
        # Patch the display text to show Chinese labels while storing English keys
        self.dd_overlay_style.combo['values'] = [style_labels[s] for s in style_options]
        current_label = style_labels.get(self.dd_overlay_style.var.get(), "方框（四角描边）")
        self.dd_overlay_style.var.set(current_label)

        def _on_style_change(selected: str):
            # Map Chinese label back to English key
            for k, v in style_labels.items():
                if selected == v:
                    setattr(self.cfg, 'overlay_style', k)
                    return
            setattr(self.cfg, 'overlay_style', selected)

        self.dd_overlay_style.combo.bind("<<ComboboxSelected>>", lambda e: _on_style_change(self.dd_overlay_style.get()))
        self.dd_overlay_style.pack(fill=tk.X, padx=16, pady=5)

    def _build_audio_tab(self, nb):
        f = tk.Frame(nb, bg=BG_CARD)
        nb.add(f, text=" 声音方位 ")

        SectionHeader(f, "什么时候算听到枪声").pack(fill=tk.X, padx=16, pady=(14, 6))

        self.sl_onset_ratio = Slider(f, "触发灵敏度（越高越难响，能过滤杂音）", 1.5, 8.0, self.cfg.onset_ratio,
                                     command=lambda v: setattr(self.cfg, 'onset_ratio', v))
        self.sl_onset_ratio.pack(fill=tk.X, padx=16, pady=5)

        self.sl_min_energy = Slider(f, "最低音量门槛（太低会把环境噪音也当枪声）", 0.0002, 0.005, self.cfg.min_energy_floor,
                                    command=lambda v: setattr(self.cfg, 'min_energy_floor', v))
        self.sl_min_energy.pack(fill=tk.X, padx=16, pady=5)

        SectionHeader(f, "怎么区分枪声和脚步声").pack(fill=tk.X, padx=16, pady=(14, 6))

        self.sl_gunshot_str = Slider(f, "枪声门槛（越高越只认大口径的响）", 0.05, 0.50, self.cfg.gunshot_strength,
                                     command=lambda v: setattr(self.cfg, 'gunshot_strength', v))
        self.sl_gunshot_str.pack(fill=tk.X, padx=16, pady=5)

        self.sl_gunshot_back = Slider(f, "背后枪声衰减（越小，背后的枪也越容易被认出来）", 0.3, 1.0, self.cfg.gunshot_strength_back,
                                      command=lambda v: setattr(self.cfg, 'gunshot_strength_back', v))
        self.sl_gunshot_back.pack(fill=tk.X, padx=16, pady=5)

        SectionHeader(f, "判断声音在正面还是背后").pack(fill=tk.X, padx=16, pady=(14, 6))

        self.sl_back_hf = Slider(f, "前后判定阈值（越高越容易判成正面来的）", 0.0005, 0.010, self.cfg.back_hf_min,
                                 command=lambda v: setattr(self.cfg, 'back_hf_min', v))
        self.sl_back_hf.pack(fill=tk.X, padx=16, pady=5)

        SectionHeader(f, "箭头方向校准").pack(fill=tk.X, padx=16, pady=(14, 6))

        self.sl_pan_gain = Slider(f, "左右幅度放大（箭头偏得不够就调大）", 0.5, 1.5, self.cfg.pan_gain,
                                  command=lambda v: setattr(self.cfg, 'pan_gain', v))
        self.sl_pan_gain.pack(fill=tk.X, padx=16, pady=5)

        self.sl_pan_offset = Slider(f, "整体偏移修正（箭头老偏一边就调这个归零）", -20, 20, self.cfg.pan_offset_deg,
                                    command=lambda v: setattr(self.cfg, 'pan_offset_deg', v))
        self.sl_pan_offset.pack(fill=tk.X, padx=16, pady=5)

        self.sl_smooth_alpha = Slider(f, "箭头平滑度（越高越稳，但跟得慢半拍）", 0.1, 0.9, self.cfg.smoothing_alpha,
                                      command=lambda v: setattr(self.cfg, 'smoothing_alpha', v))
        self.sl_smooth_alpha.pack(fill=tk.X, padx=16, pady=5)

    def _build_aim_tab(self, nb):
        f = tk.Frame(nb, bg=BG_CARD)
        nb.add(f, text=" 辅助瞄准 ")

        SectionHeader(f, "锁谁").pack(fill=tk.X, padx=16, pady=(14, 6))

        # Strategy dropdown: Chinese display, English storage
        strat_options = ["nearest", "largest", "lowest"]
        strat_labels = {"nearest": "离准星最近的人", "largest": "画面里框最大的人（最近的）", "lowest": "位置最低的人"}

        self.dd_strategy = Dropdown(f, "锁定方式", strat_options, default="nearest")
        self.dd_strategy.combo['values'] = [strat_labels[s] for s in strat_options]
        current_strat_label = strat_labels.get(self.dd_strategy.var.get(), "离准星最近的人")
        self.dd_strategy.var.set(current_strat_label)

        def _on_strategy_change(selected: str):
            for k, v in strat_labels.items():
                if selected == v:
                    setattr(self.cfg, 'aim_strategy', k)
                    return
            setattr(self.cfg, 'aim_strategy', selected)

        self.dd_strategy.combo.bind("<<ComboboxSelected>>", lambda e: _on_strategy_change(self.dd_strategy.get()))
        self.dd_strategy.pack(fill=tk.X, padx=16, pady=5)

        self.sl_aim_ratio = Slider(f, "瞄哪个部位（0.35≈胸口，0.5≈腰）", 0.15, 0.60,
                                   getattr(self.cfg, 'aim_point_ratio', 0.35),
                                   command=lambda v: setattr(self.cfg, 'aim_point_ratio', v))
        self.sl_aim_ratio.pack(fill=tk.X, padx=16, pady=5)

        SectionHeader(f, "鼠标速度标定").pack(fill=tk.X, padx=16, pady=(14, 6))

        self.sl_sens_x = Slider(f, "水平方向（转得不够快就调大）", 0.1, 5.0,
                                getattr(self.cfg, 'sens_x', 1.0),
                                command=lambda v: setattr(self.cfg, 'sens_x', v))
        self.sl_sens_x.pack(fill=tk.X, padx=16, pady=5)

        self.sl_sens_y = Slider(f, "垂直方向（压不住枪就调大）", 0.1, 5.0,
                                getattr(self.cfg, 'sens_y', 1.0),
                                command=lambda v: setattr(self.cfg, 'sens_y', v))
        self.sl_sens_y.pack(fill=tk.X, padx=16, pady=5)

        self.sl_scope_zoom = Slider(f, "开镜补偿系数（倍镜放大后目标变小，要补回来）", 0.8, 8.0,
                                    getattr(self.cfg, 'scope_zoom', 1.0),
                                    command=lambda v: setattr(self.cfg, 'scope_zoom', v))
        self.sl_scope_zoom.pack(fill=tk.X, padx=16, pady=5)

        SectionHeader(f, "吸力控制").pack(fill=tk.X, padx=16, pady=(14, 6))

        self.sl_aim_smooth = Slider(f, "跟枪丝滑度（越高越顺但反应慢半拍）", 0.1, 0.95,
                                    getattr(self.cfg, 'aim_smoothing_alpha', 0.45),
                                    command=lambda v: setattr(self.cfg, 'aim_smoothing_alpha', v))
        self.sl_aim_smooth.pack(fill=tk.X, padx=16, pady=5)

        self.sl_deadzone = Slider(f, "死区大小（目标离准星多近以内不吸）", 2, 40,
                                  getattr(self.cfg, 'deadzone_px', 12), resolution=1,
                                  command=lambda v: setattr(self.cfg, 'deadzone_px', v))
        self.sl_deadzone.pack(fill=tk.X, padx=16, pady=5)

        self.sl_max_counts = Slider(f, "每帧最大移动量（防止猛吸过头甩飞）", 10, 150,
                                    getattr(self.cfg, 'max_counts_per_tick', 60), resolution=1,
                                    command=lambda v: setattr(self.cfg, 'max_counts_per_tick', v))
        self.sl_max_counts.pack(fill=tk.X, padx=16, pady=5)

        SectionHeader(f, "准星样式").pack(fill=tk.X, padx=16, pady=(14, 6))

        crosshair_options = ["cross", "box", "dot"]
        crosshair_labels = {"cross": "十字线（四线带间隙）", "box": "小方框", "dot": "圆点"}

        self.dd_crosshair = Dropdown(f, "屏幕中心准星样式", crosshair_options,
                                     default=getattr(self.cfg, 'crosshair_style', 'cross'))
        self.dd_crosshair.combo['values'] = [crosshair_labels[s] for s in crosshair_options]
        current_ch_label = crosshair_labels.get(self.dd_crosshair.var.get(), "十字线（四线带间隙）")
        self.dd_crosshair.var.set(current_ch_label)

        def _on_crosshair_change(selected: str):
            for k, v in crosshair_labels.items():
                if selected == v:
                    setattr(self.cfg, 'crosshair_style', k)
                    return
            setattr(self.cfg, 'crosshair_style', selected)

        self.dd_crosshair.combo.bind("<<ComboboxSelected>>", lambda e: _on_crosshair_change(self.dd_crosshair.get()))
        self.dd_crosshair.pack(fill=tk.X, padx=16, pady=5)

    def _build_recoil_tab(self, nb):
        f = tk.Frame(nb, bg=BG_CARD)
        nb.add(f, text=" 压枪/弹道 ")

        SectionHeader(f, "用哪把枪的弹道").pack(fill=tk.X, padx=16, pady=(14, 6))

        # Spray pattern dropdown: Chinese display, English storage
        spray_options = ["none", "m416", "akm", "beryl762"]
        spray_labels = {"none": "不手动选（交给自动识别）", "m416": "M416", "akm": "AKM", "beryl762": "Beryl M762"}

        self.dd_spray = Dropdown(f, "手动指定枪型", spray_options,
                                 default=self.cfg.spray_pattern)
        self.dd_spray.combo['values'] = [spray_labels[s] for s in spray_options]
        current_spray_label = spray_labels.get(self.dd_spray.var.get(), "不手动选（交给自动识别）")
        self.dd_spray.var.set(current_spray_label)

        def _on_spray_change(selected: str):
            for k, v in spray_labels.items():
                if selected == v:
                    setattr(self.cfg, 'spray_pattern', k)
                    return
            setattr(self.cfg, 'spray_pattern', selected)

        self.dd_spray.combo.bind("<<ComboboxSelected>>", lambda e: _on_spray_change(self.dd_spray.get()))
        self.dd_spray.pack(fill=tk.X, padx=16, pady=5)

        self.sl_spray_blend = Slider(f, "弹道曲线权重（0=纯看实际漂移，1=纯按预设拉）", 0.0, 1.0, self.cfg.spray_blend,
                                     command=lambda v: setattr(self.cfg, 'spray_blend', v))
        self.sl_spray_blend.pack(fill=tk.X, padx=16, pady=5)

        SectionHeader(f, "怎么判断你在开枪").pack(fill=tk.X, padx=16, pady=(14, 6))

        self.dd_trigger = Dropdown(f, "用哪个键触发（读鼠标按键）", ["不指定（靠声音+画面）", "左键", "右键"],
                                   default="不指定（靠声音+画面）")
        self.dd_trigger.pack(fill=tk.X, padx=16, pady=5)

        self.chk_audio_ch = CheckRow(f, "听到枪响就算在打（音频检测）", default=True)
        self.chk_audio_ch.pack(fill=tk.X, padx=16, pady=3)

        self.chk_pixel_ch = CheckRow(f, "画面亮度跳变也算开火（兜底方案）", default=True)
        self.chk_pixel_ch.pack(fill=tk.X, padx=16, pady=3)

        SectionHeader(f, "自动识别枪型").pack(fill=tk.X, padx=16, pady=(14, 6))

        self.chk_weapon_detect = CheckRow(f, "切枪时自动换弹道曲线（推荐开）", default=True,
                                          command=lambda v: None)
        self.chk_weapon_detect.pack(fill=tk.X, padx=16, pady=3)

        self.dd_wd_hud_region = Dropdown(f, "弹药数字在屏幕哪个位置读", ["默认 (右下角)", "自定义"],
                                         default="默认 (右下角)")
        self.dd_wd_hud_region.pack(fill=tk.X, padx=16, pady=5)

        self.sl_wd_tolerance = Slider(f, "射速匹配容差（越小越严格，认枪更准）", 0.010, 0.060, 0.025,
                                      command=None)
        self.sl_wd_tolerance.pack(fill=tk.X, padx=16, pady=5)

        self.lbl_detected_weapon = tk.Label(f, text="当前识别: —", font=FONT_CN,
                                            fg=TEXT_D, bg=BG_CARD, anchor=tk.W)
        self.lbl_detected_weapon.pack(fill=tk.X, padx=16, pady=(8, 4))

    # === Right panel =========================================================

    def _build_status_panel(self, parent):
        frame = tk.Frame(parent, bg=BG_CARD)
        frame.pack(fill=tk.X, padx=8, pady=(12, 0))

        # Status header with colored dot indicator
        status_hdr = tk.Frame(frame, bg=BG_CARD)
        status_hdr.pack(anchor=tk.W, fill=tk.X)
        self._status_dot = tk.Label(status_hdr, text="●", fg=TEXT_D, bg=BG_CARD,
                                    font=("Menlo", 10))
        self._status_dot.pack(side=tk.LEFT)
        tk.Label(status_hdr, text=" 运行状态", font=FONT_CN_BOLD,
                 fg=ACCENT, bg=BG_CARD).pack(side=tk.LEFT)

        self.status_labels: dict[str, tk.Label] = {}
        for key, label in [("fps", "帧率"), ("targets", "目标数"),
                           ("sounds", "声音事件"), ("firing", "开火源"),
                           ("weapon", "当前武器")]:
            row = tk.Frame(frame, bg=BG_CARD)
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=label, font=FONT_CN, fg=TEXT_D,
                     bg=BG_CARD).pack(side=tk.LEFT)
            lbl = tk.Label(row, text="—", font=FONT_MONO_SM, fg=TEXT_W,
                           bg=BG_CARD)
            lbl.pack(side=tk.RIGHT)
            self.status_labels[key] = lbl

    def _build_profile_panel(self, parent):
        frame = tk.Frame(parent, bg=BG_CARD)
        frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(16, 8))

        tk.Label(frame, text="配置预设", font=FONT_CN_BOLD,
                 fg=ACCENT, bg=BG_CARD).pack(anchor=tk.W)

        # Profile listbox
        lb_frame = tk.Frame(frame, bg=BG_DARK)
        lb_frame.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

        self.profile_listbox = tk.Listbox(lb_frame, bg=BG_TAB, fg=TEXT_G,
                                          selectbackground=ACCENT_DIM,
                                          selectforeground="#ffffff",
                                          font=FONT_CN, borderwidth=0,
                                          activestyle="none",
                                          highlightthickness=1,
                                          highlightbackground=BORDER)
        self.profile_listbox.pack(fill=tk.BOTH, expand=True)

        btn_row = tk.Frame(frame, bg=BG_CARD)
        btn_row.pack(fill=tk.X, pady=(8, 0))

        for text, cmd in [("保存", self._save_profile), ("加载", self._load_selected),
                          ("删除", self._delete_profile)]:
            tk.Button(btn_row, text=text, font=FONT_CN, bg=BG_TAB,
                      fg=TEXT_G, activebackground=BORDER, activeforeground=TEXT_W,
                      relief=tk.FLAT, highlightthickness=0, padx=10, pady=4,
                      cursor="hand2", command=cmd).pack(side=tk.LEFT, padx=(0, 5))

        self._refresh_profile_list()

    def _build_bottom_bar(self):
        bar = tk.Frame(self.root, bg=BG_CARD, height=60)
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        # top border line
        tk.Frame(bar, height=1, bg=BORDER).pack(fill=tk.X, side=tk.TOP)

        inner = tk.Frame(bar, bg=BG_CARD)
        inner.pack(fill=tk.X, padx=20, pady=10)

        # Start button (ttk style to bypass macOS native theme)
        style = ttk.Style(self.root)
        style.configure("Start.TButton", background="#1a7a45", foreground="#ffffff",
                        font=("Menlo", 13, "bold"), padding=[24, 8], borderwidth=0)
        style.map("Start.TButton",
                  background=[("!disabled", "#1a7a45"), ("active", "#22964f"),
                              ("disabled", "#2a3040")],
                  foreground=[("!disabled", "#ffffff"), ("disabled", TEXT_D)])

        style.configure("Stop.TButton", background="#8b2a2a", foreground="#ffffff",
                        font=("Menlo", 13, "bold"), padding=[24, 8], borderwidth=0)
        style.map("Stop.TButton",
                  background=[("!disabled", "#8b2a2a"), ("active", "#b03636"),
                              ("disabled", "#2a3040")],
                  foreground=[("!disabled", "#ffffff"), ("disabled", TEXT_D)])

        self.btn_start = ttk.Button(inner, text="▶ 启动", style="Start.TButton",
                                    cursor="hand2", command=self._start)
        self.btn_start.pack(side=tk.LEFT, padx=(0, 10))

        # Stop button
        self.btn_stop = ttk.Button(inner, text="■ 停止", style="Stop.TButton",
                                   cursor="hand2", state=tk.DISABLED, command=self._stop)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 20))

        # Source: always screen capture (no selector needed)
        self._source = "screen"

        # Audio toggle
        self.chk_audio_on = CheckRow(inner, "音频", default=False)
        self.chk_audio_on.pack(side=tk.LEFT, padx=(0, 8))

        # Aim toggle
        self.chk_aim_on = CheckRow(inner, "瞄准", default=False)
        self.chk_aim_on.pack(side=tk.LEFT, padx=(0, 8))

        # Recoil toggle
        self.chk_recoil_on = CheckRow(inner, "压枪", default=True)
        self.chk_recoil_on.pack(side=tk.LEFT, padx=(0, 20))

        # Overlay toggle (transparent topmost window over game)
        self.chk_overlay = CheckRow(inner, "透明覆盖层", default=False)
        self.chk_overlay.pack(side=tk.LEFT, padx=(0, 8))

        # Preview toggle
        self.chk_preview = CheckRow(inner, "调试窗口", default=True)
        self.chk_preview.pack(side=tk.LEFT)

    # === Actions =============================================================

    def _start(self):
        """Start the pipeline in a background thread."""
        if self._running:
            return
        log.info("[gui] ▶ Start pressed")
        self._running = True
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self._status_dot.config(fg=GREEN)

        t = threading.Thread(target=self._run_pipeline, daemon=True)
        self._pipeline_thread = t
        t.start()

    def _stop(self):
        """Signal pipeline to stop."""
        log.info("[gui] ■ Stop pressed")
        self._running = False
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self._status_dot.config(fg=TEXT_D)

    def _run_pipeline(self):
        """Build args namespace and call pipeline.run()."""
        try:
            from .pipeline import run as pipeline_run
            import argparse

            log.info("[gui] building pipeline Namespace...")
            # Build a Namespace from current GUI state
            # Resolve trigger key: user's choice in recoil tab, or default to
            # left-click when aim is on (so aim assist gates on fire button).
            tk_val = self._trigger_key_value()
            if tk_val is None and self.chk_aim_on.get():
                tk_val = "left"   # sensible default: gate aim on LMB

            ns = argparse.Namespace(
                source="screen",
                image=None,
                video=None,
                monitor=1,
                model=self.cfg.model,
                conf=self.cfg.conf,
                imgsz=self.cfg.imgsz,
                device=self.dd_device.get() if self.dd_device.get() != "自动" else None,
                detect_every=int(self.sl_detect_every.get()),
                audio=self.chk_audio_on.get(),
                audio_device=None,
                aim=self.chk_aim_on.get(),
                aim_strategy=getattr(self.cfg, 'aim_strategy', 'nearest'),
                sens_x=self.sl_sens_x.get(),
                sens_y=self.sl_sens_y.get(),
                scope_zoom=self.sl_scope_zoom.get(),
                aim_inject=True,  # GUI mode: inject when aim toggle is on
                aim_trigger_key=tk_val,  # gate aim inject on this button
                recoil=self.chk_recoil_on.get(),
                recoil_inject=True,  # GUI mode: inject when recoil toggle is on
                trigger_key=tk_val,
                spray=self.cfg.spray_pattern,
                spray_blend=self.cfg.spray_blend,
                weapon_detect=self.chk_weapon_detect.get(),
                # Preview (cv2.imshow): works from background thread on Windows;
                # macOS needs main-thread event loop so we skip it there.
                preview=(self.chk_preview.get() if hasattr(self, 'chk_preview') else False)
                        and not _IS_MACOS,
                overlay=self.chk_overlay.get() if hasattr(self, 'chk_overlay') else False,
                headless=False,
                save=None,
            )

            # Source is always screen — no file dialog needed

            def _status_cb(status: dict):
                self.update_status(
                    fps=status.get("fps", 0),
                    targets=status.get("targets", 0),
                    sounds=status.get("sounds", 0),
                    firing="开火" if status.get("firing") else "—",
                    weapon=status.get("weapon") or "—",
                )

            log.info("[gui] launching pipeline thread")
            pipeline_run(self.cfg, ns, status_callback=_status_cb)
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            log.error("[gui] pipeline error: %s\n%s", e, tb)
        finally:
            self.root.after(0, self._on_pipeline_done)

    def _on_pipeline_done(self):
        self._running = False
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self._status_dot.config(fg=TEXT_D)

    def _trigger_key_value(self) -> str | None:
        v = self.dd_trigger.get()
        if "左" in v:
            return "left"
        elif "右" in v:
            return "right"
        return None

    # === Status update (called from pipeline thread via root.after) ==========

    def update_status(self, fps: float = 0, targets: int = 0,
                      sounds: int = 0, firing: str = "—", weapon: str = "—"):
        """Thread-safe status update."""
        self.root.after(0, lambda: self._apply_status(fps, targets, sounds, firing, weapon))

    def _apply_status(self, fps, targets, sounds, firing, weapon):
        self.status_labels["fps"].config(text=f"{fps:.1f}")
        self.status_labels["targets"].config(text=str(targets))
        self.status_labels["sounds"].config(text=str(sounds))
        self.status_labels["firing"].config(text=firing)
        self.status_labels["weapon"].config(text=weapon)

    # === Profile management ===================================================

    def _refresh_profile_list(self):
        self.profile_listbox.delete(0, tk.END)
        for name in self.pm.list_profiles():
            self.profile_listbox.insert(tk.END, name)

    def _save_profile(self):
        name = filedialog.asksaveasfilename(
            title="保存配置预设", defaultextension=".json",
            initialfile="新预设.json")
        if not name:
            return
        stem = Path(name).stem
        data = config_to_dict(self.cfg)
        # Add GUI-specific fields (aim_strategy etc. are now Config fields,
        # but we also store toggle states that aren't in Config)
        data.update({
            "source": "screen",
            "audio": self.chk_audio_on.get(),
            "aim": self.chk_aim_on.get(),
            "recoil": self.chk_recoil_on.get(),
            "overlay": self.chk_overlay.get() if hasattr(self, 'chk_overlay') else False,
            "preview": self.chk_preview.get(),
            "weapon_detect": self.chk_weapon_detect.get(),
        })
        self.pm.save(stem, data)
        self._refresh_profile_list()

    def _load_selected(self):
        sel = self.profile_listbox.curselection()
        if not sel:
            return
        name = self.profile_listbox.get(sel[0])
        data = self.pm.load(name)
        if data is None:
            messagebox.showwarning("加载失败", f"无法读取预设: {name}")
            return
        # Apply to config — all Config fields (including new aim_* ones)
        new_cfg = config_from_dict(data)
        for field_name in ("conf", "iou", "imgsz", "model", "detect_every_n_frames",
                           "track_smoothing", "onset_ratio", "min_energy_floor",
                           "gunshot_strength", "gunshot_strength_back", "back_hf_min",
                           "pan_gain", "pan_offset_deg", "smoothing_alpha",
                           "spray_pattern", "spray_blend", "overlay_style",
                           "aim_strategy", "sens_x", "sens_y", "scope_zoom",
                           "aim_point_ratio", "aim_smoothing_alpha",
                           "deadzone_px", "max_counts_per_tick"):
            if hasattr(new_cfg, field_name):
                setattr(self.cfg, field_name, getattr(new_cfg, field_name))
        # Sync detection tab widgets
        self.sl_conf.set(self.cfg.conf)
        self.sl_iou.set(self.cfg.iou)
        self.dd_imgsz.set(str(self.cfg.imgsz))
        self.dd_model.set(self.cfg.model)
        self.sl_detect_every.set(float(self.cfg.detect_every_n_frames))
        self.sl_track_smooth.set(self.cfg.track_smoothing)
        # Sync overlay style dropdown (Chinese label via shared _style_labels)
        sl = getattr(self, '_style_labels', {"box": "方框（四角描边）", "skeleton": "骨骼线（人形骨架）", "hidden": "不画（只给瞄准和压枪用数据）"})
        self.dd_overlay_style.var.set(sl.get(self.cfg.overlay_style, sl["box"]))
        # Sync audio tab widgets
        self.sl_onset_ratio.set(self.cfg.onset_ratio)
        self.sl_min_energy.set(self.cfg.min_energy_floor)
        self.sl_gunshot_str.set(self.cfg.gunshot_strength)
        self.sl_gunshot_back.set(self.cfg.gunshot_strength_back)
        self.sl_back_hf.set(self.cfg.back_hf_min)
        self.sl_pan_gain.set(self.cfg.pan_gain)
        self.sl_pan_offset.set(self.cfg.pan_offset_deg)
        self.sl_smooth_alpha.set(self.cfg.smoothing_alpha)
        # Sync aim tab widgets
        strat_labels = {"nearest": "离准星最近的人", "largest": "画面里框最大的人（最近的）", "lowest": "位置最低的人"}
        self.dd_strategy.var.set(strat_labels.get(getattr(self.cfg, 'aim_strategy', 'nearest'), strat_labels["nearest"]))
        self.sl_aim_ratio.set(getattr(self.cfg, 'aim_point_ratio', 0.35))
        self.sl_sens_x.set(getattr(self.cfg, 'sens_x', 1.0))
        self.sl_sens_y.set(getattr(self.cfg, 'sens_y', 1.0))
        self.sl_scope_zoom.set(getattr(self.cfg, 'scope_zoom', 1.0))
        self.sl_aim_smooth.set(getattr(self.cfg, 'aim_smoothing_alpha', 0.45))
        self.sl_deadzone.set(getattr(self.cfg, 'deadzone_px', 12))
        self.sl_max_counts.set(getattr(self.cfg, 'max_counts_per_tick', 60))
        # Sync recoil tab widgets
        spray_labels = {"none": "不手动选（交给自动识别）", "m416": "M416", "akm": "AKM", "beryl762": "Beryl M762"}
        self.dd_spray.var.set(spray_labels.get(self.cfg.spray_pattern, spray_labels["none"]))
        self.sl_spray_blend.set(self.cfg.spray_blend)
        # Sync bottom bar toggles from profile data
        if hasattr(self, 'chk_audio_on'):
            self.chk_audio_on.set(data.get("audio", False))
        if hasattr(self, 'chk_aim_on'):
            self.chk_aim_on.set(data.get("aim", False))
        if hasattr(self, 'chk_recoil_on'):
            self.chk_recoil_on.set(data.get("recoil", True))
        if hasattr(self, 'chk_overlay'):
            self.chk_overlay.set(data.get("overlay", False))
        if hasattr(self, 'chk_preview'):
            self.chk_preview.set(data.get("preview", True))

    def _delete_profile(self):
        sel = self.profile_listbox.curselection()
        if not sel:
            return
        name = self.profile_listbox.get(sel[0])
        if messagebox.askyesno("确认删除", f"删除预设「{name}」？"):
            self.pm.delete(name)
            self._refresh_profile_list()

    # === Run ==================================================================

    def run(self):
        """Enter the tkinter main loop."""
        self.root.mainloop()


# --- Entry point ---------------------------------------------------------------

def launch_gui(cfg: Config | None = None):
    """Launch the control panel. Can be called from pipeline --gui."""
    panel = ControlPanel(cfg)
    panel.run()
    return panel


if __name__ == "__main__":
    launch_gui()