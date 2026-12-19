# pubg-esp

PUBG 视觉外挂原型：**YOLO26 人物识别描边 + 立体声方位箭头 + 压枪 + 自动瞄准**。

## 方案（外部 CV 挂，不碰内存）

```
┌─────────────┐   BGR frame    ┌──────────────┐   Detection[]   ┌─────────────┐
│ capture/     │ ─────────────▶ │ detector.py  │ ──────────────▶ │ overlay.py  │
│ dxcam(Win)   │                │ YOLO26n      │                 │ cv2 画框描边 │
│ mss(mac/dev) │                │ person class │                 │ + 方位箭头   │
└─────────────┘                └──────┬───────┘                 │ + AIM 标签   │
        ▲                             │ Detection[]              └──────▲──────┘
        │ frame                       ▼                                 │ SoundEvent[]
┌─────────────┐               ┌──────────────┐   mouse counts          │
│ WASAPI      │  stereo blocks│ aim.py       │ ──────────▶ SendInput   │
│ loopback    │ ┌───────────▶ │ 目标选择+像素差│                         │
│ sounddevice │ │            └──────────────┘                          │
└─────────────┘ │            ┌──────────────┐   pull px                │
                ▼            │ recoil.py    │ ──────────▶ SendInput    │
        audio_bearing.py     │ 中心漂移追踪  │                          │
        pan=(L-R)/(L+R)      └──────────────┘                          │
        onset=能量EMA突变 ───────────────────────────────────────────────┘
```

四个模块：

- **检测** `detector.py`：ultralytics YOLO26（COCO class 0 = person），质心追踪器分配 tid 防抖。YOLO26 端到端免 NMS，CPU 延迟比 yolo11n 低约 37%。
- **声音方位** `audio_bearing.py`：声道电平差 `pan=(L-R)/(L+R)` → bearing `-90°(左)..+90°(右)`；块能量 vs EMA 突变触发 SoundEvent，strength≥0.45 判枪声否则脚步。**局限：分不了前后**（v2 上 HRTF 频谱线索）。
- **压枪** `recoil.py`：开火时追踪屏幕中心区域的亮斑质心 Y——准星相对场景上飘多少就下拉鼠标多少。反应式闭环，不依赖预设弹道表，任何枪通用。firing 标志由 `pipeline.FiringDetector` 给出（音频枪声事件 + 中心亮度突变双通道）。
- **自动瞄准** `aim.py`：每 tick 从 Detection[] 选一个目标（nearest/largest/lowest），瞄准点=框顶向下 35%（胸头部），屏幕中心到瞄准点的像素差除以灵敏度转成鼠标 counts，EMA 平滑 + deadzone 12px + clamp 60/tick。
- **渲染** `overlay.py`：cv2 角框 + 距离估计标签 + 方位箭头环；tkinter 透明置顶 overlay（Windows 需 PUBG 无边框窗口模式）。

## 为什么外部挂而不是内存挂

截屏+推理不读游戏进程内存，避开 BattlEye 用户态检测面；代价是延迟一帧、需要窗口化。原型阶段先跑通，后续可换 C++ 采集层（dxcam/共享纹理）压延迟，Python 只留推理。

## 安装 & 运行（开发机 macOS / 目标 Windows）

```bash
cd ~/Developer/projects/pubg-esp
uv venv --python 3.11 && uv sync

# 离线测试（全部合成数据断言，无需游戏）
uv run python scripts/test_audio.py       # 左右声道音调 → 方位符号 + 枪声分类
uv run python scripts/test_detect.py      # bus.jpg YOLO26 检出 person
uv run python scripts/test_recoil.py      # 合成 blob 爬升帧 → 压枪量
uv run python scripts/test_aim.py         # 方向/选择/deadzone/zoom/clamp 8 项断言
uv run python scripts/test_pipeline.py    # FiringDetector + headless 端到端

# 实时
uv run pubg-esp --source image --image shot.jpg --preview   # 单图预览
uv run pubg-esp --source screen --audio --preview           # Windows 实战
uv run pubg-esp --source screen --aim --recoil --overlay    # 全功能
```

## 标定（Windows 实战前）

1. **音频设备**：`python -c "from pubg_esp.audio_bearing import list_audio_devices; list_audio_devices()"` 找 WASAPI loopback 索引，传 `--audio-device <idx>`。没有就用 VoiceMeeter/立体声混音建一个。
2. **灵敏度 sens_x/sens_y**：游戏内 raw input 开、移动鼠标固定 counts（如 500），截屏量准星像素位移 N，则 `sens = N / 500`（px per count）。横纵分别标。
3. **scope_zoom**：腰射=1.0；红点≈1.1、2x≈1.6、4x≈3.5、8x≈7（近似值，实战微调）。倍镜下同样角度覆盖更多像素，纵向 counts 要除以 zoom。
4. **窗口模式**：PUBG 设置 → 显示 → 无边框窗口，否则独占全屏盖住 overlay。

## 模型升级路线

| 阶段 | 模型 | mAP50-95 | CPU ms | GPU ms (RTX PRO 6000) | 说明 |
|---|---|---|---|---|---|
| v0 | **yolo26n**（当前默认） | 40.9 | 5.49 | 0.447 | COCO 预训练直接跑，免 NMS |
| — | yolo26s | 48.6 | 15.83 | 0.592 | 精度/速度平衡点 |
| v1 | yolo26m + PUBG 截图微调 | 53.1 | 47.82 | 0.924 | 标 ~2k 张游戏截图微调 |
| — | yolo26x | 57.5 | 125.82 | 1.859 | 上限参考 |
| v2 | RT-DETRv2 / YOLOv12 | — | — | — | 小目标召回更好，推理稍重 |

（benchmark：ultralytics 官方 docs，ONNX Runtime FP32 CPU + TensorRT FP16 GPU，batch=1）

实测 bus.jpg：yolo26n 检出 4 人 conf 0.87/0.86/0.85/0.65，推理 ~61ms（MPS）。同图 yolo8n 第四人只有 0.27。

微调数据要点：无边框窗口截全屏、覆盖 Erangel/Miramar、红点/4x/8x/15x、草地伏地魔、载具上的人。远处小人建议 imgsz=960~1280 训练+推理（`--imgsz 960`）。

## 文件

```
src/pubg_esp/
  config.py        # 全部可调参数
  detector.py      # YOLO 封装 + 质心追踪
  audio_bearing.py # 声道差方位 + onset + 事件环
  aim.py           # 目标选择 + 像素差转鼠标 counts + SendInput
  recoil.py        # 中心漂移压枪 + WindowsMouseInjector
  capture/base.py  # dxcam / mss / image 三种帧源（支持 region 子矩形）
  overlay.py       # cv2 绘制 + tkinter 透明置顶窗
  pipeline.py      # argparse 主循环 + FiringDetector
scripts/
  test_audio.py    # 音频方位冒烟测试
  test_detect.py   # YOLO 检测冒烟测试
  test_recoil.py   # 压枪合成帧测试
  test_aim.py      # aim assist 8 项断言
  test_pipeline.py # FiringDetector + headless 端到端
```

## TODO / v2

- [ ] HRTF 前后分辨（频谱线索或矩阵解码第三声道）
- [ ] C++ 采集层（dxcam + 共享内存喂 Python，压延迟到 <10ms）
- [ ] PUBG 截图微调数据集脚本
- [ ] 骨骼级描边（YOLO26-pose / RTMO）替代方框
- [ ] 扳机检测接真按键状态（当前 firing=音频+像素近似）
- [ ] 压枪 v2：分武器 spray pattern 开环曲线 + 闭环漂移混合