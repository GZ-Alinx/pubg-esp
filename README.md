# PUBG ESP

PUBG 视觉辅助工具：**AI 人物识别 + 声音方位箭头 + 压枪补偿 + 自动瞄准**。

纯外部 CV 方案——截屏推理，不读游戏内存。YOLO26n 预训练模型直接跑，无需微调。

## 功能一览

| 模块 | 说明 |
|------|------|
| AI 识别 | YOLO26n 检测画面中的人物，方框/骨骼线两种显示模式 |
| 声音方位 | 立体声左右声道差算方向，箭头指示枪声/脚步来源（含前后判定） |
| 辅助瞄准 | nearest/largest/lowest 三种锁定策略，EMA 平滑 + deadzone |
| 压枪补偿 | M416/AKM/Beryl762 预设弹道曲线 + 闭环漂移追踪混合 |
| 武器自动识别 | 切枪时通过射速指纹自动切换对应弹道曲线 |
| GUI 控制面板 | tkinter 深色主题，全中文标签，四个 tab 实时调参 |

## 系统要求

- **Windows 10/11**（实战目标）
- NVIDIA 显卡或纯 CPU 均可运行
- PUBG 设置为 **无边框窗口模式**（否则 overlay 被全屏盖住）

---

## 🚀 Windows 安装使用（推荐）

### 前提

Windows 10/11，已装 **Python 3.11+**（安装时勾选 "Add to PATH"）。

### 一键打包步骤

1. 从 [Releases](https://github.com/GZ-Alinx/aipubg/releases) 下载 `aipubg-v0.2.0-src.zip`，解压到任意文件夹
2. 把 `yolo26n.pt` 模型文件放到解压目录（和 build.bat 同级）
3. **双击 `build.bat`**——全自动完成：创建虚拟环境 → 安装依赖 → PyInstaller 打包
4. 打包完成后 `dist\` 目录下有 `AIPUBG.exe` + `yolo26n.pt`，两个文件放一起

> 模型下载：https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo26n.pt
> （或从 ultralytics 官方 repo 获取 yolo26n.pt）

### 使用步骤

1. **双击 `AIPUBG.exe`**——首次启动会解压临时文件，等 10～20 秒
2. GUI 控制面板打开后，四个 tab 分别调参数：
   - **检测识别**：模型、灵敏度、显示样式（方框/骨骼/隐藏）
   - **声音方位**：触发灵敏度、枪声门槛、箭头校准
   - **辅助瞄准**：锁定方式、鼠标速度标定、吸力控制、准星样式
   - **压枪/弹道**：枪型选择、开火检测方式、自动识别开关
3. 右侧面板实时显示帧率、目标数、当前武器等状态
4. 底部点 **Start** 开始运行，**Stop** 停止

### 命令行模式（高级用户）

exe 也支持命令行参数：

```cmd
AIPUBG.exe --source screen --audio --aim --recoil --overlay
AIPUBG.exe --source screen --preview          # 带预览窗口调试
AIPUBG.exe --trigger-key left --spray m416    # 指定扳机键+枪型
```

---

## 🔧 从源码运行（开发/打包）

### 环境准备

```bash
# Python 3.11+ (推荐用 uv)
git clone https://github.com/GZ-Alinx/aipubg.git
cd aipubg

# 创建虚拟环境 + 安装依赖
uv venv --python 3.11 && uv sync
# 或传统方式：
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
```

### macOS 额外依赖（开发调试用）

```bash
pip install pyobjc-core>=10.0 pyobjc-framework-Cocoa>=10.0
```

### Windows 额外依赖

```bash
pip install dxcam    # 高速屏幕捕获（没有会 fallback 到 mss，慢一些）
```

### 运行测试

```bash
python scripts/test_audio.py       # 声音方位冒烟测试
python scripts/test_detect.py      # YOLO 检测测试
python scripts/test_aim.py         # 瞄准逻辑断言
python scripts/test_recoil.py      # 压枪合成帧测试
python scripts/test_pipeline.py    # 完整管线 headless 测试
```

### 实时运行

```bash
# GUI 模式
aipubg --gui

# 命令行全功能
aipubg --source screen --audio --aim --recoil --overlay

# 离线视频回放
aipubg --source video --video clip.mp4 --audio --preview
```

---

## 📦 打包 Windows EXE

### 方法一：一键打包脚本 build.bat（推荐）

下载源码包解压后，**双击 `build.bat`** 即可全自动完成：

1. 检查 Python 环境
2. 创建虚拟环境 `.venv_build/`
3. 安装全部依赖 + PyInstaller（清华镜像源加速）
4. 执行打包，模型文件自动复制到 dist/

产出在 `dist\AIPUBG.exe` + `dist\yolo26n.pt`。

> **前提：** Windows 上已装 Python 3.11+（勾选 Add to PATH）

### 方法二：GitHub Actions 自动构建

Push 一个 `v*` tag，Actions 自动在 Windows runner 上构建并上传到 Release：

```bash
git tag v0.2.0
git push origin main --tags
```

或者去 GitHub → Actions → "Build Windows EXE" → Run workflow 手动触发。

### 方法三：手动打包

```cmd
python -m venv .venv_build
.venv_build\Scripts\activate
pip install -e ".[windows]" pyinstaller
python build_windows.py
```

---

## ⚙️ 标定指南（实战前必读）

### 1. 音频设备索引

找到 WASAPI loopback 设备的编号：

```cmd
python -c "import sounddevice; print(sounddevice.query_devices())"
```

找类似 `... (WASAPI Loopback)` 的设备，记下它的 index 数字。GUI 里或命令行传 `--audio-device <idx>`。

没有 loopback 设备的话，装 VoiceMeeter 或用 Windows 自带的「立体声混音」录制设备也行。

### 2. 鼠标灵敏度标定 (sens_x / sens_y)

1. 游戏内开 Raw Input
2. 用脚本或工具移动鼠标固定 counts（比如 500）
3. 截屏量准星像素位移了多少 px
4. `sens = 像素位移 / counts`，横纵分别标

GUI「辅助瞄准」tab → 鼠标速度标定里填入。

### 3. 倍镜补偿系数 (scope_zoom)

| 倍镜 | 近似值 |
|------|--------|
| 腰射/红点 | 1.0 |
| 2x | 1.6 |
| 4x | 3.5 |
| 8x | 7.0 |

实战微调，GUI「辅助瞄准」tab → 开镜补偿系数。

### 4. 窗口模式

PUBG 设置 → 显示 → **无边框窗口**。独占全屏会盖住 overlay 层。

---

## 📁 项目结构

```
src/aipubg/
├── __main__.py        # exe 入口（frozen 时启动 GUI）
├── config.py          # 全部可调参数 dataclass
├── detector.py        # YOLO26 封装 + 质心追踪
├── audio_bearing.py   # 声道差方位 + onset gate + 事件环
├── aim.py             # 目标选择 + 像素→鼠标 counts + SendInput
├── recoil.py          # 弹道曲线压枪 + 闭环漂移
├── weapon_detect.py   # 射速指纹自动识别枪型
├── overlay.py         # cv2 绘制 + macOS/Windows 透明窗口
├── pipeline.py        # argparse 主循环 + FiringDetector
└── gui.py             # tkinter GUI 控制面板

capture/
├── base.py            # dxcam / mss / image / video 帧源
└── video.py           # cv2 回放 + ffmpeg 音轨解码

scripts/               # 离线测试脚本
build_windows.py       # PyInstaller 打包脚本
.github/workflows/     # CI 自动构建 Windows exe
```

---

## 技术细节

### 检测管线

截屏 → YOLO26n（COCO class 0 = person）→ 质心追踪分配 tid → Detection[] 喂给瞄准/压枪/overlay。YOLO26 端到端免 NMS，CPU ~5ms / GPU <1ms per frame。

### 声音方位

- **左右方向**：`pan = (L - R) / (L + R)` → bearing `-90°(左)..+90°(右)`
- **触发检测**：HF-diff onset gate（一阶差分能量 vs EMA），过滤环境底噪
- **枪声/脚步分类**：50ms 窗 raw energy，枪声持续高能量、脚步快速衰减
- **前后判定**：onset 块 HF 总能量——正面 HRTF pinna notch 弱，背面强

### 压枪

三通道判断开火状态（OR）：① GetAsyncKeyState 真按键 → ② 音频枪声事件环 → ③ 中心亮度突变。firing=true 时按 spray pattern 曲线 + 闭环漂移加权输出 pull px。

### 瞄准

目标选择 → 框顶向下 35%（胸头部）为瞄准点 → 屏幕中心到瞄准点的像素差 ÷ 灵敏度 = 鼠标 counts → EMA 平滑 + deadzone 12px + clamp 60/tick → SendInput 注入。

---

## License

Private — GZ-Alinx/aipubg