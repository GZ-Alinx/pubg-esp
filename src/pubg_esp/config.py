"""Central configuration for the ESP pipeline."""

from dataclasses import dataclass


@dataclass
class Config:
    # --- detection ---
    model: str = "yolo26n.pt"          # YOLO26 (ultralytics 8.4+), or fine-tuned best.pt
    conf: float = 0.25                 # confidence threshold
    iou: float = 0.45                  # NMS IoU
    imgsz: int = 640                   # inference size (raise to 960/1280 for long range)
    device: str | None = None          # None=auto (cuda/mps/cpu), or "mps"/"cpu"/"0"
    person_class_ids: tuple[int, ...] = (0,)  # COCO class 0 = person

    # --- capture / loop ---
    detect_every_n_frames: int = 2     # run YOLO every N captured frames
    track_smoothing: float = 0.5       # EMA alpha for box jitter smoothing (per-target id)

    # --- overlay drawing (BGR) ---
    box_color: tuple[int, int, int] = (0, 230, 120)
    outline_thickness: int = 2
    corner_len_ratio: float = 0.18     # ESP-style corner accent length vs box size
    arrow_color: tuple[int, int, int] = (70, 90, 255)
    gunshot_color: tuple[int, int, int] = (60, 60, 255)
    footstep_color: tuple[int, int, int] = (70, 210, 255)
    arrow_len: int = 90                # px, radius of the bearing indicator ring
    event_ttl_s: float = 1.2           # how long a sound arrow stays on screen
    show_bearing_label: bool = True    # draw "L72" / "R48" next to each arrow tip

    # --- audio bearing ---
    sample_rate: int = 48000
    window_ms: int = 20                # onset-gate block size (HF-diff energy)
    kind_window_ms: int = 50           # raw-energy window for gunshot/footstep split
    onset_ratio: float = 3.0           # HF energy vs running EMA => onset trigger
    min_energy_floor: float = 0.0012   # absolute onset floor (quiet footsteps)
    min_strength: float = 0.001        # ignore near-silence onsets
    gunshot_strength: float = 0.17     # sqrt(stereo raw energy) over kind window;
                                      # gunshot gain>=0.5 reads ~0.20+, footsteps <=0.14
    smoothing_alpha: float = 0.35      # EMA alpha for bearing angle

    # --- bearing calibration (see scripts/test_scenarios.py) -----------------
    # Constant-power pan is monotonic and near-linear on the -90..+90 axis;
    # measured raw readings are slightly *expanded* at hard pans (-60deg true
    # reads ~-78deg), not compressed. `pan_gain` is a linear scale on the raw
    # angle, `pan_offset_deg` trims residual bias — both default to identity so
    # the analyzer stays honest until calibrated against real game audio.
    pan_gain: float = 1.0
    pan_offset_deg: float = 0.0