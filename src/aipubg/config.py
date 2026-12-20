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
    overlay_style: str = "box"          # "box" | "skeleton" | "corner" | "hidden"
    crosshair_style: str = "cross"      # "cross" | "box" | "dot" — center reticle
    box_color: tuple[int, int, int] = (0, 230, 120)
    skeleton_color: tuple[int, int, int] = (0, 230, 120)  # bone line color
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
    gunshot_strength_back: float = 0.6 # multiplier on gunshot_strength when the onset
                                      # block is classified as "behind": the pinna notch
                                      # costs a rear source ~2.7x HF energy (probe fb26:
                                      # back g=1.0 reads s=0.148 vs front 0.393), so the
                                      # threshold drops to 0.102 and loud rear gunshots
                                      # keep their kind while front footsteps (<=0.083)
                                      # stay safely below it.
    smoothing_alpha: float = 0.35      # EMA alpha for bearing angle

    # --- front/back (HRTF spectral cue, v2) -------------------------------
    # Pure stereo pan carries no elevation/front-back information; the pinna
    # notch does. Measured on synthesized HRTF cues (probe fb8..fb29): HF L/R
    # ratio is set by pan alone and says nothing about front/back — what differs
    # is the *absolute* HF energy of the onset block. Front sources read
    # 1.2e-2 .. 4.8e-1 (footstep g=0.25 up to gunshot g=1.0); rear sources top
    # out at 1.5e-3 even for a full-power gunshot, because the pinna notch eats
    # most of the HF before it reaches the ear. A bed-only track tops around
    # 9e-5. `back_hf_min` sits in the empty band between them (geometric mid
    # ~4.3e-3); anything below is classified as behind the player.
    back_hf_min: float = 0.002         # onset-block HF energy under this => "behind"

    # --- bearing calibration (see scripts/test_scenarios.py) -----------------
    # Constant-power pan is monotonic and near-linear on the -90..+90 axis;
    # measured raw readings are slightly *expanded* at hard pans (-60deg true
    # reads ~-78deg), not compressed. `pan_gain` is a linear scale on the raw
    # angle, `pan_offset_deg` trims residual bias — both default to identity so
    # the analyzer stays honest until calibrated against real game audio.
    pan_gain: float = 1.0
    pan_offset_deg: float = 0.0

    # --- aim assist ---------------------------------------------------------
    aim_strategy: str = "nearest"      # nearest | largest | lowest
    sens_x: float = 1.0                # horizontal sensitivity calibration
    sens_y: float = 1.0                # vertical sensitivity calibration
    scope_zoom: float = 1.0            # scope zoom compensation factor
    aim_point_ratio: float = 0.35      # fraction down from box top (chest/head)
    aim_smoothing_alpha: float = 0.45  # EMA on mouse counts (lower=smoother)
    deadzone_px: float = 12.0          # ignore deltas smaller than this
    max_counts_per_tick: float = 60.0  # clamp to avoid huge flicks

    # --- recoil spray patterns (v2) -----------------------------------------
    # Open-loop per-weapon pull curves blended with the closed-loop drift
    # tracker in recoil.py. `spray_pattern` selects a preset; "none" keeps v1
    # behaviour (closed loop only). Units: px/tick at 60fps, index = shot no.
    spray_pattern: str = "none"        # none | m416 | akm | beryl762
    spray_blend: float = 0.5           # weight of the open-loop curve (0..1)