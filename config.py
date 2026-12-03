"""Central configuration for the stereo obstacle proximity monitor.

All tunable runtime parameters live here so flight-test settings can be
changed without editing algorithm code. CLI flags in main.py override these
defaults when provided.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Tuple, Union


ROOT = Path(__file__).resolve().parent
FFS_ROOT = ROOT / "Fast-FoundationStereo"
DEFAULT_CALIBRATION = ROOT / "calibration_data.npz"
DEFAULT_K_TXT = ROOT / "K.txt"
DEFAULT_MODEL = (
    FFS_ROOT / "weights" / "23-36-37" / "model_best_bp2_serialize.pth"
)
DEMO_LEFT = FFS_ROOT / "demo_data" / "left.png"
DEMO_RIGHT = FFS_ROOT / "demo_data" / "right.png"
DEMO_K = FFS_ROOT / "demo_data" / "K.txt"


SourceSpec = Union[int, str]


@dataclass
class VideoConfig:
    """Video source and capture-worker settings."""

    left_source: SourceSpec = 0
    right_source: SourceSpec = 1
    # Bounded buffer keeps only the newest frames (prefer latest over backlog).
    buffer_size: int = 2
    reconnect_delay_s: float = 1.0
    # Drop frames older than this relative to wall clock at pairing time.
    max_frame_age_s: float = 0.5
    # Soft sync: max |t_left - t_right| for an acceptable pair.
    # NOTE: these are computer-arrival / OpenCV source timestamps, NOT
    # guaranteed hardware capture times for independent DJI wireless links.
    max_pair_delta_s: float = 0.080
    read_timeout_s: float = 2.0
    # Optional OpenCV backend hint (e.g. cv2.CAP_FFMPEG). None = default.
    backend: Optional[int] = None


@dataclass
class ModelConfig:
    """Fast-FoundationStereo inference settings (matches NVIDIA run_demo.py)."""

    model_path: Path = DEFAULT_MODEL
    valid_iters: int = 8
    max_disp: int = 192
    # Resize scale applied before inference; intrinsics are scaled accordingly.
    scale: float = 1.0
    use_amp: bool = True
    remove_invisible: bool = True
    # Hierarchical inference (NVIDIA run_hierachical). Off by default.
    hierarchical: bool = False
    # Require CUDA for real inference. Fake/synthetic modes can bypass this.
    require_cuda: bool = True


@dataclass
class SgbmConfig:
    """OpenCV StereoSGBM CPU backend parameters.

    OpenCV returns fixed-point disparity (value / 16 = pixels). Invalid samples
    are filtered before depth conversion. Tune these for the target CPU laptop
    (latency vs. density); physical accuracy still requires measured validation.
    """

    min_disparity: int = 0
    # Must be divisible by 16 (OpenCV requirement).
    num_disparities: int = 128
    block_size: int = 5  # odd, >= 3
    # Smoothness penalties; defaults follow common OpenCV guidance (8*bs^2, 32*bs^2).
    P1: int = 8 * 5 * 5
    P2: int = 32 * 5 * 5
    disp12_max_diff: int = 1
    pre_filter_cap: int = 63
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 32
    # One of: SGBM, HH, SGBM_3WAY, HH4 (see cv2.STEREO_SGBM_MODE_*).
    mode: str = "SGBM_3WAY"


@dataclass
class CalibrationConfig:
    """Stereo calibration / rectification settings."""

    calibration_path: Path = DEFAULT_CALIBRATION
    k_txt_path: Path = DEFAULT_K_TXT
    # Checkerboard used by calibration_setup.py (internal corners).
    board_cols: int = 9
    board_rows: int = 6
    square_mm: float = 25.0
    # If True, skip remapping (e.g. already-rectified demo / file pairs).
    skip_rectify: bool = False


@dataclass
class ObstacleConfig:
    """Forward-facing obstacle proximity estimation.

    Distances reported by the estimator are camera-axis forward depth Z
    (metric depth from disparity), NOT Euclidean 3D range and NOT an
    aircraft-body distance unless the stereo rig coincides with that frame.
    """

    # ROI as fractions of image width/height: (x0, y0, x1, y1) in [0, 1].
    roi_norm: Tuple[float, float, float, float] = (0.25, 0.20, 0.75, 0.75)
    min_depth_m: float = 0.3
    max_depth_m: float = 40.0
    # Spatial median filter kernel (odd). 1 disables.
    median_ksize: int = 5
    # Connected-component clustering of "near" pixels within ROI.
    near_band_m: float = 2.0  # cluster pixels within this of the local near depth
    min_cluster_pixels: int = 250
    depth_percentile: float = 10.0  # robust near depth within best cluster
    # Temporal consistency: median over last N valid measurements.
    temporal_window: int = 5
    # Warning thresholds (meters, camera-axis Z).
    caution_m: float = 15.0
    warning_m: float = 8.0
    # Optional aircraft self-mask as normalized ROI list (excluded from analysis).
    exclude_rois_norm: Tuple[Tuple[float, float, float, float], ...] = ()


@dataclass
class DisplayConfig:
    """Ground Control Operator OpenCV interface."""

    window_name: str = "Stereo Obstacle Monitor"
    show_right: bool = False
    show_depth: bool = True
    max_display_width: int = 1600
    depth_vis_max_m: float = 20.0


@dataclass
class LoggingConfig:
    """Flight-test measurement logging."""

    enabled: bool = True
    log_dir: Path = ROOT / "logs"
    csv_prefix: str = "flight_log"
    # Optional annotated video (left + overlays). Disabled by default.
    record_video: bool = False
    video_prefix: str = "flight_video"
    video_fps: float = 15.0


@dataclass
class AppConfig:
    """Top-level application configuration."""

    mode: str = "live"  # live | demo | file | synthetic
    # Stereo depth backend: auto | nvidia | sgbm
    # auto → NVIDIA Fast-FoundationStereo when CUDA + weights exist, else SGBM.
    backend: str = "auto"
    video: VideoConfig = field(default_factory=VideoConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sgbm: SgbmConfig = field(default_factory=SgbmConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    obstacle: ObstacleConfig = field(default_factory=ObstacleConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    target_process_hz: float = 15.0
    # Development: inject synthetic depth instead of running the network.
    synthetic_obstacle_m: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


def parse_source(value: str) -> SourceSpec:
    """Parse CLI source as camera index or path/URL string."""
    text = value.strip()
    if text.isdecimal():
        return int(text)
    return text
