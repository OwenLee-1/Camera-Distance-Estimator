"""Central configuration for the stereo obstacle proximity monitor.

Defaults live in code; monitor_config.yaml overrides them for the ground
computer. CLI flags in main.py override both.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import yaml

ROOT = Path(__file__).resolve().parent
FFS_ROOT = ROOT / "Fast-FoundationStereo"
DEFAULT_CALIBRATION = ROOT / "calibration_data.npz"
DEFAULT_K_TXT = ROOT / "K.txt"
DEFAULT_MODEL = FFS_ROOT / "weights" / "23-36-37" / "model_best_bp2_serialize.pth"
DEFAULT_CONFIG_YAML = ROOT / "monitor_config.yaml"
DEMO_LEFT = FFS_ROOT / "demo_data" / "left.png"
DEMO_RIGHT = FFS_ROOT / "demo_data" / "right.png"
DEMO_K = FFS_ROOT / "demo_data" / "K.txt"

SourceSpec = Union[int, str]


@dataclass
class VideoConfig:
    """Video source and capture-worker settings."""

    left_source: SourceSpec = "rtsp://169.254.230.161:554/video"
    right_source: SourceSpec = "rtsp://169.254.199.113:554/video"
    # Bounded buffer keeps only the newest frames (prefer latest over backlog).
    buffer_size: int = 3
    reconnect_delay_s: float = 1.0
    # Drop frames older than this relative to wall clock at pairing time.
    max_frame_age_s: float = 0.5
    # Soft sync: max |arrival_left - arrival_right| for an acceptable pair.
    # Uses local arrival times for independent DJI wireless RTSP sources.
    max_pair_delta_s: float = 0.080
    open_timeout_ms: int = 8000
    read_timeout_ms: int = 5000
    # No new frame for this long → disconnected/stale.
    stale_timeout_s: float = 2.0
    # Same decoded content for this long → potentially frozen stream.
    freeze_timeout_s: float = 3.0
    # Independent RTSP PTS clocks must not be compared across cameras.
    allow_cross_stream_source_pts: bool = False
    # Optional OpenCV backend hint (e.g. cv2.CAP_FFMPEG). None = default.
    backend: Optional[int] = None


@dataclass
class ModelConfig:
    """Fast-FoundationStereo inference settings (matches NVIDIA run_demo.py)."""

    model_path: Path = DEFAULT_MODEL
    valid_iters: int = 8
    max_disp: int = 128
    # Resize scale applied before inference; intrinsics are scaled accordingly.
    scale: float = 0.5
    use_amp: bool = True
    remove_invisible: bool = True
    hierarchical: bool = False
    require_cuda: bool = True


@dataclass
class SgbmConfig:
    """OpenCV StereoSGBM CPU backend parameters."""

    min_disparity: int = 0
    num_disparities: int = 128
    block_size: int = 5
    P1: int = 8 * 5 * 5
    P2: int = 32 * 5 * 5
    disp12_max_diff: int = 1
    pre_filter_cap: int = 63
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 32
    mode: str = "SGBM_3WAY"


@dataclass
class CalibrationConfig:
    """Stereo calibration / rectification settings."""

    calibration_path: Path = DEFAULT_CALIBRATION
    k_txt_path: Path = DEFAULT_K_TXT
    board_cols: int = 9
    board_rows: int = 6
    square_mm: float = 25.0
    skip_rectify: bool = False


@dataclass
class ObstacleConfig:
    """Forward-facing obstacle proximity estimation (camera-axis Z)."""

    roi_norm: Tuple[float, float, float, float] = (0.25, 0.20, 0.75, 0.75)
    min_depth_m: float = 0.3
    max_depth_m: float = 40.0
    median_ksize: int = 5
    near_band_m: float = 2.0
    min_cluster_pixels: int = 250
    depth_percentile: float = 10.0
    temporal_window: int = 5
    caution_m: float = 15.0
    warning_m: float = 8.0
    exclude_rois_norm: Tuple[Tuple[float, float, float, float], ...] = ()


@dataclass
class DisplayConfig:
    """Ground Control Operator monitor interface."""

    window_title: str = "VFS Flight Operations / Stereo Obstacle Monitor"
    # Kept for backward compatibility with older OpenCV helper code.
    window_name: str = "VFS Flight Operations / Stereo Obstacle Monitor"
    show_right: bool = True
    show_depth: bool = False
    max_display_width: int = 1600
    depth_vis_max_m: float = 20.0
    history_seconds: float = 30.0
    ui_poll_ms: int = 50
    # When False, diagnostics stay collapsed until the operator expands them.
    show_debug_panel: bool = False
    # Longest edge (px) for frames sent to the UI (aspect preserved).
    preview_max_edge: int = 960


@dataclass
class LoggingConfig:
    """Flight-test measurement logging."""

    enabled: bool = True
    log_dir: Path = ROOT / "logs"
    csv_prefix: str = "flight_log"
    record_video: bool = False
    video_prefix: str = "flight_video"
    video_fps: float = 15.0


@dataclass
class AppConfig:
    """Top-level application configuration."""

    mode: str = "live"  # live | demo | file | synthetic
    backend: str = "sgbm"  # auto | nvidia | sgbm
    video: VideoConfig = field(default_factory=VideoConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sgbm: SgbmConfig = field(default_factory=SgbmConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    obstacle: ObstacleConfig = field(default_factory=ObstacleConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    target_process_hz: float = 12.0
    # OpenCV CPU threads for SGBM (4 is a good default on i5-12450H). 0 = leave default.
    opencv_num_threads: int = 4
    synthetic_obstacle_m: Optional[float] = None
    config_path: Optional[Path] = None

    def to_dict(self) -> dict:
        return asdict(self)


def parse_source(value: str) -> SourceSpec:
    """Parse CLI source as camera index or path/URL string."""
    text = value.strip()
    if text.isdecimal():
        return int(text)
    return text


def _coerce_value(template: Any, value: Any) -> Any:
    if is_dataclass(template) and isinstance(value, dict):
        return _merge_dataclass(template, value)
    if isinstance(template, Path):
        return Path(value)
    if isinstance(template, tuple) and isinstance(value, (list, tuple)):
        # Support exclude_rois_norm: [[x0,y0,x1,y1], ...]
        if template and isinstance(template[0], tuple) and value and isinstance(value[0], (list, tuple)):
            return tuple(tuple(item) for item in value)
        if not template and value and isinstance(value[0], (list, tuple)):
            return tuple(tuple(item) for item in value)
        return tuple(value)
    if isinstance(template, bool) and isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(template, int) and not isinstance(template, bool) and isinstance(value, (int, float, str)):
        return int(value)
    if isinstance(template, float) and isinstance(value, (int, float, str)):
        return float(value)
    if isinstance(template, str) and isinstance(value, (int, float)):
        return str(value)
    return value


def _merge_dataclass(instance: Any, data: Dict[str, Any]) -> Any:
    kwargs = {}
    for item in fields(instance):
        current = getattr(instance, item.name)
        if item.name not in data or data[item.name] is None:
            kwargs[item.name] = current
            continue
        kwargs[item.name] = _coerce_value(current, data[item.name])
    return type(instance)(**kwargs)


def load_app_config(path: Optional[Path] = None) -> AppConfig:
    """Load AppConfig from YAML (defaults if missing)."""
    cfg = AppConfig()
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_YAML
    cfg.config_path = config_path
    if not config_path.is_file():
        return cfg
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    return _merge_dataclass(cfg, raw)
