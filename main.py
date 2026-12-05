"""Real-time stereo vision obstacle proximity monitoring.

Ground-based flight-test validation tool. Does not control the aircraft.

Modes
-----
live       : left/right video sources (USB, file, or network URL)
demo       : NVIDIA sample stereo pair + K.txt
file       : prerecorded left/right videos or images
synthetic  : pipeline test with synthetic depth (no stereo matcher)

Backends (--backend)
--------------------
auto       : NVIDIA Fast-FoundationStereo when CUDA + weights exist, else SGBM
nvidia     : Fast-FoundationStereo (CUDA + weights required)
sgbm       : OpenCV StereoSGBM on CPU (no PyTorch / CUDA / weights)
"""

from __future__ import annotations

import argparse
import queue
import signal
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from calibration import (
    TEST_ONLY_LABEL,
    k_txt_test_label,
    load_calibration,
    load_k_txt,
    rectify_frames,
    scale_intrinsics,
    synthetic_test_label,
    valid_rectified_mask,
)
from config import (
    DEMO_K,
    DEMO_LEFT,
    DEMO_RIGHT,
    DEFAULT_CONFIG_YAML,
    AppConfig,
    load_app_config,
    parse_source,
)
from data_logger import FlightLogger
from display import GcoMonitorApp, HistorySample, MonitorSnapshot, compose_monitor_frame
from distance_calc import (
    analyze_frame,
    cuda_available,
    initialize_model,
    make_synthetic_depth,
    resize_stereo_pair,
)
from frame_sync import connection_summary, get_synchronized_pair
from functions import configure_opencv_threads, downscale_for_preview, ema
from obstacle import ObstacleEstimator, ObstacleMeasurement, WarningState
from stereo_sgbm import (
    analyze_frame_sgbm,
    create_sgbm_matcher,
    resolve_backend,
)
from video_input import FramePacket, StereoCapture


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stereo obstacle proximity monitor (flight-test GCO tool)"
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"YAML config path (default: {DEFAULT_CONFIG_YAML.name})",
    )
    p.add_argument(
        "--mode",
        choices=("live", "demo", "file", "synthetic"),
        default=None,
        help="Operating mode",
    )
    p.add_argument(
        "--backend",
        choices=("auto", "nvidia", "sgbm"),
        default=None,
        help=(
            "Depth backend: auto (NVIDIA if CUDA+weights else SGBM), "
            "nvidia (Fast-FoundationStereo), or sgbm (OpenCV CPU StereoSGBM)"
        ),
    )
    p.add_argument("--left", type=parse_source, default=None, help="Left source")
    p.add_argument("--right", type=parse_source, default=None, help="Right source")
    p.add_argument("--calibration", type=Path, default=None)
    p.add_argument("--k-txt", type=Path, default=None)
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--valid-iters", type=int, default=None)
    p.add_argument("--max-disp", type=int, default=None)
    p.add_argument("--scale", type=float, default=None)
    p.add_argument("--max-pair-delta-ms", type=float, default=None)
    p.add_argument("--max-frame-age-ms", type=float, default=None)
    p.add_argument("--caution-m", type=float, default=None)
    p.add_argument("--warning-m", type=float, default=None)
    p.add_argument("--show-right", action="store_true")
    p.add_argument("--record-video", action="store_true")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--skip-rectify", action="store_true")
    p.add_argument(
        "--require-real-calibration",
        action="store_true",
        help="Exit if calibration is missing or marked TEST ONLY / synthetic",
    )
    p.add_argument(
        "--synthetic-distance",
        type=float,
        default=None,
        help="Synthetic obstacle distance (meters) for --mode synthetic",
    )
    p.add_argument("--once", action="store_true", help="Process one pair and exit")
    p.add_argument("--no-display", action="store_true", help="Headless (no GUI window)")
    return p


def apply_cli_overrides(cfg: AppConfig, args: argparse.Namespace) -> AppConfig:
    if args.mode is not None:
        cfg.mode = args.mode
    if args.backend is not None:
        cfg.backend = args.backend
    if args.left is not None:
        cfg.video.left_source = args.left
    if args.right is not None:
        cfg.video.right_source = args.right
    if args.calibration is not None:
        cfg.calibration.calibration_path = args.calibration
    if args.k_txt is not None:
        cfg.calibration.k_txt_path = args.k_txt
    if args.model is not None:
        cfg.model.model_path = args.model
    if args.valid_iters is not None:
        cfg.model.valid_iters = args.valid_iters
    if args.max_disp is not None:
        cfg.model.max_disp = args.max_disp
        num = int(args.max_disp)
        if num % 16 != 0:
            num = max(16, int(round(num / 16.0)) * 16)
        cfg.sgbm.num_disparities = num
    if args.scale is not None:
        cfg.model.scale = args.scale
    if args.max_pair_delta_ms is not None:
        cfg.video.max_pair_delta_s = args.max_pair_delta_ms / 1000.0
    if args.max_frame_age_ms is not None:
        cfg.video.max_frame_age_s = args.max_frame_age_ms / 1000.0
    if args.caution_m is not None:
        cfg.obstacle.caution_m = args.caution_m
    if args.warning_m is not None:
        cfg.obstacle.warning_m = args.warning_m
    if args.show_right:
        cfg.display.show_right = True
    if args.record_video:
        cfg.logging.record_video = True
    if args.no_log:
        cfg.logging.enabled = False
    if args.skip_rectify:
        cfg.calibration.skip_rectify = True
    if args.synthetic_distance is not None:
        cfg.synthetic_obstacle_m = args.synthetic_distance
    elif cfg.synthetic_obstacle_m is None:
        cfg.synthetic_obstacle_m = 6.0
    cfg.display.window_name = cfg.display.window_title
    return cfg


def active_test_notice(cfg: AppConfig, calibration) -> Optional[str]:
    """Label measurements when the loaded geometry is the synthetic placeholder."""
    notice = synthetic_test_label(calibration)
    if notice:
        return notice
    return k_txt_test_label(cfg.calibration.k_txt_path)


def calibration_type_label(cfg: AppConfig, calibration, test_notice: Optional[str]) -> str:
    if test_notice:
        return "synthetic_test"
    if cfg.mode in {"demo", "synthetic"}:
        return cfg.mode
    if calibration is not None:
        return "physical"
    if cfg.calibration.k_txt_path.exists():
        return "k_txt_only"
    return "none"


def label_test_measurement(measurement: ObstacleMeasurement, notice: Optional[str]):
    """Attach the uncalibrated warning to a depth measurement and its log row."""
    if notice and notice not in measurement.reason:
        measurement.reason = f"{notice} | {measurement.reason}"
    return measurement


def invalidate_stale(measurement: ObstacleMeasurement, reason: str) -> ObstacleMeasurement:
    """Never present a previous distance as currently valid."""
    return ObstacleMeasurement(
        distance_m=None,
        image_xy=None,
        valid=False,
        warning_state=WarningState.GRAY,
        reason=reason,
        cluster_size=0,
        raw_distance_m=None,
    )


def prepare_geometry(cfg: AppConfig):
    """Load calibration maps and/or K + baseline for the selected mode."""
    if cfg.mode == "synthetic":
        cfg.calibration.skip_rectify = True
        if cfg.calibration.k_txt_path.exists():
            return None, *load_k_txt(cfg.calibration.k_txt_path)
        k = np.array(
            [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return None, k, 0.063

    if cfg.mode == "demo":
        cfg.calibration.skip_rectify = True
        k_path = cfg.calibration.k_txt_path
        if not k_path.exists():
            k_path = DEMO_K
        k, baseline = load_k_txt(k_path)
        return None, k, baseline

    if cfg.calibration.skip_rectify:
        k, baseline = load_k_txt(cfg.calibration.k_txt_path)
        return None, k, baseline

    if cfg.calibration.calibration_path.exists():
        calibration = load_calibration(cfg.calibration.calibration_path)
        return calibration, calibration["K_rect"], float(calibration["baseline"])

    if cfg.calibration.k_txt_path.exists():
        print(
            "WARNING: calibration_data.npz missing; using K.txt with skip_rectify. "
            "Do not use this for flight-test conclusions."
        )
        cfg.calibration.skip_rectify = True
        k, baseline = load_k_txt(cfg.calibration.k_txt_path)
        return None, k, baseline

    raise FileNotFoundError(
        "No calibration_data.npz or K.txt found. Run calibration_setup.py "
        "or pass --k-txt / use --mode demo|synthetic."
    )


def enforce_real_calibration(cfg: AppConfig, calibration, test_notice: Optional[str]) -> None:
    if test_notice:
        raise SystemExit(
            f"Refusing to start: {TEST_ONLY_LABEL}. "
            "Run calibration_setup.py and use Launch_Monitor.bat / real calibration files."
        )
    if not cfg.calibration.calibration_path.exists():
        raise SystemExit(
            f"Refusing to start: missing real calibration at {cfg.calibration.calibration_path}"
        )
    if calibration is None:
        raise SystemExit("Refusing to start: real calibration_data.npz is required")


def _load_image_pair(left_path: Path, right_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    left = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
    right = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
    if left is None or right is None:
        raise FileNotFoundError(f"Could not read images: {left_path}, {right_path}")
    if left.shape != right.shape:
        raise ValueError(f"Image shapes differ: {left.shape} vs {right.shape}")
    return left, right


def _packet_from_image(frame: np.ndarray, name: str) -> FramePacket:
    now = time.monotonic()
    return FramePacket(
        frame=frame,
        arrival_monotonic=now,
        source_timestamp_s=None,
        frame_id=1,
        source_name=name,
        has_source_timestamp=False,
    )


def _apply_mask(depth: np.ndarray, valid_mask, scale: float) -> np.ndarray:
    if valid_mask is None:
        return depth
    depth = depth.copy()
    if abs(scale - 1.0) < 1e-9:
        depth[~valid_mask] = np.nan
        return depth
    h, w = depth.shape
    mask_s = cv2.resize(
        valid_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    depth[~mask_s] = np.nan
    return depth


def process_stereo(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    cfg: AppConfig,
    calibration,
    k_full: np.ndarray,
    baseline: float,
    model,
    estimator: ObstacleEstimator,
    *,
    active_backend: str = "synthetic",
    sgbm_matcher=None,
):
    """Rectify (optional), run depth, estimate obstacle proximity."""
    if calibration is not None and not cfg.calibration.skip_rectify:
        left_r, right_r = rectify_frames(left_bgr, right_bgr, calibration)
        valid_mask = valid_rectified_mask(left_r.shape[:2], calibration)
    else:
        left_r, right_r = left_bgr, right_bgr
        valid_mask = None

    scale = float(cfg.model.scale)
    k_scaled = scale_intrinsics(k_full, scale)
    inference_ms = 0.0

    if active_backend == "synthetic" or (model is None and sgbm_matcher is None):
        left_s, _ = resize_stereo_pair(left_r, right_r, scale)
        h, w = left_s.shape[:2]
        depth = make_synthetic_depth(
            h, w, obstacle_distance_m=float(cfg.synthetic_obstacle_m or 6.0)
        )
        depth = _apply_mask(depth, valid_mask, scale)
    elif active_backend == "sgbm":
        if sgbm_matcher is None:
            raise RuntimeError("SGBM backend selected but matcher was not initialized")
        result = analyze_frame_sgbm(
            sgbm_matcher,
            left_r,
            right_r,
            k=k_scaled,
            baseline=baseline,
            scale=scale,
            remove_invisible=cfg.model.remove_invisible,
            min_disparity=cfg.sgbm.min_disparity,
        )
        depth = _apply_mask(result.depth_m, valid_mask, scale)
        inference_ms = result.inference_ms
    else:
        if model is None:
            raise RuntimeError("NVIDIA backend selected but model was not initialized")
        result = analyze_frame(
            model,
            left_r,
            right_r,
            k=k_scaled,
            baseline=baseline,
            scale=scale,
            remove_invisible=cfg.model.remove_invisible,
            use_amp=cfg.model.use_amp,
            hierarchical=cfg.model.hierarchical,
        )
        depth = _apply_mask(result.depth_m, valid_mask, scale)
        inference_ms = result.inference_ms

    measurement = estimator.estimate(depth)
    # Map obstacle pixel back to full-res display coordinates when scaled.
    # Do not upscale the depth map for the UI (depth is not shown).
    if measurement.image_xy is not None and abs(scale - 1.0) > 1e-9:
        sx = left_r.shape[1] / float(depth.shape[1])
        sy = left_r.shape[0] / float(depth.shape[0])
        ux, uy = measurement.image_xy
        measurement.image_xy = (int(round(ux * sx)), int(round(uy * sy)))
    return measurement, depth, inference_ms, left_r, right_r


def _is_image_path(source) -> bool:
    if not isinstance(source, str):
        return False
    return Path(source).suffix.lower() in {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
    }


def _camera_status_text(health) -> str:
    if health.frozen:
        return "FROZEN"
    if health.stale:
        return "STALE"
    if health.connected:
        return "OK"
    return "DOWN"


def _format_runtime(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:d}:{secs:02d}"


def _push_ui(ui_queue: Optional[queue.Queue], snap: MonitorSnapshot) -> None:
    if ui_queue is None:
        return
    try:
        while ui_queue.qsize() > 1:
            ui_queue.get_nowait()
    except queue.Empty:
        pass
    try:
        ui_queue.put_nowait(snap)
    except queue.Full:
        pass


def _append_history(
    history: Deque[HistorySample],
    measurement: ObstacleMeasurement,
    history_seconds: float,
) -> None:
    now = time.monotonic()
    history.append(
        HistorySample(
            t_monotonic=now,
            distance_m=measurement.distance_m if measurement.valid else None,
            valid=bool(measurement.valid),
        )
    )
    while history and (now - history[0].t_monotonic) > history_seconds:
        history.popleft()


def run(
    cfg: AppConfig,
    once: bool = False,
    no_display: bool = False,
    *,
    require_real_calibration: bool = False,
) -> int:
    print(
        "Stereo Obstacle Monitor - experimental flight-test tool. "
        "Not safety-critical. Validate against measured distances before use."
    )
    print(
        "Sync note: independent RTSP cameras are paired on local arrival time. "
        "Per-stream source PTS values are logged but not compared across cameras. "
        "Software pairing is NOT hardware exposure synchronization."
    )
    threads = configure_opencv_threads(cfg.opencv_num_threads)
    print(f"OpenCV threads: {threads}")

    stop_event = threading.Event()
    session_start = time.monotonic()

    def _signal_handler(signum, _frame):
        print(f"\nShutdown requested (signal {signum})")
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _signal_handler)
        except Exception:
            pass

    use_static = False
    static_left = static_right = None

    if cfg.mode == "demo":
        cfg.video.left_source = str(DEMO_LEFT)
        cfg.video.right_source = str(DEMO_RIGHT)
        cfg.calibration.skip_rectify = True
        if not cfg.calibration.k_txt_path.exists():
            cfg.calibration.k_txt_path = DEMO_K
        static_left, static_right = _load_image_pair(DEMO_LEFT, DEMO_RIGHT)
        use_static = True
    elif cfg.mode == "file" and _is_image_path(cfg.video.left_source) and _is_image_path(
        cfg.video.right_source
    ):
        static_left, static_right = _load_image_pair(
            Path(str(cfg.video.left_source)),
            Path(str(cfg.video.right_source)),
        )
        use_static = True
        cfg.calibration.skip_rectify = True
    elif cfg.mode == "synthetic":
        # Synthetic depth bypasses cameras unless the operator explicitly feeds files.
        if _is_image_path(cfg.video.left_source) and _is_image_path(cfg.video.right_source):
            static_left, static_right = _load_image_pair(
                Path(str(cfg.video.left_source)),
                Path(str(cfg.video.right_source)),
            )
        else:
            static_left = np.zeros((480, 640, 3), dtype=np.uint8)
            static_right = static_left.copy()
            cv2.putText(
                static_left,
                "SYNTHETIC MODE",
                (40, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (200, 200, 200),
                2,
            )
        use_static = True
        cfg.calibration.skip_rectify = True

    calibration, k_full, baseline = prepare_geometry(cfg)
    test_notice = active_test_notice(cfg, calibration)
    cal_type = calibration_type_label(cfg, calibration, test_notice)
    if require_real_calibration:
        enforce_real_calibration(cfg, calibration, test_notice)

    print(f"Baseline: {baseline:.4f} m | fx(full-res): {float(k_full[0, 0]):.2f} px")
    print(f"Calibration type: {cal_type}")
    if test_notice:
        print(test_notice)
        print(
            "Synthetic uncalibrated geometry is loaded. "
            "Distance measurements are not accurate and must not be used "
            "for flight safety decisions."
        )

    model = None
    sgbm_matcher = None
    if cfg.mode == "synthetic":
        active_backend = "synthetic"
    else:
        active_backend = resolve_backend(
            cfg.backend,
            cuda_ok=cuda_available(),
            model_path_exists=Path(cfg.model.model_path).exists(),
        )
        if active_backend == "nvidia":
            if not cuda_available() and cfg.model.require_cuda:
                print(
                    "CUDA unavailable for --backend nvidia. "
                    "Use --backend sgbm on CPU machines, or --mode synthetic for pipeline checks."
                )
                return 2
            model = initialize_model(
                model_path=cfg.model.model_path,
                valid_iters=cfg.model.valid_iters,
                max_disp=cfg.model.max_disp,
                require_cuda=cfg.model.require_cuda,
            )
            print(
                f"Backend: nvidia | iters={cfg.model.valid_iters}, "
                f"max_disp={cfg.model.max_disp}, scale={cfg.model.scale}"
            )
        else:
            sgbm_matcher = create_sgbm_matcher(cfg.sgbm)
            print(
                f"Backend: sgbm (OpenCV StereoSGBM) | "
                f"num_disparities={cfg.sgbm.num_disparities}, "
                f"block_size={cfg.sgbm.block_size}, scale={cfg.model.scale}"
            )
            if cfg.backend == "auto":
                print(
                    "auto selected SGBM (CUDA/weights unavailable for Fast-FoundationStereo)."
                )

    estimator = ObstacleEstimator(cfg.obstacle)
    logger = FlightLogger(cfg.logging)
    history: Deque[HistorySample] = deque()
    ui_queue: Optional[queue.Queue] = None if no_display else queue.Queue(maxsize=2)
    fps_smooth = 0.0
    last_t = time.perf_counter()
    frames_done = 0
    skipped_reuse = 0
    stereo = None
    worker_error: list = []
    preview_edge = int(cfg.display.preview_max_edge)

    def processing_loop() -> None:
        nonlocal fps_smooth, last_t, frames_done, stereo, skipped_reuse
        last_left_id = -1
        last_right_id = -1
        try:
            if not use_static:
                stereo = StereoCapture(
                    cfg.video.left_source,
                    cfg.video.right_source,
                    buffer_size=cfg.video.buffer_size,
                    reconnect_delay_s=cfg.video.reconnect_delay_s,
                    backend=cfg.video.backend,
                    open_timeout_ms=cfg.video.open_timeout_ms,
                    read_timeout_ms=cfg.video.read_timeout_ms,
                    stale_timeout_s=cfg.video.stale_timeout_s,
                    freeze_timeout_s=cfg.video.freeze_timeout_s,
                )
                stereo.start()
                time.sleep(0.5)

            min_period = 1.0 / max(float(cfg.target_process_hz), 1.0)

            while not stop_event.is_set():
                loop_start = time.perf_counter()
                sync_ok = True
                sync_reason = "ok"
                pair_delta_s = 0.0
                used_source_ts = False
                timestamp_reference = "arrival_monotonic"
                left_connected = right_connected = True
                left_arrival = right_arrival = None
                left_src_ts = right_src_ts = None
                sync_diag = ""
                left_preview = right_preview = None
                runtime_s = time.monotonic() - session_start

                if use_static:
                    left_frame, right_frame = static_left, static_right
                    pkt_l = _packet_from_image(left_frame, "left")
                    pkt_r = _packet_from_image(right_frame, "right")
                    left_arrival = pkt_l.arrival_monotonic
                    right_arrival = pkt_r.arrival_monotonic
                    left_preview, right_preview = left_frame, right_frame
                else:
                    assert stereo is not None
                    pair, status = get_synchronized_pair(
                        stereo,
                        max_pair_delta_s=cfg.video.max_pair_delta_s,
                        max_frame_age_s=cfg.video.max_frame_age_s,
                        allow_cross_stream_source_pts=cfg.video.allow_cross_stream_source_pts,
                    )
                    health = stereo.health()
                    left_connected = health["left"].connected
                    right_connected = health["right"].connected
                    sync_ok = status.ok
                    sync_reason = status.reason
                    sync_diag = status.diagnostics
                    timestamp_reference = status.timestamp_reference
                    latest_l = stereo.left.get_latest()
                    latest_r = stereo.right.get_latest()
                    left_preview = None if latest_l is None else latest_l.frame
                    right_preview = None if latest_r is None else latest_r.frame

                    if not status.ok or pair is None:
                        measurement = label_test_measurement(
                            invalidate_stale(
                                ObstacleMeasurement(
                                    distance_m=None,
                                    image_xy=None,
                                    valid=False,
                                    warning_state=WarningState.GRAY,
                                    reason=f"sync:{status.reason}",
                                ),
                                f"sync:{status.reason}",
                            ),
                            test_notice,
                        )
                        _append_history(history, measurement, cfg.display.history_seconds)
                        status_map = {
                            "left_cam": _camera_status_text(health["left"]),
                            "right_cam": _camera_status_text(health["right"]),
                            "sync": f"FAIL:{status.reason}",
                            "fps": f"{fps_smooth:.1f}",
                            "inference_ms": "n/a",
                            "pair_delta_ms": (
                                f"{(status.pair_delta_s or 0) * 1000:.3f} ms"
                                if status.pair_delta_s is not None
                                else "n/a"
                            ),
                            "runtime": _format_runtime(runtime_s),
                            "backend": active_backend,
                            "logging": "ON" if logger.enabled else "OFF",
                            "calibration": cal_type
                            + (f" | {test_notice}" if test_notice else ""),
                            "debug": (
                                f"{sync_diag} skipped_reuse={skipped_reuse} "
                                f"scale={cfg.model.scale}"
                            ).strip(),
                        }
                        _push_ui(
                            ui_queue,
                            MonitorSnapshot(
                                left_bgr=downscale_for_preview(left_preview, preview_edge)
                                if left_preview is not None
                                else None,
                                right_bgr=downscale_for_preview(right_preview, preview_edge)
                                if right_preview is not None
                                else None,
                                measurement=measurement,
                                status=status_map,
                                calibration_notice=test_notice,
                                history=deque(history),
                            ),
                        )
                        logger.log(
                            measurement,
                            left_connected=left_connected,
                            right_connected=right_connected,
                            sync_ok=False,
                            sync_reason=status.reason,
                            pair_delta_s=status.pair_delta_s,
                            timestamp_reference=timestamp_reference,
                            processing_fps=fps_smooth,
                            calibration_type=cal_type,
                            active_backend=active_backend,
                            processing_scale=cfg.model.scale,
                        )
                        if once:
                            if no_display:
                                print(
                                    f"result backend={active_backend} "
                                    f"valid={measurement.valid} "
                                    f"distance={measurement.distance_m} "
                                    f"state={measurement.warning_state.value} "
                                    f"sync={status.reason} "
                                    f"diag={sync_diag} "
                                    f"reason={measurement.reason}"
                                )
                            stop_event.set()
                            break
                        time.sleep(0.02)
                        continue

                    # Never reprocess the same buffered pair.
                    if (
                        pair.left.frame_id == last_left_id
                        and pair.right.frame_id == last_right_id
                    ):
                        skipped_reuse += 1
                        stereo.left.discard_up_to(pair.left.frame_id)
                        stereo.right.discard_up_to(pair.right.frame_id)
                        time.sleep(0.005)
                        continue
                    last_left_id = pair.left.frame_id
                    last_right_id = pair.right.frame_id
                    left_frame = pair.left.frame
                    right_frame = pair.right.frame
                    pair_delta_s = pair.pair_delta_s
                    used_source_ts = pair.used_source_timestamps
                    timestamp_reference = pair.timestamp_reference
                    left_arrival = pair.left.arrival_monotonic
                    right_arrival = pair.right.arrival_monotonic
                    left_src_ts = pair.left.source_timestamp_s
                    right_src_ts = pair.right.source_timestamp_s
                    left_preview, right_preview = left_frame, right_frame
                    # Consume paired frames so the next cycle uses fresher data.
                    stereo.left.discard_up_to(pair.left.frame_id)
                    stereo.right.discard_up_to(pair.right.frame_id)

                try:
                    measurement, depth, inference_ms, display_left, display_right = process_stereo(
                        left_frame,
                        right_frame,
                        cfg,
                        calibration,
                        k_full,
                        baseline,
                        model,
                        estimator,
                        active_backend=active_backend,
                        sgbm_matcher=sgbm_matcher,
                    )
                    measurement = label_test_measurement(measurement, test_notice)
                except Exception as exc:  # noqa: BLE001
                    measurement = label_test_measurement(
                        invalidate_stale(
                            ObstacleMeasurement(
                                distance_m=None,
                                image_xy=None,
                                valid=False,
                                warning_state=WarningState.GRAY,
                                reason=f"process_error:{exc}",
                            ),
                            f"process_error:{exc}",
                        ),
                        test_notice,
                    )
                    depth = None
                    inference_ms = 0.0
                    display_left, display_right = left_frame, right_frame
                    print(f"Processing error: {exc}")

                now = time.perf_counter()
                dt = max(now - last_t, 1e-6)
                last_t = now
                fps_smooth = ema(fps_smooth, 1.0 / dt) if frames_done else (1.0 / dt)
                frames_done += 1
                _append_history(history, measurement, cfg.display.history_seconds)

                if stereo is not None:
                    health = stereo.health()
                    left_txt = _camera_status_text(health["left"])
                    right_txt = _camera_status_text(health["right"])
                    cams = connection_summary(health)
                else:
                    left_txt = right_txt = "OK"
                    cams = "L:STATIC R:STATIC"

                status_map = {
                    "left_cam": left_txt,
                    "right_cam": right_txt,
                    "sync": sync_reason if sync_ok else f"FAIL:{sync_reason}",
                    "fps": f"{fps_smooth:.1f}",
                    "inference_ms": f"{inference_ms:.1f} ms",
                    "pair_delta_ms": f"{pair_delta_s * 1000.0:.3f} ms",
                    "runtime": _format_runtime(runtime_s),
                    "backend": active_backend,
                    "logging": "ON" if logger.enabled else "OFF",
                    "calibration": cal_type + (f" | {test_notice}" if test_notice else ""),
                    "debug": (
                        f"mode={cfg.mode} cameras={cams} "
                        f"ts_ref={timestamp_reference} scale={cfg.model.scale} "
                        f"skipped_reuse={skipped_reuse} {sync_diag}"
                    ).strip(),
                }
                ui_left = display_left if display_left is not None else left_preview
                ui_right = display_right if display_right is not None else right_preview
                _push_ui(
                    ui_queue,
                    MonitorSnapshot(
                        left_bgr=downscale_for_preview(ui_left, preview_edge)
                        if ui_left is not None
                        else None,
                        right_bgr=downscale_for_preview(ui_right, preview_edge)
                        if ui_right is not None
                        else None,
                        measurement=measurement,
                        status=status_map,
                        calibration_notice=test_notice,
                        history=deque(history),
                    ),
                )

                mosaic = None
                if cfg.logging.record_video:
                    mosaic = compose_monitor_frame(
                        display_left,
                        depth if cfg.display.show_depth else None,
                        measurement,
                        cfg.obstacle,
                        cfg.display,
                        right_bgr=display_right,
                        hud=status_map,
                        calibration_notice=test_notice,
                    )

                logger.log(
                    measurement,
                    left_arrival_monotonic=left_arrival,
                    right_arrival_monotonic=right_arrival,
                    left_source_timestamp_s=left_src_ts,
                    right_source_timestamp_s=right_src_ts,
                    pair_delta_s=pair_delta_s,
                    used_source_timestamps=used_source_ts,
                    timestamp_reference=timestamp_reference,
                    inference_ms=inference_ms,
                    processing_fps=fps_smooth,
                    left_connected=left_connected,
                    right_connected=right_connected,
                    sync_ok=sync_ok,
                    sync_reason=sync_reason,
                    calibration_type=cal_type,
                    active_backend=active_backend,
                    processing_scale=cfg.model.scale,
                    annotated_frame=mosaic,
                )

                if once:
                    if no_display:
                        print(
                            f"result backend={active_backend} "
                            f"valid={measurement.valid} "
                            f"distance={measurement.distance_m} "
                            f"state={measurement.warning_state.value} "
                            f"inference_ms={inference_ms:.1f} "
                            f"fps={fps_smooth:.1f} "
                            f"reason={measurement.reason}"
                        )
                    stop_event.set()
                    break

                if use_static and no_display:
                    stop_event.set()
                    break

                # Pace processing; UI remains independent.
                elapsed = time.perf_counter() - loop_start
                time.sleep(max(0.0, min_period - elapsed))

        except Exception as exc:  # noqa: BLE001
            worker_error.append(exc)
            traceback.print_exc()
            stop_event.set()
        finally:
            if stereo is not None:
                try:
                    stereo.stop()
                except Exception:
                    pass
            _push_ui(ui_queue, MonitorSnapshot(shutdown=True))

    worker = threading.Thread(target=processing_loop, name="StereoPipeline", daemon=True)
    worker.start()

    try:
        if no_display:
            while not stop_event.is_set():
                worker.join(timeout=0.2)
                if not worker.is_alive():
                    break
        else:
            app = GcoMonitorApp(
                ui_queue,
                stop_event,
                display_cfg=cfg.display,
                obstacle_cfg=cfg.obstacle,
                calibration_notice=test_notice,
            )
            app.run()
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        stop_event.set()
        worker.join(timeout=5.0)
        logger.close()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    if worker_error:
        return 1
    return 0


def main(argv: Optional[list] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = load_app_config(args.config)
    cfg = apply_cli_overrides(cfg, args)
    if cfg.mode == "synthetic" or cfg.backend == "sgbm":
        cfg.model.require_cuda = False
    if args.mode == "demo" and args.k_txt is not None and args.k_txt.exists():
        cfg.calibration.k_txt_path = args.k_txt
    try:
        return run(
            cfg,
            once=args.once,
            no_display=args.no_display,
            require_real_calibration=args.require_real_calibration,
        )
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        if exc.code is None:
            return 0
        print(exc.code)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted")
        return 0


if __name__ == "__main__":
    sys.exit(main())
