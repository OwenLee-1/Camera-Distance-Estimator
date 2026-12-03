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
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from calibration import (
    load_calibration,
    load_k_txt,
    rectify_frames,
    scale_intrinsics,
    valid_rectified_mask,
)
from config import DEMO_K, DEMO_LEFT, DEMO_RIGHT, AppConfig, parse_source
from data_logger import FlightLogger
from display import MonitorWindow, compose_monitor_frame
from distance_calc import (
    analyze_frame,
    cuda_available,
    initialize_model,
    make_synthetic_depth,
    resize_stereo_pair,
)
from frame_sync import connection_summary, get_synchronized_pair
from functions import ema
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
        "--mode",
        choices=("live", "demo", "file", "synthetic"),
        default="live",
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
    p.add_argument("--caution-m", type=float, default=None)
    p.add_argument("--warning-m", type=float, default=None)
    p.add_argument("--show-right", action="store_true")
    p.add_argument("--record-video", action="store_true")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--skip-rectify", action="store_true")
    p.add_argument(
        "--synthetic-distance",
        type=float,
        default=6.0,
        help="Synthetic obstacle distance (meters) for --mode synthetic",
    )
    p.add_argument("--once", action="store_true", help="Process one pair and exit")
    p.add_argument("--no-display", action="store_true", help="Headless (no OpenCV window)")
    return p


def apply_cli_overrides(cfg: AppConfig, args: argparse.Namespace) -> AppConfig:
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
        # Keep SGBM search range aligned when the shared CLI flag is used.
        num = int(args.max_disp)
        if num % 16 != 0:
            num = max(16, int(round(num / 16.0)) * 16)
        cfg.sgbm.num_disparities = num
    if args.scale is not None:
        cfg.model.scale = args.scale
    if args.max_pair_delta_ms is not None:
        cfg.video.max_pair_delta_s = args.max_pair_delta_ms / 1000.0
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
    cfg.synthetic_obstacle_m = args.synthetic_distance
    return cfg


def prepare_geometry(cfg: AppConfig):
    """Load calibration maps and/or K + baseline for the selected mode."""
    if cfg.mode == "synthetic":
        # Synthetic depth does not triangulate; placeholder K is sufficient.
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
    display_depth = depth
    if measurement.image_xy is not None and abs(scale - 1.0) > 1e-9:
        sx = left_r.shape[1] / float(depth.shape[1])
        sy = left_r.shape[0] / float(depth.shape[0])
        ux, uy = measurement.image_xy
        measurement.image_xy = (int(round(ux * sx)), int(round(uy * sy)))
        display_depth = cv2.resize(
            depth,
            (left_r.shape[1], left_r.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return measurement, display_depth, inference_ms, left_r, right_r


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


def run(cfg: AppConfig, once: bool = False, no_display: bool = False) -> int:
    print(
        "Stereo Obstacle Monitor — experimental flight-test tool. "
        "Not safety-critical. Validate against measured distances before use."
    )
    print(
        "Sync note: pairing uses source PTS when available, otherwise computer "
        "arrival times. Arrival times are NOT true camera capture times."
    )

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
        # Default synthetic uses an internal canvas (no camera required).
        if cfg.video.left_source == 0 and cfg.video.right_source == 1:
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
    print(f"Baseline: {baseline:.4f} m | fx(full-res): {float(k_full[0, 0]):.2f} px")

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
    window = None if no_display else MonitorWindow(cfg.display)

    fps_smooth = 0.0
    last_t = time.perf_counter()
    frames_done = 0
    stereo = None

    try:
        if not use_static:
            stereo = StereoCapture(
                cfg.video.left_source,
                cfg.video.right_source,
                buffer_size=cfg.video.buffer_size,
                reconnect_delay_s=cfg.video.reconnect_delay_s,
                backend=cfg.video.backend,
            )
            stereo.start()
            time.sleep(0.3)

        while True:
            sync_ok = True
            sync_reason = "ok"
            pair_delta_s = 0.0
            used_source_ts = False
            left_connected = right_connected = True
            left_arrival = right_arrival = None
            left_src_ts = right_src_ts = None

            if use_static:
                left_frame, right_frame = static_left, static_right
                pkt_l = _packet_from_image(left_frame, "left")
                pkt_r = _packet_from_image(right_frame, "right")
                left_arrival = pkt_l.arrival_monotonic
                right_arrival = pkt_r.arrival_monotonic
            else:
                assert stereo is not None
                pair, status = get_synchronized_pair(
                    stereo,
                    max_pair_delta_s=cfg.video.max_pair_delta_s,
                    max_frame_age_s=cfg.video.max_frame_age_s,
                )
                health = stereo.health()
                left_connected = health["left"].connected
                right_connected = health["right"].connected
                sync_ok = status.ok
                sync_reason = status.reason

                if not status.ok or pair is None:
                    measurement = ObstacleMeasurement(
                        distance_m=None,
                        image_xy=None,
                        valid=False,
                        warning_state=WarningState.GRAY,
                        reason=f"sync:{status.reason}",
                    )
                    hud = {
                        "backend": active_backend,
                        "fps": f"{fps_smooth:.1f}",
                        "inference_ms": "n/a",
                        "pair_delta_ms": (
                            f"{(status.pair_delta_s or 0) * 1000:.1f}"
                            if status.pair_delta_s is not None
                            else "n/a"
                        ),
                        "cameras": connection_summary(health),
                        "sync": status.reason,
                        "mode": cfg.mode,
                    }
                    preview = np.zeros((480, 640, 3), dtype=np.uint8)
                    latest = stereo.left.get_latest()
                    if latest is not None:
                        preview = latest.frame
                    canvas = compose_monitor_frame(
                        preview, None, measurement, cfg.obstacle, cfg.display, hud=hud
                    )
                    if window is not None:
                        key = window.show(canvas)
                        if key in (ord("q"), 27):
                            break
                    logger.log(
                        measurement,
                        left_connected=left_connected,
                        right_connected=right_connected,
                        sync_ok=False,
                        sync_reason=status.reason,
                        pair_delta_s=status.pair_delta_s,
                        processing_fps=fps_smooth,
                        annotated_frame=canvas if cfg.logging.record_video else None,
                    )
                    if once:
                        break
                    time.sleep(0.01)
                    continue

                left_frame = pair.left.frame
                right_frame = pair.right.frame
                pair_delta_s = pair.pair_delta_s
                used_source_ts = pair.used_source_timestamps
                left_arrival = pair.left.arrival_monotonic
                right_arrival = pair.right.arrival_monotonic
                left_src_ts = pair.left.source_timestamp_s
                right_src_ts = pair.right.source_timestamp_s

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
            except Exception as exc:  # noqa: BLE001
                measurement = ObstacleMeasurement(
                    distance_m=None,
                    image_xy=None,
                    valid=False,
                    warning_state=WarningState.GRAY,
                    reason=f"process_error:{exc}",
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

            hud = {
                "backend": active_backend,
                "fps": f"{fps_smooth:.1f}",
                "inference_ms": f"{inference_ms:.1f}",
                "pair_delta_ms": f"{pair_delta_s * 1000.0:.1f}",
                "cameras": (
                    connection_summary(stereo.health())
                    if stereo is not None
                    else "L:STATIC R:STATIC"
                ),
                "sync": sync_reason if sync_ok else f"FAIL:{sync_reason}",
                "mode": cfg.mode,
            }
            if active_backend == "nvidia":
                try:
                    import torch

                    if torch.cuda.is_available():
                        hud["gpu"] = (
                            f"{torch.cuda.memory_allocated() / 1048576.0:.0f}MB alloc"
                        )
                except Exception:
                    pass

            canvas = compose_monitor_frame(
                display_left,
                depth,
                measurement,
                cfg.obstacle,
                cfg.display,
                right_bgr=display_right if cfg.display.show_right else None,
                hud=hud,
            )

            logger.log(
                measurement,
                left_arrival_monotonic=left_arrival,
                right_arrival_monotonic=right_arrival,
                left_source_timestamp_s=left_src_ts,
                right_source_timestamp_s=right_src_ts,
                pair_delta_s=pair_delta_s,
                used_source_timestamps=used_source_ts,
                inference_ms=inference_ms,
                processing_fps=fps_smooth,
                left_connected=left_connected,
                right_connected=right_connected,
                sync_ok=sync_ok,
                sync_reason=sync_reason,
                annotated_frame=canvas if cfg.logging.record_video else None,
            )

            if window is not None:
                key = window.show(canvas)
                if key in (ord("q"), 27):
                    break
            elif once:
                print(
                    f"result backend={active_backend} "
                    f"valid={measurement.valid} "
                    f"distance={measurement.distance_m} "
                    f"state={measurement.warning_state.value} "
                    f"inference_ms={inference_ms:.1f} "
                    f"fps={fps_smooth:.1f} "
                    f"reason={measurement.reason}"
                )

            if once:
                break
            if use_static:
                if window is None:
                    break
                # Hold static result until operator quits.
                while True:
                    key = cv2.waitKey(50) & 0xFF
                    if key in (ord("q"), 27):
                        break
                break

            time.sleep(0.001)

    finally:
        if stereo is not None:
            stereo.stop()
        if window is not None:
            window.close()
        logger.close()
        cv2.destroyAllWindows()

    return 0


def main(argv: Optional[list] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = apply_cli_overrides(AppConfig(), args)
    if cfg.mode == "synthetic" or cfg.backend == "sgbm":
        cfg.model.require_cuda = False
    # Allow CLI --k-txt to override demo intrinsics.
    if args.mode == "demo" and args.k_txt is not None and args.k_txt.exists():
        cfg.calibration.k_txt_path = args.k_txt
    return run(cfg, once=args.once, no_display=args.no_display)


if __name__ == "__main__":
    sys.exit(main())
