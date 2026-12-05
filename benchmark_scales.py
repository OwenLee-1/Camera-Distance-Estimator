"""Benchmark stereo processing scales on demo images or live RTSP feeds.

Optimization aid for the i5-12450H / UHD ground computer. Reports FPS,
inference latency, pairing success, and valid-depth coverage at:

  1.00 → 1920x1080
  0.75 → 1440x810
  0.50 →  960x540
  0.25 →  480x270

Depth / disparity maps are computed but not visualized. Focal length is
scaled with resolution via ``scale_intrinsics`` so Z = fx * B / d stays
consistent. With a 95 mm baseline, do not choose the lowest scale from FPS
alone — disparity quantization around 8 m still matters.

Examples (PowerShell):

  .\\.venv\\Scripts\\python.exe benchmark_scales.py --mode demo --seconds 8
  .\\.venv\\Scripts\\python.exe benchmark_scales.py --mode live --seconds 12 \\
      --calibration test_calibration\\calibration_data.npz --k-txt test_calibration\\K.txt
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from calibration import load_calibration, load_k_txt, scale_intrinsics
from config import (
    DEMO_K,
    DEMO_LEFT,
    DEMO_RIGHT,
    AppConfig,
    SgbmConfig,
    load_app_config,
    parse_source,
)
from frame_sync import get_synchronized_pair
from functions import configure_opencv_threads
from stereo_sgbm import analyze_frame_sgbm, create_sgbm_matcher
from video_input import StereoCapture


DEFAULT_SCALES = (1.0, 0.75, 0.5, 0.25)


@dataclass
class ScaleReport:
    scale: float
    width: int
    height: int
    pairs_attempted: int
    pairs_ok: int
    frames_processed: int
    skipped_reuse: int
    avg_fps: float
    avg_inference_ms: float
    p95_inference_ms: float
    valid_depth_pct: float
    pair_success_pct: float
    cpu_percent: Optional[float]
    rss_mb: Optional[float]


def _load_demo_pair() -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    left = cv2.imread(str(DEMO_LEFT), cv2.IMREAD_COLOR)
    right = cv2.imread(str(DEMO_RIGHT), cv2.IMREAD_COLOR)
    if left is None or right is None:
        raise FileNotFoundError("Demo stereo images not found under Fast-FoundationStereo/demo_data")
    k, baseline = load_k_txt(DEMO_K)
    return left, right, k, baseline


def _load_live_geometry(calibration: Optional[Path], k_txt: Optional[Path]):
    if calibration is not None and Path(calibration).exists():
        calib = load_calibration(Path(calibration))
        return calib["K_rect"], float(calib["baseline"]), calib
    path = Path(k_txt) if k_txt is not None else Path("K.txt")
    if not path.exists():
        path = DEMO_K
    k, baseline = load_k_txt(path)
    return k, baseline, None


def _resource_snapshot() -> Tuple[Optional[float], Optional[float]]:
    try:
        import os

        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        return float(proc.cpu_percent(interval=None)), float(proc.memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return None, None


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _valid_depth_pct(depth: np.ndarray) -> float:
    finite = np.isfinite(depth) & (depth > 0)
    return 100.0 * float(finite.mean()) if depth.size else 0.0


def benchmark_demo(
    scales: Sequence[float],
    seconds: float,
    sgbm_cfg: SgbmConfig,
) -> List[ScaleReport]:
    left, right, k_full, baseline = _load_demo_pair()
    matcher = create_sgbm_matcher(sgbm_cfg)
    reports: List[ScaleReport] = []
    for scale in scales:
        k = scale_intrinsics(k_full, scale)
        latencies: List[float] = []
        valid_pcts: List[float] = []
        t_end = time.perf_counter() + seconds
        t0 = time.perf_counter()
        processed = 0
        _resource_snapshot()
        while time.perf_counter() < t_end:
            result = analyze_frame_sgbm(
                matcher, left, right, k=k, baseline=baseline, scale=scale
            )
            latencies.append(result.inference_ms)
            valid_pcts.append(_valid_depth_pct(result.depth_m))
            processed += 1
        elapsed = max(time.perf_counter() - t0, 1e-6)
        cpu, rss = _resource_snapshot()
        h = max(1, int(round(left.shape[0] * scale)))
        w = max(1, int(round(left.shape[1] * scale)))
        reports.append(
            ScaleReport(
                scale=float(scale),
                width=w,
                height=h,
                pairs_attempted=processed,
                pairs_ok=processed,
                frames_processed=processed,
                skipped_reuse=0,
                avg_fps=processed / elapsed,
                avg_inference_ms=statistics.fmean(latencies) if latencies else float("nan"),
                p95_inference_ms=_percentile(latencies, 95.0),
                valid_depth_pct=statistics.fmean(valid_pcts) if valid_pcts else 0.0,
                pair_success_pct=100.0,
                cpu_percent=cpu,
                rss_mb=rss,
            )
        )
    return reports


def benchmark_live(
    scales: Sequence[float],
    seconds: float,
    cfg: AppConfig,
    calibration: Optional[Path],
    k_txt: Optional[Path],
) -> List[ScaleReport]:
    k_full, baseline, _calib = _load_live_geometry(calibration, k_txt)
    matcher = create_sgbm_matcher(cfg.sgbm)
    stereo = StereoCapture(
        cfg.video.left_source,
        cfg.video.right_source,
        buffer_size=cfg.video.buffer_size,
        reconnect_delay_s=cfg.video.reconnect_delay_s,
        open_timeout_ms=cfg.video.open_timeout_ms,
        read_timeout_ms=cfg.video.read_timeout_ms,
        stale_timeout_s=cfg.video.stale_timeout_s,
        freeze_timeout_s=cfg.video.freeze_timeout_s,
    )
    stereo.start()
    time.sleep(1.0)
    reports: List[ScaleReport] = []
    try:
        for scale in scales:
            k = scale_intrinsics(k_full, scale)
            latencies: List[float] = []
            valid_pcts: List[float] = []
            attempted = 0
            ok = 0
            skipped = 0
            last_ids = (-1, -1)
            t_end = time.perf_counter() + seconds
            t0 = time.perf_counter()
            _resource_snapshot()
            while time.perf_counter() < t_end:
                attempted += 1
                pair, status = get_synchronized_pair(
                    stereo,
                    max_pair_delta_s=cfg.video.max_pair_delta_s,
                    max_frame_age_s=cfg.video.max_frame_age_s,
                    allow_cross_stream_source_pts=cfg.video.allow_cross_stream_source_pts,
                )
                if not status.ok or pair is None:
                    time.sleep(0.005)
                    continue
                ids = (pair.left.frame_id, pair.right.frame_id)
                if ids == last_ids:
                    skipped += 1
                    stereo.left.discard_up_to(pair.left.frame_id)
                    stereo.right.discard_up_to(pair.right.frame_id)
                    time.sleep(0.002)
                    continue
                last_ids = ids
                stereo.left.discard_up_to(pair.left.frame_id)
                stereo.right.discard_up_to(pair.right.frame_id)
                result = analyze_frame_sgbm(
                    matcher,
                    pair.left.frame,
                    pair.right.frame,
                    k=k,
                    baseline=baseline,
                    scale=scale,
                )
                latencies.append(result.inference_ms)
                valid_pcts.append(_valid_depth_pct(result.depth_m))
                ok += 1
            elapsed = max(time.perf_counter() - t0, 1e-6)
            cpu, rss = _resource_snapshot()
            # Infer size from last successful scale factor against a live frame if possible.
            sample = stereo.left.get_latest()
            if sample is not None:
                h = max(1, int(round(sample.frame.shape[0] * scale)))
                w = max(1, int(round(sample.frame.shape[1] * scale)))
            else:
                h = max(1, int(round(1080 * scale)))
                w = max(1, int(round(1920 * scale)))
            reports.append(
                ScaleReport(
                    scale=float(scale),
                    width=w,
                    height=h,
                    pairs_attempted=attempted,
                    pairs_ok=ok,
                    frames_processed=ok,
                    skipped_reuse=skipped,
                    avg_fps=ok / elapsed,
                    avg_inference_ms=statistics.fmean(latencies) if latencies else float("nan"),
                    p95_inference_ms=_percentile(latencies, 95.0),
                    valid_depth_pct=statistics.fmean(valid_pcts) if valid_pcts else 0.0,
                    pair_success_pct=(100.0 * ok / attempted) if attempted else 0.0,
                    cpu_percent=cpu,
                    rss_mb=rss,
                )
            )
    finally:
        stereo.stop()
    return reports


def _print_reports(reports: List[ScaleReport]) -> None:
    print(
        f"{'scale':>6} {'WxH':>11} {'FPS':>7} {'inf_ms':>8} {'p95_ms':>8} "
        f"{'pair%':>7} {'valid%':>7} {'skip':>5} {'CPU%':>6} {'RSS_MB':>7}"
    )
    for r in reports:
        cpu = f"{r.cpu_percent:.0f}" if r.cpu_percent is not None else "n/a"
        rss = f"{r.rss_mb:.0f}" if r.rss_mb is not None else "n/a"
        print(
            f"{r.scale:6.2f} {r.width:4d}x{r.height:<5d} {r.avg_fps:7.2f} "
            f"{r.avg_inference_ms:8.1f} {r.p95_inference_ms:8.1f} "
            f"{r.pair_success_pct:7.1f} {r.valid_depth_pct:7.1f} {r.skipped_reuse:5d} "
            f"{cpu:>6} {rss:>7}"
        )
    print(
        "\nNotes: targets are >=10 FPS and <100 ms inference when achievable. "
        "With a 95 mm baseline, prefer the highest scale that still meets latency "
        "goals near the 8 m operating point. Matching arrival times is NOT true "
        "exposure sync. CPU%/RSS require optional psutil."
    )


def _write_csv(path: Path, reports: List[ScaleReport]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "scale",
        "width",
        "height",
        "avg_fps",
        "avg_inference_ms",
        "p95_inference_ms",
        "pair_success_pct",
        "valid_depth_pct",
        "pairs_attempted",
        "pairs_ok",
        "skipped_reuse",
        "cpu_percent",
        "rss_mb",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in reports:
            writer.writerow(
                {
                    "scale": r.scale,
                    "width": r.width,
                    "height": r.height,
                    "avg_fps": f"{r.avg_fps:.4f}",
                    "avg_inference_ms": f"{r.avg_inference_ms:.4f}",
                    "p95_inference_ms": f"{r.p95_inference_ms:.4f}",
                    "pair_success_pct": f"{r.pair_success_pct:.4f}",
                    "valid_depth_pct": f"{r.valid_depth_pct:.4f}",
                    "pairs_attempted": r.pairs_attempted,
                    "pairs_ok": r.pairs_ok,
                    "skipped_reuse": r.skipped_reuse,
                    "cpu_percent": "" if r.cpu_percent is None else f"{r.cpu_percent:.2f}",
                    "rss_mb": "" if r.rss_mb is None else f"{r.rss_mb:.2f}",
                }
            )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark stereo processing scales")
    parser.add_argument("--mode", choices=("demo", "live"), default="demo")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument(
        "--scales",
        default="1.0,0.75,0.5,0.25",
        help="Comma-separated processing scales",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--left", type=parse_source, default=None)
    parser.add_argument("--right", type=parse_source, default=None)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--k-txt", type=Path, default=None)
    parser.add_argument("--opencv-threads", type=int, default=4)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("benchmark_results") / "scale_benchmark.csv",
    )
    args = parser.parse_args(argv)

    scales = tuple(float(x.strip()) for x in args.scales.split(",") if x.strip())
    if not scales:
        scales = DEFAULT_SCALES
    cfg = load_app_config(args.config)
    if args.left is not None:
        cfg.video.left_source = args.left
    if args.right is not None:
        cfg.video.right_source = args.right
    threads = configure_opencv_threads(args.opencv_threads)
    print(f"OpenCV threads: {threads}")
    print(f"Mode: {args.mode} | seconds/scale: {args.seconds}")

    if args.mode == "demo":
        reports = benchmark_demo(scales, args.seconds, cfg.sgbm)
    else:
        reports = benchmark_live(
            scales, args.seconds, cfg, args.calibration, args.k_txt
        )
    _print_reports(reports)
    _write_csv(args.csv, reports)
    print(f"Wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
