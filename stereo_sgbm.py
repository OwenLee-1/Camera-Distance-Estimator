"""OpenCV StereoSGBM CPU stereo backend.

Produces floating-point disparity in pixels, then reuses
``distance_calc.disparity_to_depth`` for metric forward depth Z.

OpenCV returns fixed-point disparity (CV_16S) scaled by 16; this module
divides by 16 before depth conversion. Invalid measurements are marked so
callers never treat missing depth as clear airspace.
"""

from __future__ import annotations

import time
from typing import Union

import cv2
import numpy as np

from config import SgbmConfig
from distance_calc import InferenceResult, disparity_to_depth, resize_stereo_pair


def _sgbm_mode_constant(mode: Union[str, int]) -> int:
    if isinstance(mode, int):
        return int(mode)
    key = str(mode).strip().upper()
    mapping = {
        "SGBM": cv2.STEREO_SGBM_MODE_SGBM,
        "HH": cv2.STEREO_SGBM_MODE_HH,
        "SGBM_3WAY": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        "HH4": cv2.STEREO_SGBM_MODE_HH4,
    }
    if key not in mapping:
        raise ValueError(
            f"Unknown SGBM mode {mode!r}; expected one of {sorted(mapping)}"
        )
    return mapping[key]


def create_sgbm_matcher(cfg: SgbmConfig) -> cv2.StereoSGBM:
    """Build a StereoSGBM matcher from config (no Torch / CUDA / weights)."""
    num_disp = int(cfg.num_disparities)
    if num_disp <= 0 or num_disp % 16 != 0:
        raise ValueError(
            f"SGBM num_disparities must be a positive multiple of 16, got {num_disp}"
        )
    block = int(cfg.block_size)
    if block < 3 or block % 2 == 0:
        raise ValueError(f"SGBM block_size must be odd and >= 3, got {block}")

    return cv2.StereoSGBM_create(
        minDisparity=int(cfg.min_disparity),
        numDisparities=num_disp,
        blockSize=block,
        P1=int(cfg.P1),
        P2=int(cfg.P2),
        disp12MaxDiff=int(cfg.disp12_max_diff),
        preFilterCap=int(cfg.pre_filter_cap),
        uniquenessRatio=int(cfg.uniqueness_ratio),
        speckleWindowSize=int(cfg.speckle_window_size),
        speckleRange=int(cfg.speckle_range),
        mode=_sgbm_mode_constant(cfg.mode),
    )


def fixed_point_disparity_to_float(
    disparity_fixed: np.ndarray,
    *,
    min_disparity: int = 0,
) -> np.ndarray:
    """Convert OpenCV CV_16S fixed-point disparity to float pixels (/16).

    Invalid samples (OpenCV sentinel / non-positive after conversion) become NaN.
    """
    raw = np.asarray(disparity_fixed)
    disp = raw.astype(np.float32) / 16.0
    # OpenCV marks failed matches at (minDisparity - 1) in fixed-point units,
    # which becomes min_disparity - 1/16 after /16, or often <= 0 when min=0.
    invalid = ~np.isfinite(disp) | (disp <= float(min_disparity))
    # Also catch the classic fixed-point failure code when min_disparity == 0.
    if min_disparity <= 0:
        invalid = invalid | (raw <= 0)
    else:
        invalid = invalid | (raw <= (int(min_disparity) - 1) * 16)
    disp = disp.copy()
    disp[invalid] = np.nan
    return disp


def compute_sgbm_disparity(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    matcher: cv2.StereoSGBM,
    *,
    min_disparity: int = 0,
) -> np.ndarray:
    """Run SGBM on a BGR (or gray) stereo pair; return float disparity (px)."""
    if left_bgr is None or right_bgr is None:
        raise ValueError("compute_sgbm_disparity received empty frame")
    if left_bgr.shape[:2] != right_bgr.shape[:2]:
        raise ValueError(
            f"Stereo frame dimensions do not match: {left_bgr.shape} vs {right_bgr.shape}"
        )

    if left_bgr.ndim == 3:
        left_g = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    else:
        left_g = left_bgr
    if right_bgr.ndim == 3:
        right_g = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    else:
        right_g = right_bgr

    left_g = np.ascontiguousarray(left_g)
    right_g = np.ascontiguousarray(right_g)
    raw = matcher.compute(left_g, right_g)
    return fixed_point_disparity_to_float(raw, min_disparity=min_disparity)


def analyze_frame_sgbm(
    matcher: cv2.StereoSGBM,
    left: np.ndarray,
    right: np.ndarray,
    k: np.ndarray,
    baseline: float,
    scale: float = 1.0,
    remove_invisible: bool = True,
    min_disparity: int = 0,
) -> InferenceResult:
    """SGBM inference + metric forward depth (meters).

    ``k`` must already be scaled for the inference resolution (same contract as
    ``distance_calc.analyze_frame``).
    """
    if left is None or right is None:
        raise ValueError("analyze_frame_sgbm received empty frame")
    if left.shape != right.shape:
        raise ValueError(
            f"Stereo frame dimensions do not match: {left.shape} vs {right.shape}"
        )

    left_in, right_in = resize_stereo_pair(left, right, scale)
    height, width = left_in.shape[:2]

    fx = float(np.asarray(k, dtype=np.float64).reshape(3, 3)[0, 0])
    if fx <= 0 or baseline <= 0:
        raise ValueError(f"Invalid fx/baseline: fx={fx}, baseline={baseline}")

    t0 = time.perf_counter()
    disparity = compute_sgbm_disparity(
        left_in, right_in, matcher, min_disparity=min_disparity
    )
    inference_ms = (time.perf_counter() - t0) * 1000.0

    # disparity_to_depth marks non-finite / non-positive disparity as NaN depth.
    depth = disparity_to_depth(
        disparity, fx=fx, baseline=baseline, remove_invisible=remove_invisible
    )

    return InferenceResult(
        depth_m=depth,
        disparity=disparity.astype(np.float32),
        inference_ms=inference_ms,
        input_hw=(height, width),
        gpu_mem_alloc_mb=None,
        gpu_mem_reserved_mb=None,
    )


def resolve_backend(
    requested: str,
    *,
    cuda_ok: bool,
    model_path_exists: bool,
) -> str:
    """Map CLI/config backend choice to an effective backend name."""
    choice = (requested or "auto").strip().lower()
    if choice not in {"auto", "nvidia", "sgbm"}:
        raise ValueError(f"Unknown backend {requested!r}; use auto|nvidia|sgbm")
    if choice == "auto":
        if cuda_ok and model_path_exists:
            return "nvidia"
        return "sgbm"
    return choice
