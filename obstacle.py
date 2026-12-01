"""Obstacle proximity estimation from metric depth maps.

Reports camera-axis forward depth Z (meters) of the nearest reliable obstacle
inside a configurable forward ROI. This is NOT Euclidean range and NOT
aircraft-body distance unless the stereo camera frame coincides with that frame.

Missing or invalid depth is treated as unknown, never as clear airspace.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import ObstacleConfig


class WarningState(str, Enum):
    GREEN = "green"  # valid, no obstacle within caution range
    YELLOW = "yellow"  # valid, obstacle within caution but outside warning
    RED = "red"  # valid, obstacle within warning (default 8 m)
    GRAY = "gray"  # invalid / stale / insufficient data


@dataclass
class ObstacleMeasurement:
    distance_m: Optional[float]
    image_xy: Optional[Tuple[int, int]]
    valid: bool
    warning_state: WarningState
    reason: str
    cluster_size: int = 0
    raw_distance_m: Optional[float] = None


def _roi_slices(
    height: int,
    width: int,
    roi_norm: Tuple[float, float, float, float],
) -> Tuple[slice, slice, Tuple[int, int, int, int]]:
    x0n, y0n, x1n, y1n = roi_norm
    x0 = int(np.clip(min(x0n, x1n) * width, 0, width - 1))
    x1 = int(np.clip(max(x0n, x1n) * width, 1, width))
    y0 = int(np.clip(min(y0n, y1n) * height, 0, height - 1))
    y1 = int(np.clip(max(y0n, y1n) * height, 1, height))
    if x1 <= x0 + 1 or y1 <= y0 + 1:
        raise ValueError(f"Degenerate ROI for image {width}x{height}: {roi_norm}")
    return slice(y0, y1), slice(x0, x1), (x0, y0, x1, y1)


def roi_abs_box(
    height: int,
    width: int,
    roi_norm: Tuple[float, float, float, float],
) -> Tuple[int, int, int, int]:
    _, _, box = _roi_slices(height, width, roi_norm)
    return box


def apply_exclude_rois(
    valid: np.ndarray,
    exclude_rois_norm: Sequence[Tuple[float, float, float, float]],
) -> np.ndarray:
    """Clear validity inside normalized exclude rectangles (aircraft parts)."""
    if not exclude_rois_norm:
        return valid
    height, width = valid.shape
    out = valid.copy()
    for roi in exclude_rois_norm:
        ys, xs, _ = _roi_slices(height, width, roi)
        out[ys, xs] = False
    return out


def warning_from_distance(
    distance_m: Optional[float],
    valid: bool,
    caution_m: float,
    warning_m: float,
) -> WarningState:
    if not valid or distance_m is None or not np.isfinite(distance_m):
        return WarningState.GRAY
    if distance_m <= warning_m:
        return WarningState.RED
    if distance_m <= caution_m:
        return WarningState.YELLOW
    return WarningState.GREEN


class ObstacleEstimator:
    """Stateful ROI / cluster / temporal obstacle proximity estimator."""

    def __init__(self, config: Optional[ObstacleConfig] = None) -> None:
        self.config = config or ObstacleConfig()
        self._history: Deque[float] = deque(maxlen=max(1, self.config.temporal_window))

    def reset(self) -> None:
        self._history.clear()

    def estimate(
        self,
        depth_m: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
    ) -> ObstacleMeasurement:
        cfg = self.config
        if depth_m is None or depth_m.size == 0:
            return self._invalid("empty_depth")

        depth = np.asarray(depth_m, dtype=np.float32)
        if depth.ndim != 2:
            return self._invalid("depth_not_2d")

        height, width = depth.shape
        try:
            ys, xs, (x0, y0, x1, y1) = _roi_slices(height, width, cfg.roi_norm)
        except ValueError:
            return self._invalid("bad_roi")

        roi_depth = depth[ys, xs]
        finite = np.isfinite(roi_depth)
        in_range = (roi_depth >= cfg.min_depth_m) & (roi_depth <= cfg.max_depth_m)
        valid = finite & in_range

        if valid_mask is not None:
            if valid_mask.shape != depth.shape:
                return self._invalid("valid_mask_shape_mismatch")
            valid = valid & valid_mask[ys, xs]

        # Build a full-frame validity map only for exclude ROI application.
        full_valid = np.zeros_like(depth, dtype=bool)
        full_valid[ys, xs] = valid
        full_valid = apply_exclude_rois(full_valid, cfg.exclude_rois_norm)
        valid = full_valid[ys, xs]

        if not np.any(valid):
            return self._invalid("no_valid_depth_in_roi")

        work = roi_depth.copy()
        work[~valid] = np.nan

        if cfg.median_ksize and cfg.median_ksize >= 3:
            k = int(cfg.median_ksize) | 1
            # medianBlur requires finite values; fill invalid with a far sentinel
            # then restore mask.
            filled = work.copy()
            filled[~valid] = cfg.max_depth_m
            blurred = cv2.medianBlur(filled.astype(np.float32), k)
            work = blurred
            work[~valid] = np.nan

        # Seed a "near" band from the robust nearest depths in the ROI.
        # A mass percentile alone fails when a real obstacle occupies less area
        # than that percentile of the ROI (background dominates the percentile).
        valid_vals = work[np.isfinite(work)]
        if valid_vals.size == 0:
            return self._invalid("no_valid_depth_after_filter")

        absolute_near = float(np.percentile(valid_vals, 1.0))
        near = np.isfinite(work) & (work <= absolute_near + cfg.near_band_m)
        if not np.any(near):
            return self._invalid("no_near_pixels")

        near_u8 = near.astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            near_u8, connectivity=8
        )

        best_label = -1
        best_size = 0
        best_depth = None
        best_xy_local = None
        for label in range(1, num_labels):
            size = int(stats[label, cv2.CC_STAT_AREA])
            if size < cfg.min_cluster_pixels:
                continue
            member = labels == label
            member_depths = work[member]
            member_depths = member_depths[np.isfinite(member_depths)]
            if member_depths.size == 0:
                continue
            cluster_depth = float(np.percentile(member_depths, cfg.depth_percentile))
            if best_depth is None or cluster_depth < best_depth:
                best_depth = cluster_depth
                best_label = label
                best_size = size
                # Representative pixel: closest valid depth in the cluster.
                ys_m, xs_m = np.where(member & np.isfinite(work))
                if ys_m.size == 0:
                    cx, cy = centroids[label]
                    best_xy_local = (int(cx), int(cy))
                else:
                    idx = int(np.argmin(work[ys_m, xs_m]))
                    best_xy_local = (int(xs_m[idx]), int(ys_m[idx]))

        if best_label < 0 or best_depth is None or best_xy_local is None:
            return self._invalid("no_cluster_meeting_min_size")

        image_xy = (best_xy_local[0] + x0, best_xy_local[1] + y0)
        self._history.append(best_depth)
        smoothed = float(np.median(np.asarray(self._history, dtype=np.float64)))

        state = warning_from_distance(
            smoothed, True, cfg.caution_m, cfg.warning_m
        )
        return ObstacleMeasurement(
            distance_m=smoothed,
            image_xy=image_xy,
            valid=True,
            warning_state=state,
            reason="ok",
            cluster_size=best_size,
            raw_distance_m=best_depth,
        )

    def _invalid(self, reason: str) -> ObstacleMeasurement:
        # Do not invent clearance from missing data; clear temporal buffer on hard fail
        # only when there is truly no usable measurement this frame? Keep history so
        # brief dropouts do not immediately flash gray then jump — but requirements
        # say invalid must not look like clear airspace. Gray warning handles that.
        return ObstacleMeasurement(
            distance_m=None,
            image_xy=None,
            valid=False,
            warning_state=WarningState.GRAY,
            reason=reason,
            cluster_size=0,
            raw_distance_m=None,
        )
