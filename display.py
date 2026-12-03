"""Lightweight OpenCV Ground Control Operator monitoring interface."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import DisplayConfig, ObstacleConfig
from obstacle import ObstacleMeasurement, WarningState, roi_abs_box


_STATE_BGR = {
    WarningState.GREEN: (60, 180, 60),
    WarningState.YELLOW: (0, 220, 255),
    WarningState.RED: (40, 40, 220),
    WarningState.GRAY: (110, 110, 110),
}


def colorize_depth(
    depth_m: np.ndarray,
    max_m: float = 20.0,
) -> np.ndarray:
    """Colorize metric depth for display (BGR). Invalid -> dark gray."""
    depth = np.asarray(depth_m, dtype=np.float32)
    vis = np.zeros((*depth.shape, 3), dtype=np.uint8)
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        vis[:] = (40, 40, 40)
        return vis
    clipped = np.clip(depth, 0.0, max_m)
    # Near = warm/high in TURBO after inversion-like mapping: closer -> larger value
    norm = 1.0 - (clipped / max_m)
    norm_u8 = np.zeros(depth.shape, dtype=np.uint8)
    norm_u8[valid] = (norm[valid] * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO)
    vis[valid] = colored[valid]
    vis[~valid] = (40, 40, 40)
    return vis


def _resize_to_width(image: np.ndarray, max_width: int) -> np.ndarray:
    if image.shape[1] <= max_width:
        return image
    scale = max_width / float(image.shape[1])
    new_size = (max_width, max(1, int(round(image.shape[0] * scale))))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def _panel(image: np.ndarray, target_h: int) -> np.ndarray:
    if image.shape[0] == target_h:
        return image
    scale = target_h / float(image.shape[0])
    return cv2.resize(
        image,
        (max(1, int(round(image.shape[1] * scale))), target_h),
        interpolation=cv2.INTER_AREA,
    )


def compose_monitor_frame(
    left_bgr: np.ndarray,
    depth_m: Optional[np.ndarray],
    measurement: ObstacleMeasurement,
    obstacle_cfg: ObstacleConfig,
    display_cfg: DisplayConfig,
    right_bgr: Optional[np.ndarray] = None,
    hud: Optional[Dict[str, str]] = None,
    obstacle_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build the GCO mosaic: left (+ optional right/depth) with overlays."""
    left = left_bgr.copy()
    h, w = left.shape[:2]
    x0, y0, x1, y1 = roi_abs_box(h, w, obstacle_cfg.roi_norm)

    state = measurement.warning_state
    color = _STATE_BGR.get(state, _STATE_BGR[WarningState.GRAY])

    cv2.rectangle(left, (x0, y0), (x1 - 1, y1 - 1), color, 2)

    if obstacle_mask is not None and obstacle_mask.shape[:2] == (h, w):
        overlay = left.copy()
        overlay[obstacle_mask > 0] = (0, 0, 255)
        left = cv2.addWeighted(overlay, 0.35, left, 0.65, 0)

    if measurement.image_xy is not None:
        cx, cy = measurement.image_xy
        cv2.drawMarker(left, (cx, cy), color, cv2.MARKER_CROSS, 24, 2)

    panels = [left]
    if display_cfg.show_right and right_bgr is not None:
        panels.append(_panel(right_bgr, h))
    if display_cfg.show_depth and depth_m is not None:
        depth_vis = colorize_depth(depth_m, max_m=display_cfg.depth_vis_max_m)
        if depth_vis.shape[:2] != (h, w):
            depth_vis = cv2.resize(depth_vis, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(depth_vis, (x0, y0), (x1 - 1, y1 - 1), color, 2)
        panels.append(depth_vis)

    mosaic = np.concatenate([_panel(p, h) for p in panels], axis=1)
    mosaic = _resize_to_width(mosaic, display_cfg.max_display_width)

    # Status banner
    banner_h = 84
    banner = np.full((banner_h, mosaic.shape[1], 3), color, dtype=np.uint8)
    if measurement.valid and measurement.distance_m is not None:
        dist_text = f"{measurement.distance_m:.2f} m"
    else:
        dist_text = "NO VALID RANGE"
    cv2.putText(
        banner,
        f"Nearest obstacle (camera-axis Z): {dist_text}",
        (12, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        f"State: {state.value.upper()} | {measurement.reason} | warn<= {obstacle_cfg.warning_m:.1f} m",
        (12, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    hud = hud or {}
    y = banner_h + 28
    for key in (
        "backend",
        "fps",
        "inference_ms",
        "pair_delta_ms",
        "cameras",
        "sync",
        "gpu",
        "mode",
    ):
        if key in hud:
            cv2.putText(
                mosaic,
                f"{key}: {hud[key]}",
                (12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
            y += 22

    return np.concatenate([banner, mosaic], axis=0)


class MonitorWindow:
    def __init__(self, config: Optional[DisplayConfig] = None) -> None:
        self.config = config or DisplayConfig()
        self._opened = False

    def show(self, frame_bgr: np.ndarray) -> int:
        if not self._opened:
            cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)
            self._opened = True
        cv2.imshow(self.config.window_name, frame_bgr)
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        if self._opened:
            cv2.destroyWindow(self.config.window_name)
            self._opened = False
