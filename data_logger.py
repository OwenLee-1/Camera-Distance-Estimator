"""Timestamped flight-test measurement logging (CSV + optional video)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import LoggingConfig
from obstacle import ObstacleMeasurement


CSV_FIELDS = [
    "timestamp_utc",
    "obstacle_distance_m",
    "measurement_valid",
    "obstacle_x",
    "obstacle_y",
    "warning_state",
    "measurement_reason",
    "left_arrival_monotonic",
    "right_arrival_monotonic",
    "left_source_timestamp_s",
    "right_source_timestamp_s",
    "pair_delta_s",
    "used_source_timestamps",
    "inference_ms",
    "processing_fps",
    "left_connected",
    "right_connected",
    "sync_ok",
    "sync_reason",
]


class FlightLogger:
    def __init__(self, config: Optional[LoggingConfig] = None) -> None:
        self.config = config or LoggingConfig()
        self._csv_file = None
        self._writer = None
        self._video_writer = None
        self.path: Optional[Path] = None

        if not self.config.enabled:
            return

        self.config.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.path = self.config.log_dir / f"{self.config.csv_prefix}_{stamp}.csv"
        self._csv_file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS)
        self._writer.writeheader()
        self._csv_file.flush()

        if self.config.record_video:
            self._video_path = (
                self.config.log_dir / f"{self.config.video_prefix}_{stamp}.mp4"
            )
        else:
            self._video_path = None

    def log(
        self,
        measurement: ObstacleMeasurement,
        *,
        left_arrival_monotonic: Optional[float] = None,
        right_arrival_monotonic: Optional[float] = None,
        left_source_timestamp_s: Optional[float] = None,
        right_source_timestamp_s: Optional[float] = None,
        pair_delta_s: Optional[float] = None,
        used_source_timestamps: Optional[bool] = None,
        inference_ms: Optional[float] = None,
        processing_fps: Optional[float] = None,
        left_connected: Optional[bool] = None,
        right_connected: Optional[bool] = None,
        sync_ok: Optional[bool] = None,
        sync_reason: Optional[str] = None,
        annotated_frame: Optional[np.ndarray] = None,
    ) -> None:
        if self._writer is None:
            return

        x = y = ""
        if measurement.image_xy is not None:
            x, y = measurement.image_xy

        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "obstacle_distance_m": (
                f"{measurement.distance_m:.4f}"
                if measurement.distance_m is not None
                else ""
            ),
            "measurement_valid": int(bool(measurement.valid)),
            "obstacle_x": x,
            "obstacle_y": y,
            "warning_state": measurement.warning_state.value,
            "measurement_reason": measurement.reason,
            "left_arrival_monotonic": _fmt(left_arrival_monotonic),
            "right_arrival_monotonic": _fmt(right_arrival_monotonic),
            "left_source_timestamp_s": _fmt(left_source_timestamp_s),
            "right_source_timestamp_s": _fmt(right_source_timestamp_s),
            "pair_delta_s": _fmt(pair_delta_s),
            "used_source_timestamps": (
                "" if used_source_timestamps is None else int(bool(used_source_timestamps))
            ),
            "inference_ms": _fmt(inference_ms),
            "processing_fps": _fmt(processing_fps),
            "left_connected": "" if left_connected is None else int(bool(left_connected)),
            "right_connected": (
                "" if right_connected is None else int(bool(right_connected))
            ),
            "sync_ok": "" if sync_ok is None else int(bool(sync_ok)),
            "sync_reason": sync_reason or "",
        }
        self._writer.writerow(row)
        self._csv_file.flush()

        if annotated_frame is not None and self._video_path is not None:
            self._write_video_frame(annotated_frame)

    def _write_video_frame(self, frame: np.ndarray) -> None:
        if self._video_writer is None:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._video_writer = cv2.VideoWriter(
                str(self._video_path),
                fourcc,
                float(self.config.video_fps),
                (w, h),
            )
            if not self._video_writer.isOpened():
                self._video_writer = None
                return
        self._video_writer.write(frame)

    def close(self) -> None:
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._writer = None

    def __enter__(self) -> "FlightLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{float(value):.6f}"
