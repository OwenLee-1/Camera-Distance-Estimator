"""Small shared utilities."""

from __future__ import annotations

import os
import subprocess
from typing import Optional, Sequence, Union

import cv2
import numpy as np


def terminal_command(command: Union[str, Sequence[str]], shell: bool = False):
    """Run a terminal command and return the CompletedProcess result."""
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        shell=shell,
        check=False,
    )
    return result


def ema(previous: float, sample: float, alpha: float = 0.2) -> float:
    """Exponential moving average helper for FPS / latency smoothing."""
    return (1.0 - alpha) * previous + alpha * sample


def silence_ffmpeg_spam() -> None:
    """Hide noisy H.264/RTP decode warnings that Cosmostreamer RTSP often emits."""
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")  # AV_LOG_QUIET
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass
    try:
        if hasattr(cv2, "setLogLevel"):
            cv2.setLogLevel(0)
    except Exception:
        pass


def configure_opencv_threads(num_threads: Optional[int] = 4) -> int:
    """Set OpenCV intra-op threads for SGBM on CPU laptops.

    Returns the effective thread count. ``None`` or ``<= 0`` leaves OpenCV's
    default unchanged. On an i5-12450H, 4 threads typically balances SGBM
    parallelism without oversubscribing the UI / capture threads.
    """
    silence_ffmpeg_spam()
    if num_threads is None or int(num_threads) <= 0:
        return int(cv2.getNumThreads())
    cv2.setNumThreads(int(num_threads))
    return int(cv2.getNumThreads())


def downscale_for_preview(frame: np.ndarray, max_edge: int = 960) -> np.ndarray:
    """Shrink a BGR frame for UI transfer while preserving aspect ratio."""
    if frame is None or max_edge <= 0:
        return frame
    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= max_edge:
        return frame
    scale = float(max_edge) / float(longest)
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
