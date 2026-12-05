"""Load stereo calibration and rectify live frames.

Calibration is performed once with calibration_setup.py for a fixed mounting.
During normal operation this module:
  - loads saved maps / intrinsics
  - validates frame dimensions
  - remaps left/right images
  - provides rectified K and baseline for Z = (fx * baseline) / disparity

Principal-point note:
  Fast-FoundationStereo disparity is computed on rectified imagery. Depth
  conversion uses Z = fx * B / d with the rectified fx (and scaled fx if the
  inference resolution differs). The principal point (cx, cy) is not required
  for that Z conversion; it matters when back-projecting to 3D (X, Y, Z).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

DEFAULT_FILE = Path(__file__).with_name("calibration_data.npz")
DEFAULT_K_TXT = Path(__file__).with_name("K.txt")

# Stored in synthetic placeholder files and shown with any depth they produce.
TEST_ONLY_LABEL = "TEST ONLY — UNCALIBRATED"


def load_calibration(path: Path = DEFAULT_FILE) -> Dict[str, np.ndarray]:
    """Load calibration_data.npz written by calibration_setup.py."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {path}. "
            "Run calibration_setup.py once for the fixed stereo mount."
        )
    with np.load(path, allow_pickle=False) as data:
        calib = {key: data[key] for key in data.files}

    required = (
        "map_left_x",
        "map_left_y",
        "map_right_x",
        "map_right_y",
        "image_size",
        "baseline",
        "K_rect",
    )
    missing = [k for k in required if k not in calib]
    if missing:
        raise KeyError(f"Calibration file missing keys: {missing}")

    # Normalize image_size to (width, height) ints.
    size = np.asarray(calib["image_size"]).astype(int).reshape(-1)
    if size.size != 2:
        raise ValueError(f"Invalid image_size in calibration: {calib['image_size']}")
    calib["image_size"] = (int(size[0]), int(size[1]))
    calib["baseline"] = float(np.asarray(calib["baseline"]).reshape(-1)[0])
    calib["K_rect"] = np.asarray(calib["K_rect"], dtype=np.float64).reshape(3, 3)
    return calib


def load_k_txt(path: Path) -> Tuple[np.ndarray, float]:
    """Load NVIDIA-format K.txt: line1 = 3x3 flattened K, line2 = baseline (m)."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        lines = [ln.strip() for ln in handle.readlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError(f"K.txt must contain K row and baseline: {path}")
    k = np.array(list(map(float, lines[0].split())), dtype=np.float64).reshape(3, 3)
    baseline = float(lines[1].split()[0])
    return k, baseline


def write_k_txt(path: Path, k_rect: np.ndarray, baseline: float) -> None:
    """Write NVIDIA-compatible intrinsic/baseline file."""
    path = Path(path)
    flat = " ".join(str(float(x)) for x in np.asarray(k_rect, dtype=np.float64).ravel())
    with path.open("w", encoding="utf-8") as handle:
        handle.write(flat + "\n")
        handle.write(str(float(baseline)) + "\n")


def synthetic_test_label(
    calibration: Optional[Dict[str, np.ndarray]],
) -> Optional[str]:
    """Return the uncalibrated-test label when a loaded calibration is synthetic."""
    if not calibration or "test_only" not in calibration:
        return None
    flag = np.asarray(calibration["test_only"]).reshape(-1)
    if flag.size == 0 or not bool(flag[0]):
        return None
    raw = calibration.get("label")
    if raw is None:
        return TEST_ONLY_LABEL
    text = str(np.asarray(raw).reshape(-1)[0]).strip()
    return text or TEST_ONLY_LABEL


def k_txt_test_label(path: Optional[Path]) -> Optional[str]:
    """Return the uncalibrated label when K.txt carries the synthetic warning."""
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    if TEST_ONLY_LABEL in text:
        return TEST_ONLY_LABEL
    return None


def scale_intrinsics(k: np.ndarray, scale: float) -> np.ndarray:
    """Scale focal lengths and principal point for resized inference images."""
    if scale == 1.0:
        return np.asarray(k, dtype=np.float64).copy()
    k_scaled = np.asarray(k, dtype=np.float64).copy()
    k_scaled[:2, :] *= float(scale)
    return k_scaled


def rectify_frames(
    left: np.ndarray,
    right: np.ndarray,
    calibration: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply precomputed rectification maps. Frames must match calibration size.

    If calibration was solved with ``cameras_swapped`` (left/right RTSP URLs
    reversed vs the physical mount), inputs are exchanged before remap so the
    same URL order used during capture still works at runtime.
    """
    width, height = calibration["image_size"]
    if left is None or right is None:
        raise ValueError("Missing stereo frame")
    if left.shape[:2] != (height, width) or right.shape[:2] != (height, width):
        raise ValueError(
            f"Frame resolution differs from calibration: "
            f"left={left.shape[:2]}, right={right.shape[:2]}, "
            f"expected={(height, width)}"
        )
    swapped = False
    flag = calibration.get("cameras_swapped")
    if flag is not None:
        arr = np.asarray(flag).reshape(-1)
        swapped = bool(arr.size and arr[0])
    if swapped:
        left, right = right, left
    left_r = cv2.remap(
        left,
        calibration["map_left_x"],
        calibration["map_left_y"],
        cv2.INTER_LINEAR,
    )
    right_r = cv2.remap(
        right,
        calibration["map_right_x"],
        calibration["map_right_y"],
        cv2.INTER_LINEAR,
    )
    return left_r, right_r


def valid_rectified_mask(
    shape_hw: Tuple[int, int],
    calibration: Dict[str, np.ndarray],
    border: int = 2,
) -> np.ndarray:
    """Boolean mask of usable rectified pixels (excludes black remap borders).

    Prefer stereoRectify ROIs when present; otherwise exclude a small border.
    """
    height, width = shape_hw
    mask = np.ones((height, width), dtype=bool)

    roi_left = calibration.get("roi_left")
    roi_right = calibration.get("roi_right")
    # Older calibration files may not store ROIs; fall back to border trim.
    if roi_left is not None and roi_right is not None:
        rl = np.asarray(roi_left).astype(int).reshape(-1)
        rr = np.asarray(roi_right).astype(int).reshape(-1)
        if rl.size == 4 and rr.size == 4 and rl[2] > 0 and rl[3] > 0 and rr[2] > 0 and rr[3] > 0:
            x0 = max(rl[0], rr[0]) + border
            y0 = max(rl[1], rr[1]) + border
            x1 = min(rl[0] + rl[2], rr[0] + rr[2]) - border
            y1 = min(rl[1] + rl[3], rr[1] + rr[3]) - border
            mask[:] = False
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = True
            return mask

    if border > 0:
        mask[:border, :] = False
        mask[-border:, :] = False
        mask[:, :border] = False
        mask[:, -border:] = False
    return mask


def get_depth_params(
    calibration: Optional[Dict[str, np.ndarray]] = None,
    k_txt_path: Optional[Path] = None,
    scale: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Return (K_scaled, baseline_m) for disparity-to-depth conversion."""
    if calibration is not None:
        k = scale_intrinsics(calibration["K_rect"], scale)
        baseline = float(calibration["baseline"])
        return k, baseline
    if k_txt_path is not None:
        k, baseline = load_k_txt(k_txt_path)
        return scale_intrinsics(k, scale), baseline
    raise ValueError("Provide calibration dict or K.txt path")
