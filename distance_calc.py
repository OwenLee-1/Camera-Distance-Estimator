"""Fast-FoundationStereo inference and metric depth conversion.

APIs follow the locally cloned NVIDIA repository scripts/run_demo.py:
  - torch.load(model_path, map_location='cpu', weights_only=False)
  - model.args.valid_iters / model.args.max_disp
  - InputPadder(..., divis_by=32, force_square=False)
  - model.forward(..., iters=..., test_mode=True, optimize_build_volume='pytorch1')
  - RGB float tensors shaped (1, 3, H, W), values in approximately [0, 255]
  - depth = fx * baseline / disparity

The model is loaded once at startup and reused. Frames stay in memory.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

repo_path = Path(__file__).resolve().parent / "Fast-FoundationStereo"
sys.path.insert(0, str(repo_path))

# Torch / NVIDIA imports are deferred inside functions that need them so that
# macOS unit tests for unrelated modules do not require CUDA packages.


@dataclass
class InferenceResult:
    depth_m: np.ndarray
    disparity: np.ndarray
    inference_ms: float
    input_hw: Tuple[int, int]
    gpu_mem_alloc_mb: Optional[float]
    gpu_mem_reserved_mb: Optional[float]


def _import_torch_stack():
    import torch
    from core.utils.utils import InputPadder
    from Utils import AMP_DTYPE

    return torch, InputPadder, AMP_DTYPE


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def initialize_model(
    model_path: Optional[Path] = None,
    valid_iters: int = 8,
    max_disp: int = 192,
    require_cuda: bool = True,
):
    """Load the serialized Fast-FoundationStereo model once."""
    torch, _, _ = _import_torch_stack()

    if model_path is None:
        model_path = (
            repo_path / "weights" / "23-36-37" / "model_best_bp2_serialize.pth"
        )
    model_path = Path(model_path)

    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not available. Fast-FoundationStereo inference requires "
            "CUDA on the Windows ground computer. Use --mode synthetic or unit "
            "tests on macOS for pipeline development without the network."
        )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {model_path}. Download research "
            "checkpoints into Fast-FoundationStereo/weights/ (see README)."
        )

    model = torch.load(str(model_path), map_location="cpu", weights_only=False)
    model.args.valid_iters = int(valid_iters)
    model.args.max_disp = int(max_disp)
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    return model


def convert_frame(frame: np.ndarray, device):
    """BGR OpenCV frame -> RGB torch tensor (1,3,H,W) float on device.

    Matches NVIDIA run_demo.py preprocessing: RGB order, float tensor, no
    explicit /255 normalization (network expects ~0-255 scale imagery).
    """
    torch, _, _ = _import_torch_stack()

    if frame is None:
        raise ValueError("convert_frame received None")
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 image, got shape {getattr(frame, 'shape', None)}")

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb[..., :3])
    tensor = torch.as_tensor(rgb).to(device=device, dtype=torch.float32)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    return tensor


def _gpu_mem_stats(torch_mod) -> Tuple[Optional[float], Optional[float]]:
    if not torch_mod.cuda.is_available():
        return None, None
    alloc = torch_mod.cuda.memory_allocated() / (1024.0 ** 2)
    reserved = torch_mod.cuda.memory_reserved() / (1024.0 ** 2)
    return alloc, reserved


def disparity_to_depth(
    disparity: np.ndarray,
    fx: float,
    baseline: float,
    remove_invisible: bool = True,
) -> np.ndarray:
    """Convert disparity (pixels) to forward camera-axis depth Z in meters.

    Z = (fx * baseline) / disparity

    Invalid / non-positive disparity, non-finite values, and (optionally)
    left-occluded samples where x - d < 0 are set to NaN. Missing depth must
    never be treated as clear airspace by callers.
    """
    disparity = np.asarray(disparity, dtype=np.float32)
    height, width = disparity.shape[:2]
    invalid = ~np.isfinite(disparity) | (disparity <= 0)

    if remove_invisible:
        xs = np.arange(width, dtype=np.float32)[None, :]
        invalid = invalid | ((xs - disparity) < 0)

    depth = np.full((height, width), np.nan, dtype=np.float32)
    valid = ~invalid
    if np.any(valid):
        depth[valid] = (float(fx) * float(baseline)) / disparity[valid]
    return depth


def resize_stereo_pair(
    left: np.ndarray,
    right: np.ndarray,
    scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize stereo pair for inference; scale must be applied to K as well."""
    if scale == 1.0:
        return left, right
    if scale <= 0:
        raise ValueError("scale must be positive")
    width = max(1, int(round(left.shape[1] * scale)))
    height = max(1, int(round(left.shape[0] * scale)))
    left_r = cv2.resize(left, (width, height), interpolation=cv2.INTER_AREA)
    right_r = cv2.resize(right, (width, height), interpolation=cv2.INTER_AREA)
    return left_r, right_r


def analyze_frame(
    model,
    left: np.ndarray,
    right: np.ndarray,
    k: np.ndarray,
    baseline: float,
    scale: float = 1.0,
    remove_invisible: bool = True,
    use_amp: bool = True,
    hierarchical: bool = False,
) -> InferenceResult:
    """Run stereo inference and return metric forward depth (meters).

    Parameters
    ----------
    k : (3,3) intrinsic matrix already scaled for the inference resolution
        if scale != 1 (caller should use calibration.scale_intrinsics).
    baseline : stereo baseline in meters.
    """
    torch, InputPadder, AMP_DTYPE = _import_torch_stack()

    if left is None or right is None:
        raise ValueError("analyze_frame received empty frame")
    if left.shape != right.shape:
        raise ValueError(
            f"Stereo frame dimensions do not match: {left.shape} vs {right.shape}"
        )

    left_in, right_in = resize_stereo_pair(left, right, scale)
    height, width = left_in.shape[:2]

    # If caller passed unscaled K with scale!=1, focal length would be wrong.
    # Documented contract: k must already match left_in resolution.
    fx = float(np.asarray(k, dtype=np.float64).reshape(3, 3)[0, 0])
    if fx <= 0 or baseline <= 0:
        raise ValueError(f"Invalid fx/baseline: fx={fx}, baseline={baseline}")

    device = next(model.parameters()).device
    left_t = convert_frame(left_in, device)
    right_t = convert_frame(right_in, device)

    padder = InputPadder(left_t.shape, divis_by=32, force_square=False)
    left_t, right_t = padder.pad(left_t, right_t)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    try:
        with torch.inference_mode():
            amp_enabled = bool(use_amp and device.type == "cuda")
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=AMP_DTYPE):
                if hierarchical:
                    disparity_t = model.run_hierachical(
                        left_t,
                        right_t,
                        iters=model.args.valid_iters,
                        test_mode=True,
                        small_ratio=0.5,
                    )
                else:
                    disparity_t = model.forward(
                        left_t,
                        right_t,
                        iters=model.args.valid_iters,
                        test_mode=True,
                        optimize_build_volume="pytorch1",
                    )
        if device.type == "cuda":
            torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Stereo inference failed: {exc}") from exc

    inference_ms = (time.perf_counter() - t0) * 1000.0
    disparity_t = padder.unpad(disparity_t.float())
    disparity = disparity_t.detach().cpu().numpy().reshape(height, width)
    disparity = np.clip(disparity, 0, None).astype(np.float32)

    depth = disparity_to_depth(
        disparity, fx=fx, baseline=baseline, remove_invisible=remove_invisible
    )
    alloc_mb, reserved_mb = _gpu_mem_stats(torch)

    return InferenceResult(
        depth_m=depth,
        disparity=disparity,
        inference_ms=inference_ms,
        input_hw=(height, width),
        gpu_mem_alloc_mb=alloc_mb,
        gpu_mem_reserved_mb=reserved_mb,
    )


def make_synthetic_depth(
    height: int,
    width: int,
    obstacle_distance_m: float,
    obstacle_center: Tuple[float, float] = (0.5, 0.5),
    obstacle_radius_px: int = 40,
    background_m: float = 25.0,
) -> np.ndarray:
    """Synthetic forward-depth map for obstacle-filter testing without CUDA."""
    depth = np.full((height, width), float(background_m), dtype=np.float32)
    cy = int(obstacle_center[1] * height)
    cx = int(obstacle_center[0] * width)
    yy, xx = np.ogrid[:height, :width]
    disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= obstacle_radius_px ** 2
    depth[disk] = float(obstacle_distance_m)
    return depth
