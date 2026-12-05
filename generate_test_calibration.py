"""Generate a temporary synthetic stereo calibration for software checks.

TEST ONLY — UNCALIBRATED.

This is not a measured calibration and it does not replace calibration_setup.py.
It builds a placeholder geometry so the live application can be exercised before
a physical checkerboard calibration exists. Distance values produced with these
files are not accurate and must not be used for flight safety decisions.

Assumptions
-----------
- Two DJI O4 Pro cameras, camera 1 left and camera 2 right.
- Parallel optical axes (identity relative rotation).
- Identical pinhole intrinsics from a horizontal field of view (default 110 deg).
- Square pixels, principal point at the image center, zero lens distortion.
- OpenCV left-to-right translation T = [-baseline, 0, 0] meters (default 0.095 m).

The image size is read from one frame of each RTSP stream unless --width and
--height are both given. Files are written only under a separate directory
(default: test_calibration/) and the script refuses to overwrite the real
calibration_data.npz or K.txt used by calibration_setup.py.

Generate, then run the live monitor (PowerShell):

    python generate_test_calibration.py
    python main.py --mode live --backend sgbm --left rtsp://169.254.230.161:554/video --right rtsp://169.254.199.113:554/video --calibration test_calibration\\calibration_data.npz --k-txt test_calibration\\K.txt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from calibration import (
    TEST_ONLY_LABEL,
    k_txt_test_label,
    load_calibration,
    load_k_txt,
    rectify_frames,
    synthetic_test_label,
    write_k_txt,
)

LEFT_URL = "rtsp://169.254.230.161:554/video"
RIGHT_URL = "rtsp://169.254.199.113:554/video"
BASELINE_M = 0.095
DEFAULT_HFOV_DEG = 110.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "test_calibration"
REAL_NPZ = Path(__file__).resolve().parent / "calibration_data.npz"
REAL_K_TXT = Path(__file__).resolve().parent / "K.txt"

NOTES = (
    "TEST ONLY — UNCALIBRATED. Synthetic placeholder for end-to-end software "
    "checks before a physical checkerboard calibration. Assumes parallel optical "
    "axes, identical intrinsics from a horizontal field of view, zero lens "
    "distortion, an identity relative rotation, and left-to-right translation "
    "[-baseline, 0, 0] m. Depth measurements are not accurate and must not be "
    "used for flight safety decisions."
)


def estimate_intrinsics(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """Pinhole K from horizontal FOV. Square pixels, principal point at center.

    fx = (width / 2) / tan(hfov / 2), fy = fx.
    """
    if width < 2 or height < 2:
        raise ValueError(f"Image size must be at least 2x2, got {width}x{height}")
    if not 1.0 < float(hfov_deg) < 179.0:
        raise ValueError(f"Horizontal FOV must be between 1 and 179 degrees, got {hfov_deg}")
    fx = (float(width) / 2.0) / np.tan(np.deg2rad(float(hfov_deg) / 2.0))
    return np.array(
        [
            [fx, 0.0, float(width) / 2.0],
            [0.0, fx, float(height) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_synthetic_calibration(
    width: int,
    height: int,
    *,
    baseline_m: float = BASELINE_M,
    hfov_deg: float = DEFAULT_HFOV_DEG,
) -> dict:
    """Build OpenCV rectification maps for an ideal parallel stereo pair.

    The returned dict uses the same keys as calibration_setup.py, plus a
    test-only label the application displays with every depth measurement.
    """
    baseline_m = float(baseline_m)
    if baseline_m <= 0.0 or not np.isfinite(baseline_m):
        raise ValueError(f"Baseline must be a positive finite length in meters, got {baseline_m}")

    image_size = (int(width), int(height))
    k = estimate_intrinsics(image_size[0], image_size[1], hfov_deg)
    distortion = np.zeros((5, 1), dtype=np.float64)
    relative_r = np.eye(3, dtype=np.float64)
    # OpenCV maps a point in the left camera to the right camera with Xr = R Xl + T.
    # The right camera sits +baseline along left-camera +X, so T = [-baseline, 0, 0].
    relative_t = np.array([[-baseline_m], [0.0], [0.0]], dtype=np.float64)

    r1, r2, p1, p2, q, roi1, roi2 = cv2.stereoRectify(
        k,
        distortion,
        k,
        distortion,
        image_size,
        relative_r,
        relative_t,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    if abs(p2[1, 3]) > abs(p2[0, 3]) or p2[0, 3] >= 0:
        raise ValueError(
            "Rectification did not produce a horizontal left-to-right stereo pair"
        )
    rectified_baseline = float(-p2[0, 3] / p2[0, 0])
    if (
        not np.isfinite(rectified_baseline)
        or abs(rectified_baseline - baseline_m) / baseline_m > 1e-4
    ):
        raise ValueError(
            f"Rectified baseline {rectified_baseline:.6f} m does not match "
            f"the requested {baseline_m:.6f} m"
        )

    map_left_x, map_left_y = cv2.initUndistortRectifyMap(
        k, distortion, r1, p1, image_size, cv2.CV_32FC1
    )
    map_right_x, map_right_y = cv2.initUndistortRectifyMap(
        k, distortion, r2, p2, image_size, cv2.CV_32FC1
    )
    # No checkerboard observations exist, so quality metrics are undefined.
    unmeasured = np.float64(np.nan)
    return dict(
        K_left=k,
        K_right=k.copy(),
        D_left=distortion,
        D_right=distortion.copy(),
        R=relative_r,
        T=relative_t,
        R1=np.asarray(r1, dtype=np.float64),
        R2=np.asarray(r2, dtype=np.float64),
        P_left=np.asarray(p1, dtype=np.float64),
        P_right=np.asarray(p2, dtype=np.float64),
        Q=np.asarray(q, dtype=np.float64),
        K_rect=np.asarray(p1[:3, :3], dtype=np.float64),
        baseline=rectified_baseline,
        baseline_nominal_m=np.float64(baseline_m),
        image_size=np.array(image_size, dtype=np.int32),
        map_left_x=map_left_x,
        map_left_y=map_left_y,
        map_right_x=map_right_x,
        map_right_y=map_right_y,
        roi_left=np.array(roi1, dtype=np.int32),
        roi_right=np.array(roi2, dtype=np.int32),
        rms_left=unmeasured,
        rms_right=unmeasured,
        rms_stereo=unmeasured,
        vertical_error_p95=unmeasured,
        hfov_deg=np.float64(hfov_deg),
        test_only=np.array(True),
        label=np.array(TEST_ONLY_LABEL),
        calibration_source=np.array("synthetic_placeholder"),
        notes=np.array(NOTES),
    )


def resolve_output_dir(path: Path) -> Path:
    """Accept a separate directory and refuse the real calibration filenames."""
    output_dir = Path(path).expanduser().resolve()
    npz_path = (output_dir / "calibration_data.npz").resolve()
    k_path = (output_dir / "K.txt").resolve()
    real_npz = REAL_NPZ.resolve()
    real_k = REAL_K_TXT.resolve()
    if output_dir == REAL_NPZ.parent.resolve() or npz_path == real_npz or k_path == real_k:
        raise ValueError(
            "Refusing to write synthetic calibration over the real calibration files "
            f"({real_npz.name} and {real_k.name} in {real_npz.parent}). "
            "Use a separate directory such as test_calibration/."
        )
    return output_dir


def save_test_calibration(output_dir: Path, data: dict) -> tuple[Path, Path]:
    """Write calibration_data.npz and K.txt, then load them back to confirm."""
    output_dir = resolve_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "calibration_data.npz"
    k_path = output_dir / "K.txt"
    np.savez(npz_path, **data)
    write_k_txt(k_path, data["K_rect"], float(data["baseline"]))
    with k_path.open("a", encoding="utf-8") as handle:
        handle.write(f"# {TEST_ONLY_LABEL}\n")
        handle.write(
            "# Synthetic placeholder for software checks only. "
            "Not a measured stereo calibration. "
            "Do not use these distances for flight safety decisions.\n"
        )
    try:
        _verify_written(npz_path, k_path, data)
    except Exception:
        npz_path.unlink(missing_ok=True)
        k_path.unlink(missing_ok=True)
        raise
    return npz_path, k_path


def _verify_written(npz_path: Path, k_path: Path, data: dict) -> None:
    loaded = load_calibration(npz_path)
    width, height = loaded["image_size"]
    expected_size = tuple(int(v) for v in np.asarray(data["image_size"]).reshape(-1))
    if (width, height) != expected_size:
        raise ValueError(f"Saved image_size {loaded['image_size']} != {expected_size}")
    if synthetic_test_label(loaded) != TEST_ONLY_LABEL:
        raise ValueError("Saved calibration is missing the TEST ONLY — UNCALIBRATED label")
    k_txt, baseline_txt = load_k_txt(k_path)
    if abs(float(loaded["baseline"]) - baseline_txt) > 1e-9:
        raise ValueError("K.txt baseline does not match calibration_data.npz")
    if not np.allclose(k_txt, loaded["K_rect"]):
        raise ValueError("K.txt intrinsics do not match calibration_data.npz")
    if k_txt_test_label(k_path) != TEST_ONLY_LABEL:
        raise ValueError("K.txt is missing the TEST ONLY — UNCALIBRATED label")
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    left_r, right_r = rectify_frames(blank, blank.copy(), loaded)
    if left_r.shape != blank.shape or right_r.shape != blank.shape:
        raise ValueError("Rectification maps did not preserve the captured image size")


def read_stream_size(url: str, attempts: int = 30) -> tuple[int, int]:
    """Return (width, height) from a decoded RTSP frame.

    Opens the stream the same way as test_streams.py (OpenCV FFmpeg, default
    transport). Link-local cameras sometimes miss the first connection, so the
    open is retried before reading frames.
    """
    last_error = f"Could not open RTSP stream: {url}"
    for open_try in range(3):
        capture = cv2.VideoCapture()
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            capture.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000)
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        opened = capture.open(url, cv2.CAP_FFMPEG)
        try:
            if not opened or not capture.isOpened():
                last_error = f"Could not open RTSP stream: {url}"
            else:
                for _ in range(max(1, int(attempts))):
                    ok, frame = capture.read()
                    if not ok or frame is None or frame.size == 0:
                        continue
                    height, width = int(frame.shape[0]), int(frame.shape[1])
                    if width >= 2 and height >= 2:
                        return width, height
                last_error = f"No video frame received from: {url}"
        finally:
            capture.release()
        if open_try < 2:
            print(f"Retrying {url} ({last_error})")
            time.sleep(1.0)
    raise RuntimeError(last_error)


def _live_command(npz_path: Path, k_path: Path, left_url: str, right_url: str) -> str:
    return (
        "python main.py --mode live --backend sgbm "
        f"--left {left_url} --right {right_url} "
        f"--calibration {npz_path} --k-txt {k_path}"
    )


def _resolve_image_size(args: argparse.Namespace) -> tuple[int, int, str]:
    if args.width is None:
        print(f"Reading left camera (camera 1): {args.left_url}")
        width, height = read_stream_size(args.left_url, attempts=args.read_attempts)
        print(f"Left frame: {width}x{height}")
        print(f"Reading right camera (camera 2): {args.right_url}")
        right_w, right_h = read_stream_size(args.right_url, attempts=args.read_attempts)
        print(f"Right frame: {right_w}x{right_h}")
        if (width, height) != (right_w, right_h):
            raise RuntimeError(
                "Left and right resolutions differ: "
                f"left={width}x{height}, right={right_w}x{right_h}. "
                "Both streams must use the same image size."
            )
        return width, height, "rtsp_frame"

    width, height = int(args.width), int(args.height)
    print(
        "WARNING: image size came from --width/--height and was not read "
        f"from the RTSP streams ({width}x{height}). "
        "Rectification will reject live frames of any other size."
    )
    return width, height, "cli_override"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Write a temporary TEST ONLY — UNCALIBRATED stereo calibration. "
            "Does not run or modify calibration_setup.py."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples (PowerShell):\n"
            "  python generate_test_calibration.py\n"
            "  python main.py --mode live --backend sgbm "
            f"--left {LEFT_URL} --right {RIGHT_URL} "
            "--calibration test_calibration\\calibration_data.npz "
            "--k-txt test_calibration\\K.txt"
        ),
    )
    parser.add_argument("--left-url", default=LEFT_URL, help="Left camera (camera 1) RTSP URL")
    parser.add_argument("--right-url", default=RIGHT_URL, help="Right camera (camera 2) RTSP URL")
    parser.add_argument("--baseline-m", type=float, default=BASELINE_M)
    parser.add_argument(
        "--hfov-deg",
        type=float,
        default=DEFAULT_HFOV_DEG,
        help="Placeholder horizontal field of view in degrees (default 110)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Separate directory for the synthetic calibration_data.npz and K.txt",
    )
    parser.add_argument("--width", type=int, default=None, help="Skip RTSP and use this width")
    parser.add_argument("--height", type=int, default=None, help="Skip RTSP and use this height")
    parser.add_argument("--read-attempts", type=int, default=30)
    args = parser.parse_args(argv)

    if (args.width is None) ^ (args.height is None):
        parser.error("Pass both --width and --height, or neither to read the RTSP streams")

    print(TEST_ONLY_LABEL)
    print(NOTES)
    try:
        width, height, resolution_source = _resolve_image_size(args)
        data = build_synthetic_calibration(
            width,
            height,
            baseline_m=args.baseline_m,
            hfov_deg=args.hfov_deg,
        )
        data["resolution_source"] = np.array(resolution_source)
        data["left_url"] = np.array(args.left_url)
        data["right_url"] = np.array(args.right_url)
        npz_path, k_path = save_test_calibration(args.output_dir, data)
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"Image size: {width}x{height} ({resolution_source})")
    print(f"Horizontal FOV placeholder: {args.hfov_deg:.2f} deg")
    print(f"Rectified fx: {float(data['K_rect'][0, 0]):.3f} px")
    print(f"Baseline: {float(data['baseline']):.6f} m")
    print("Relative rotation: identity")
    print(f"Relative translation (m): [-{args.baseline_m:.6f}, 0, 0]")
    print(f"Wrote {npz_path}")
    print(f"Wrote {k_path}")
    print(TEST_ONLY_LABEL)
    print("Run the live application with:")
    print(_live_command(npz_path, k_path, args.left_url, args.right_url))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
