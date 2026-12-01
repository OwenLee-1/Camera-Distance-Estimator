"""One-time stereo camera calibration for a fixed dual-camera mount.

Uses a printed US Letter checkerboard with 9x6 internal corners and nominal
25 mm squares by default. Measure the actual printed square size and pass
--square-mm with that value.

Wide-angle note:
  This script uses the standard OpenCV pinhole + radial/tangential distortion
  model. DJI O4 Pro lenses are wide-angle; if post-calibration vertical
  epipolar residual or edge RMS remains large, re-run with a fisheye model
  before trusting 8 m proximity estimates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from calibration import DEFAULT_FILE, write_k_txt

BOARD = (9, 6)  # internal corners, columns then rows


def object_points(square_size: float) -> np.ndarray:
    points = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    points[:, :2] = np.mgrid[0 : BOARD[0], 0 : BOARD[1]].T.reshape(-1, 2)
    return points * square_size


def find_corners(frame: np.ndarray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCornersSB(gray, BOARD)
    return corners if ok else None


def collect_pairs(left, right, count: int, square_size: float):
    objects, left_points, right_points = [], [], []
    size = None
    print(
        "Hold board still. SPACE saves a pair; Q cancels. "
        "Vary pose and position between saves."
    )
    while len(objects) < count:
        ok_l, l = left.read()
        ok_r, r = right.read()
        if not (ok_l and ok_r):
            raise RuntimeError("Could not read both streams")
        current_size = (l.shape[1], l.shape[0])
        if r.shape[:2] != l.shape[:2] or (size is not None and current_size != size):
            raise ValueError("Both streams must retain identical resolution")
        size = current_size
        a, b = find_corners(l), find_corners(r)
        for name, frame, corners in (("Left", l, a), ("Right", r, b)):
            preview = frame.copy()
            if corners is not None:
                cv2.drawChessboardCorners(preview, BOARD, corners, True)
            cv2.putText(
                preview,
                f"{len(objects)}/{count} | SPACE to save",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.imshow(name, preview)
        key = cv2.waitKey(1) & 255
        if key == ord("q"):
            raise KeyboardInterrupt
        if key == 32 and a is not None and b is not None:
            objects.append(object_points(square_size))
            left_points.append(a)
            right_points.append(b)
            print(f"Saved pair {len(objects)}/{count}")
        elif key == 32:
            print("Board must be visible in both cameras")
    return objects, left_points, right_points, size


def calibrate(objects, left_points, right_points, size):
    rms_l, kl, dl, _, _ = cv2.calibrateCamera(objects, left_points, size, None, None)
    rms_r, kr, dr, _, _ = cv2.calibrateCamera(objects, right_points, size, None, None)
    rms, kl, dl, kr, dr, R, T, E, F = cv2.stereoCalibrate(
        objects,
        left_points,
        right_points,
        kl,
        dl,
        kr,
        dr,
        size,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    r1, r2, p1, p2, Q, roi1, roi2 = cv2.stereoRectify(
        kl, dl, kr, dr, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    if abs(p2[1, 3]) > abs(p2[0, 3]) or p2[0, 3] >= 0:
        raise ValueError("Expected horizontal stereo with physical left camera first")
    lx, ly = cv2.initUndistortRectifyMap(kl, dl, r1, p1, size, cv2.CV_32FC1)
    rx, ry = cv2.initUndistortRectifyMap(kr, dr, r2, p2, size, cv2.CV_32FC1)
    errors = []
    for a, b in zip(left_points, right_points):
        aa = cv2.undistortPoints(a, kl, dl, R=r1, P=p1)
        bb = cv2.undistortPoints(b, kr, dr, R=r2, P=p2)
        errors.extend(np.abs(aa[:, 0, 1] - bb[:, 0, 1]))
    print(f"RMS pixels: left={rms_l:.3f}, right={rms_r:.3f}, stereo={rms:.3f}")
    print(
        f"Rectified vertical residual: median={np.median(errors):.3f}, "
        f"95th percentile={np.percentile(errors, 95):.3f} px (training pairs)"
    )
    baseline = float(-p2[0, 3] / p2[0, 0])
    print(f"Baseline: {baseline:.4f} m; rectified fx: {p1[0, 0]:.2f} px")
    return dict(
        K_left=kl,
        K_right=kr,
        D_left=dl,
        D_right=dr,
        R=R,
        T=T,
        P_left=p1,
        P_right=p2,
        Q=Q,
        K_rect=p1[:3, :3],
        baseline=baseline,
        image_size=size,
        map_left_x=lx,
        map_left_y=ly,
        map_right_x=rx,
        map_right_y=ry,
        roi_left=np.array(roi1, dtype=np.int32),
        roi_right=np.array(roi2, dtype=np.int32),
        rms_left=rms_l,
        rms_right=rms_r,
        rms_stereo=rms,
        vertical_error_p95=np.percentile(errors, 95),
    )


def source_arg(value: str):
    return int(value) if value.isdecimal() else value


def main():
    parser = argparse.ArgumentParser(
        description="One-time stereo calibration for the obstacle monitor"
    )
    parser.add_argument("--left", type=source_arg, default=0)
    parser.add_argument("--right", type=source_arg, default=1)
    parser.add_argument("--pairs", type=int, default=35)
    parser.add_argument("--square-mm", type=float, default=25.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_FILE)
    args = parser.parse_args()
    if args.pairs < 15 or args.square_mm <= 0:
        parser.error("Use at least 15 pairs and a positive measured square size")
    left = cv2.VideoCapture(args.left)
    right = cv2.VideoCapture(args.right)
    try:
        if not left.isOpened() or not right.isOpened():
            raise RuntimeError("Could not open both cameras")
        data = calibrate(
            *collect_pairs(left, right, args.pairs, args.square_mm / 1000.0)
        )
        np.savez(args.output, **data)
        write_k_txt(args.output.with_name("K.txt"), data["K_rect"], data["baseline"])
        print("Saved calibration and NVIDIA K.txt. Verify against measured distances before flight use.")
    finally:
        left.release()
        right.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
