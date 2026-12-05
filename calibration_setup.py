"""Stereo camera calibration for a fixed dual-camera mount.

Uses a printed checkerboard (default 9x6 internal corners, nominal 25 mm
squares). Measure the actual printed square size and pass --square-mm.

Workflow
--------
- ``--auto`` : save when the board is steady in both views (SPACE still works)
- Each pair is checkpointed to ``calibration_progress.npz``
- ``--resume`` : continue capturing toward a higher ``--pairs`` target
- ``--from-progress`` : solve from the checkpoint without opening cameras
- Launchers: ``Launch_Calibration.bat``, ``Launch_Calibration_Resume.bat``

Wide-angle note:
  Uses the standard OpenCV pinhole + radial/tangential distortion model.
  DJI O4 Pro lenses are wide-angle; if post-calibration vertical epipolar
  residual or edge RMS remains large, consider a fisheye model before
  trusting 8 m proximity estimates.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np

from calibration import DEFAULT_FILE, write_k_txt
from functions import silence_ffmpeg_spam

BOARD = (9, 6)  # internal corners, columns then rows
# Common printed boards: people often count squares (9x6 squares => 8x5 corners).
COMMON_BOARDS = (
    (9, 6),
    (6, 9),
    (8, 5),
    (5, 8),
    (8, 6),
    (6, 8),
    (7, 5),
    (5, 7),
    (10, 7),
    (7, 10),
)
# Live preview detection runs on a downscaled gray image so RTSP does not backlog.
PREVIEW_DETECT_SCALE = 0.28
# Full-res RTSP frames (esp. wide-angle + H.264) detect more reliably mid-scale,
# then cornerSubPix refines on the original gray image.
SAVE_DETECT_SCALE = 0.5
DISPLAY_MAX_WIDTH = 960
MIN_PAIRS = 5  # rough / low-quality stereo is allowed; more pairs = better
DEFAULT_PROGRESS = Path(__file__).with_name("calibration_progress.npz")
_SUBPIX_CRITERIA = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    40,
    0.001,
)


def object_points(square_size: float, board: tuple[int, int] = BOARD) -> np.ndarray:
    points = np.zeros((board[0] * board[1], 3), np.float32)
    points[:, :2] = np.mgrid[0 : board[0], 0 : board[1]].T.reshape(-1, 2)
    return points * square_size


def _prepare_gray(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Uneven lighting / mild compression blotches hurt corner finders; CLAHE helps.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _resize_gray(gray: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return gray
    width = max(1, int(round(gray.shape[1] * scale)))
    height = max(1, int(round(gray.shape[0] * scale)))
    return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)


def _detect_on_gray(gray: np.ndarray, board: tuple[int, int], exhaustive: bool):
    """Try OpenCV checkers; return float32 corners or None.

    Preview (exhaustive=False) uses only the classic finder with FAST_CHECK so
    the RTSP loop stays realtime. Save path tries SB + classic thoroughly.
    """
    if exhaustive:
        sb_flags = 0
        for name in ("CALIB_CB_EXHAUSTIVE", "CALIB_CB_ACCURACY", "CALIB_CB_NORMALIZE_IMAGE"):
            sb_flags |= int(getattr(cv2, name, 0))
        try:
            ok, corners = cv2.findChessboardCornersSB(gray, board, flags=sb_flags)
            if ok and corners is not None:
                return corners.astype(np.float32)
        except cv2.error:
            pass

    classic_flags = int(
        getattr(cv2, "CALIB_CB_ADAPTIVE_THRESH", 0)
        | getattr(cv2, "CALIB_CB_NORMALIZE_IMAGE", 0)
    )
    if not exhaustive:
        classic_flags |= int(getattr(cv2, "CALIB_CB_FAST_CHECK", 0))
    ok, corners = cv2.findChessboardCorners(gray, board, classic_flags)
    if ok and corners is not None:
        return corners.astype(np.float32)

    if exhaustive:
        ok, corners = cv2.findChessboardCorners(gray, board)
        if ok and corners is not None:
            return corners.astype(np.float32)
    return None


def find_corners(
    frame: np.ndarray,
    scale: float = 1.0,
    board: tuple[int, int] = BOARD,
    refine: bool = True,
    exhaustive: bool | None = None,
):
    """Detect checkerboard corners.

    ``scale`` < 1 runs detection on a downscaled image (live preview). For
    full-resolution saves, detection still uses a mid-scale search then
    ``cornerSubPix`` on the full gray frame — more reliable on H.264 / wide-angle.
    """
    detect_scale = float(scale)
    # Preview: skip CLAHE (expensive every frame). Save path keeps it.
    if detect_scale < 0.999 and exhaustive is False:
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray_full = _prepare_gray(frame)

    if detect_scale >= 0.999 and min(gray_full.shape[:2]) >= 720:
        detect_scale = SAVE_DETECT_SCALE

    if exhaustive is None:
        exhaustive = detect_scale >= SAVE_DETECT_SCALE - 1e-6

    work = _resize_gray(gray_full, detect_scale)
    corners = _detect_on_gray(work, board, exhaustive=bool(exhaustive))
    if corners is None:
        return None

    if detect_scale != 1.0:
        corners = corners.astype(np.float32) / float(detect_scale)

    if refine:
        # Refine on equalized full-res gray when we only built plain gray above.
        refine_gray = gray_full if detect_scale >= 0.999 else _prepare_gray(frame)
        try:
            corners = cv2.cornerSubPix(
                refine_gray,
                corners,
                (11, 11),
                (-1, -1),
                _SUBPIX_CRITERIA,
            )
        except cv2.error:
            pass
    return corners


def board_orientation_hint(frame: np.ndarray, board: tuple[int, int] = BOARD) -> str:
    """If the expected board fails but another common size works, tell the user."""
    for candidate in COMMON_BOARDS:
        if candidate == board:
            continue
        hit = find_corners(
            frame,
            scale=PREVIEW_DETECT_SCALE,
            board=candidate,
            refine=False,
            exhaustive=False,
        )
        if hit is not None:
            return (
                f"Detected a {candidate[0]}x{candidate[1]} board instead of "
                f"{board[0]}x{board[1]}. Relaunch with --board {candidate[0]},{candidate[1]} "
                "or keep holding — auto-guess may switch."
            )
    return ""


def guess_board_size(frame_l: np.ndarray, frame_r: np.ndarray) -> tuple[int, int] | None:
    """Try common internal-corner sizes; return first that works in BOTH views."""
    for candidate in COMMON_BOARDS:
        a = find_corners(
            frame_l,
            scale=PREVIEW_DETECT_SCALE,
            board=candidate,
            refine=False,
            exhaustive=False,
        )
        b = find_corners(
            frame_r,
            scale=PREVIEW_DETECT_SCALE,
            board=candidate,
            refine=False,
            exhaustive=False,
        )
        if a is not None and b is not None:
            return candidate
    return None


def read_latest(cap: cv2.VideoCapture, flush_grabs: int = 3):
    """Drop queued RTSP frames and return the newest decoded image.

    Keep flush small: heavy flushing + slow detection makes the decoder fall
    further behind and worsens H.264/RTP errors on Cosmostreamer links.
    """
    if cap is None or not cap.isOpened():
        return False, None
    # grab() is cheaper than read(); flush the decoder queue, then decode once.
    grabbed = False
    for _ in range(max(1, int(flush_grabs))):
        if not cap.grab():
            break
        grabbed = True
    if not grabbed:
        return cap.read()
    return cap.retrieve()


def _display_frame(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= DISPLAY_MAX_WIDTH:
        return frame
    scale = DISPLAY_MAX_WIDTH / float(w)
    return cv2.resize(
        frame,
        (DISPLAY_MAX_WIDTH, max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _corner_mean(corners: np.ndarray) -> np.ndarray:
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    return pts.mean(axis=0)


def _corner_motion(prev: np.ndarray | None, corners: np.ndarray) -> float:
    """Mean per-corner pixel motion vs previous preview detection."""
    if prev is None:
        return float("inf")
    a = np.asarray(prev, dtype=np.float32).reshape(-1, 2)
    b = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    if a.shape != b.shape:
        return float("inf")
    return float(np.linalg.norm(a - b, axis=1).mean())


def _pose_gap(last_mean: np.ndarray | None, corners: np.ndarray) -> float:
    """Distance between board centers (pixels) vs last saved pair."""
    if last_mean is None:
        return float("inf")
    return float(np.linalg.norm(_corner_mean(corners) - last_mean))


def save_progress(
    path: Path,
    *,
    objects: list,
    left_points: list,
    right_points: list,
    size: tuple[int, int] | None,
    board: tuple[int, int],
    square_size: float,
) -> None:
    """Persist captured corner pairs so a session can resume after shutdown."""
    if not objects or size is None:
        return
    path = Path(path)
    np.savez(
        path,
        objects=np.asarray(objects, dtype=np.float32),
        left_points=np.asarray(left_points, dtype=np.float32),
        right_points=np.asarray(right_points, dtype=np.float32),
        image_size=np.asarray(size, dtype=np.int32),
        board=np.asarray(board, dtype=np.int32),
        square_size=np.asarray([square_size], dtype=np.float64),
        pair_count=np.asarray([len(objects)], dtype=np.int32),
    )
    print(f"Progress saved: {len(objects)} pairs → {path}")


def load_progress(path: Path):
    """Load previously captured pairs. Returns (objects, left, right, size, board, square_m)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No calibration progress file: {path}")
    with np.load(path, allow_pickle=False) as data:
        objects = [np.asarray(p, dtype=np.float32) for p in data["objects"]]
        left_points = [np.asarray(p, dtype=np.float32) for p in data["left_points"]]
        right_points = [np.asarray(p, dtype=np.float32) for p in data["right_points"]]
        size_arr = np.asarray(data["image_size"]).astype(int).reshape(-1)
        board_arr = np.asarray(data["board"]).astype(int).reshape(-1)
        square_size = float(np.asarray(data["square_size"]).reshape(-1)[0])
    if size_arr.size != 2 or board_arr.size != 2:
        raise ValueError(f"Corrupt progress file: {path}")
    if not (len(objects) == len(left_points) == len(right_points) > 0):
        raise ValueError(f"Progress file has mismatched / empty pairs: {path}")
    size = (int(size_arr[0]), int(size_arr[1]))
    board = (int(board_arr[0]), int(board_arr[1]))
    print(
        f"Loaded {len(objects)} pairs from {path} "
        f"(board {board[0]}x{board[1]}, square {square_size * 1000:.2f} mm, "
        f"size {size[0]}x{size[1]})"
    )
    return objects, left_points, right_points, size, board, square_size


def _try_save_pair(
    save_l: np.ndarray,
    save_r: np.ndarray,
    *,
    board: tuple[int, int],
    square_size: float,
    objects: list,
    left_points: list,
    right_points: list,
    count: int,
    debug_dir: Path | None,
    quiet_fail: bool = False,
    progress_path: Path | None = None,
    image_size: tuple[int, int] | None = None,
) -> np.ndarray | None:
    """Run full detection and append on success. Returns left-corner mean or None."""
    if save_r.shape[:2] != save_l.shape[:2]:
        raise ValueError("Both streams must retain identical resolution")
    a_full = find_corners(save_l, scale=1.0, board=board, refine=True, exhaustive=True)
    b_full = find_corners(save_r, scale=1.0, board=board, refine=True, exhaustive=True)
    if a_full is not None and b_full is not None:
        objects.append(object_points(square_size, board=board))
        left_points.append(a_full)
        right_points.append(b_full)
        print(f"Saved pair {len(objects)}/{count}")
        if progress_path is not None and image_size is not None:
            save_progress(
                progress_path,
                objects=objects,
                left_points=left_points,
                right_points=right_points,
                size=image_size,
                board=board,
                square_size=square_size,
            )
        return _corner_mean(a_full)

    if quiet_fail:
        return None

    left_ok = a_full is not None
    right_ok = b_full is not None
    print(
        "Save failed — "
        f"left={'OK' if left_ok else 'NO BOARD'}, "
        f"right={'OK' if right_ok else 'NO BOARD'}. "
        "Hold still with the full board in BOTH views (flat, high contrast)."
    )
    if not left_ok:
        hint = board_orientation_hint(save_l, board=board)
        if hint:
            print(f"  Left:  {hint}")
    if not right_ok:
        hint = board_orientation_hint(save_r, board=board)
        if hint:
            print(f"  Right: {hint}")
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        n = len(objects) + 1
        cv2.imwrite(str(debug_dir / f"fail_{n:02d}_left.png"), save_l)
        cv2.imwrite(str(debug_dir / f"fail_{n:02d}_right.png"), save_r)
        print(f"  Wrote debug frames under {debug_dir}")
    return None


def collect_pairs(
    left,
    right,
    count: int,
    square_size: float,
    board: tuple[int, int] = BOARD,
    debug_dir: Path | None = None,
    auto: bool = False,
    stable_frames: int = 5,
    max_motion_px: float = 4.0,
    min_move_px: float = 25.0,
    guess_board: bool = True,
    progress_path: Path | None = DEFAULT_PROGRESS,
    resume: list | None = None,
):
    if resume is None:
        objects, left_points, right_points = [], [], []
        size = None
        last_saved_mean = None
    else:
        objects, left_points, right_points, size, board, square_size = resume
        last_saved_mean = _corner_mean(left_points[-1]) if left_points else None
        print(f"Resuming at {len(objects)}/{count} pairs.")

    board_locked = not guess_board or bool(objects)

    print(
        f"Looking for {board[0]}x{board[1]} internal corners "
        "(count inner intersections, not squares)."
    )
    if guess_board and not objects:
        print(
            "If that size never lights green, auto-guess will try common boards "
            "(8x5, 6x9, …) while you hold it in view."
        )
    if auto:
        print(
            "AUTO mode: slowly move the board through varied poses. "
            "Pause briefly when both windows are green — a pair saves itself."
        )
        print(
            f"Needs ~{stable_frames} steady frames (motion < {max_motion_px:.1f} px) "
            f"and >{min_move_px:.0f} px from the last save. SPACE still works; Q cancels."
        )
    else:
        print(
            "Hold board still. SPACE saves a pair; Q cancels. "
            "Vary pose and position between saves."
        )
        print(
            "Wait until BOTH windows say READY (green corners), then press SPACE."
        )
    print(f"Target: {count} pairs (lower count = faster, rougher calibration).")
    if progress_path is not None:
        print(f"Each pair is written to {progress_path} (safe to stop / overheat / resume).")
        print("Q = quit and keep progress. Later: --resume or --from-progress.")

    if len(objects) >= count:
        print(f"Already have {len(objects)}/{count} pairs — skipping capture.")
        return objects, left_points, right_points, size

    try:
        return _collect_pairs_loop(
            left,
            right,
            count=count,
            square_size=square_size,
            board=board,
            debug_dir=debug_dir,
            auto=auto,
            stable_frames=stable_frames,
            max_motion_px=max_motion_px,
            min_move_px=min_move_px,
            guess_board=guess_board,
            progress_path=progress_path,
            objects=objects,
            left_points=left_points,
            right_points=right_points,
            size=size,
            last_saved_mean=last_saved_mean,
            board_locked=board_locked,
        )
    except KeyboardInterrupt:
        if objects and size is not None and progress_path is not None:
            save_progress(
                progress_path,
                objects=objects,
                left_points=left_points,
                right_points=right_points,
                size=size,
                board=board,
                square_size=square_size,
            )
            print(
                f"Stopped with {len(objects)} pairs kept in {progress_path}. "
                f"Resume with --resume, or finish now with --from-progress "
                f"if you have at least {MIN_PAIRS}."
            )
        raise


def _collect_pairs_loop(
    left,
    right,
    *,
    count: int,
    square_size: float,
    board: tuple[int, int],
    debug_dir: Path | None,
    auto: bool,
    stable_frames: int,
    max_motion_px: float,
    min_move_px: float,
    guess_board: bool,
    progress_path: Path | None,
    objects: list,
    left_points: list,
    right_points: list,
    size: tuple[int, int] | None,
    last_saved_mean: np.ndarray | None,
    board_locked: bool,
):
    prev_a = prev_b = None
    stable_count = 0
    miss_frames = 0

    while len(objects) < count:
        ok_l, l = read_latest(left)
        ok_r, r = read_latest(right)
        if not (ok_l and ok_r) or l is None or r is None:
            raise RuntimeError("Could not read both streams")
        current_size = (l.shape[1], l.shape[0])
        if r.shape[:2] != l.shape[:2] or (size is not None and current_size != size):
            raise ValueError("Both streams must retain identical resolution")
        size = current_size

        # Fast preview detection only — keeps the RTSP loop realtime.
        a = find_corners(
            l, scale=PREVIEW_DETECT_SCALE, board=board, refine=False, exhaustive=False
        )
        b = find_corners(
            r, scale=PREVIEW_DETECT_SCALE, board=board, refine=False, exhaustive=False
        )

        both_ready = a is not None and b is not None
        if both_ready:
            miss_frames = 0
            board_locked = True
        else:
            miss_frames += 1
            # Every ~45 misses, probe other common board sizes (cheap preview scale).
            if guess_board and not board_locked and miss_frames % 45 == 0:
                guessed = guess_board_size(l, r)
                if guessed is not None and guessed != board:
                    board = guessed
                    board_locked = True
                    print(
                        f"Auto-switched board size to {board[0]}x{board[1]} "
                        "internal corners (both cameras)."
                    )
                    a = find_corners(
                        l,
                        scale=PREVIEW_DETECT_SCALE,
                        board=board,
                        refine=False,
                        exhaustive=False,
                    )
                    b = find_corners(
                        r,
                        scale=PREVIEW_DETECT_SCALE,
                        board=board,
                        refine=False,
                        exhaustive=False,
                    )
                    both_ready = a is not None and b is not None

        motion = 0.0
        pose_gap = 0.0
        if both_ready:
            motion = max(_corner_motion(prev_a, a), _corner_motion(prev_b, b))
            pose_gap = _pose_gap(last_saved_mean, a)
            if motion <= max_motion_px:
                stable_count += 1
            else:
                stable_count = 0
        else:
            stable_count = 0

        if both_ready:
            if not auto:
                status, color = "READY", (0, 255, 0)
            elif pose_gap < min_move_px and last_saved_mean is not None:
                status, color = "MOVE BOARD", (0, 255, 255)
            elif stable_count < stable_frames:
                status, color = f"HOLD {stable_count}/{stable_frames}", (0, 255, 255)
            else:
                status, color = "AUTO SAVE", (0, 255, 0)
        else:
            status, color = "NO BOARD", (0, 165, 255)

        mode_hint = "AUTO+SPACE" if auto else "SPACE=save"
        for name, frame, corners in (("Left", l, a), ("Right", r, b)):
            preview = frame.copy()
            if corners is not None:
                cv2.drawChessboardCorners(preview, board, corners, True)
            cv2.putText(
                preview,
                f"{len(objects)}/{count} | {board[0]}x{board[1]} | {status} | {mode_hint}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )
            cv2.imshow(name, _display_frame(preview))

        key = cv2.waitKey(1) & 255
        if key == ord("q"):
            raise KeyboardInterrupt

        want_save = key == 32
        if (
            auto
            and both_ready
            and stable_count >= stable_frames
            and pose_gap >= min_move_px
        ):
            want_save = True

        if want_save:
            # Prefer frames already on screen — re-flushing RTSP often corrupts saves.
            save_l, save_r = l, r
            if not both_ready:
                ok_l, save_l = read_latest(left, flush_grabs=4)
                ok_r, save_r = read_latest(right, flush_grabs=4)
                if not (ok_l and ok_r) or save_l is None or save_r is None:
                    print("Could not grab a pair for saving — retry")
                    continue

            mean = _try_save_pair(
                save_l,
                save_r,
                board=board,
                square_size=square_size,
                objects=objects,
                left_points=left_points,
                right_points=right_points,
                count=count,
                debug_dir=debug_dir,
                quiet_fail=auto and key != 32,
                progress_path=progress_path,
                image_size=size,
            )
            if mean is not None:
                last_saved_mean = mean
            # Reset stability so one pause cannot spam-save identical poses.
            stable_count = 0
            prev_a = prev_b = None
            continue

        prev_a, prev_b = a, b
    return objects, left_points, right_points, size


def _stereo_solve(objects, left_points, right_points, size):
    """Intrinsics + stereo + rectify for one left/right assignment."""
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
    return dict(
        rms_l=rms_l,
        rms_r=rms_r,
        rms=rms,
        kl=kl,
        dl=dl,
        kr=kr,
        dr=dr,
        R=R,
        T=T,
        r1=r1,
        r2=r2,
        p1=p1,
        p2=p2,
        Q=Q,
        roi1=roi1,
        roi2=roi2,
        left_points=left_points,
        right_points=right_points,
    )


def calibrate(objects, left_points, right_points, size):
    """Solve stereo geometry. Auto-swaps cameras if URLs were reversed."""
    solved = _stereo_solve(objects, left_points, right_points, size)
    p2 = solved["p2"]
    swapped = False

    # OpenCV expects the right camera to the right of left => P2[0,3] < 0.
    if p2[0, 3] >= 0 and abs(p2[0, 3]) >= abs(p2[1, 3]):
        print(
            "Detected swapped left/right streams — re-solving with cameras exchanged."
        )
        solved = _stereo_solve(objects, right_points, left_points, size)
        p2 = solved["p2"]
        swapped = True
        left_points = solved["left_points"]
        right_points = solved["right_points"]

    if abs(p2[1, 3]) > abs(p2[0, 3]):
        raise ValueError(
            "Stereo solve looks vertical, not side-by-side. "
            "Check that both cameras see the board and the mount is horizontal."
        )
    if p2[0, 3] >= 0:
        raise ValueError(
            "Could not get a left→right horizontal baseline. "
            "Try again with clearer pairs, or swap the --left/--right URLs."
        )

    kl, dl, kr, dr = solved["kl"], solved["dl"], solved["kr"], solved["dr"]
    r1, r2, p1 = solved["r1"], solved["r2"], solved["p1"]
    lx, ly = cv2.initUndistortRectifyMap(kl, dl, r1, p1, size, cv2.CV_32FC1)
    rx, ry = cv2.initUndistortRectifyMap(kr, dr, r2, p2, size, cv2.CV_32FC1)
    errors = []
    for a, b in zip(left_points, right_points):
        aa = cv2.undistortPoints(a, kl, dl, R=r1, P=p1).reshape(-1, 2)
        bb = cv2.undistortPoints(b, kr, dr, R=r2, P=p2).reshape(-1, 2)
        errors.extend(np.abs(aa[:, 1] - bb[:, 1]))
    print(
        f"RMS pixels: left={solved['rms_l']:.3f}, right={solved['rms_r']:.3f}, "
        f"stereo={solved['rms']:.3f}"
    )
    print(
        f"Rectified vertical residual: median={np.median(errors):.3f}, "
        f"95th percentile={np.percentile(errors, 95):.3f} px (training pairs)"
    )
    baseline = float(-p2[0, 3] / p2[0, 0])
    print(f"Baseline: {baseline:.4f} m; rectified fx: {p1[0, 0]:.2f} px")
    if swapped:
        print(
            "NOTE: --left/--right URLs look reversed vs the physical mount. "
            "Saved calibration sets cameras_swapped=1 so the live monitor keeps "
            "working with these SAME URLs. Optional cleanup later: swap the two "
            "IPs in config and re-calibrate so Left matches physical left."
        )
    # Rough 8-pair calibrations are often noisy; flag extreme baselines.
    if not (0.02 <= baseline <= 0.30):
        print(
            f"WARNING: baseline {baseline:.4f} m looks off for a ~95 mm mount. "
            "Distances will be unreliable — capture more varied pairs and re-run."
        )
    return dict(
        K_left=kl,
        K_right=kr,
        D_left=dl,
        D_right=dr,
        R=solved["R"],
        T=solved["T"],
        P_left=p1,
        P_right=p2,
        Q=solved["Q"],
        K_rect=p1[:3, :3],
        baseline=baseline,
        image_size=size,
        map_left_x=lx,
        map_left_y=ly,
        map_right_x=rx,
        map_right_y=ry,
        roi_left=np.array(solved["roi1"], dtype=np.int32),
        roi_right=np.array(solved["roi2"], dtype=np.int32),
        rms_left=solved["rms_l"],
        rms_right=solved["rms_r"],
        rms_stereo=solved["rms"],
        vertical_error_p95=np.percentile(errors, 95),
        cameras_swapped=np.array([int(swapped)], dtype=np.int32),
    )


def source_arg(value: str):
    return int(value) if value.isdecimal() else value


def _looks_like_network(source) -> bool:
    if not isinstance(source, str):
        return False
    lower = source.lower()
    return lower.startswith(
        ("rtsp://", "rtsps://", "http://", "https://", "udp://", "tcp://")
    )


def open_capture(source):
    """Open a camera index, file, or RTSP URL (FFMPEG for network streams)."""
    if _looks_like_network(source):
        # Prefer low-latency RTSP decode; still flush frames in read_latest().
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0",
        )
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(source)
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        try:
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000)
        except Exception:
            pass
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        try:
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
        except Exception:
            pass
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def parse_board(value: str) -> tuple[int, int]:
    parts = value.replace("x", ",").replace("X", ",").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Board must look like 9,6 or 9x6 (internal corners)")
    cols, rows = int(parts[0].strip()), int(parts[1].strip())
    if cols < 2 or rows < 2:
        raise argparse.ArgumentTypeError("Board needs at least 2x2 internal corners")
    return cols, rows


def main():
    silence_ffmpeg_spam()
    parser = argparse.ArgumentParser(
        description="One-time stereo calibration for the obstacle monitor"
    )
    parser.add_argument(
        "--left",
        type=source_arg,
        default="rtsp://169.254.230.161:554/video",
        help="Left camera (camera 1) index, file, or RTSP URL",
    )
    parser.add_argument(
        "--right",
        type=source_arg,
        default="rtsp://169.254.199.113:554/video",
        help="Right camera (camera 2) index, file, or RTSP URL",
    )
    parser.add_argument(
        "--pairs",
        type=int,
        default=8,
        help=f"Number of stereo pairs (default 8; minimum {MIN_PAIRS} for a rough calib)",
    )
    parser.add_argument("--square-mm", type=float, default=25.0)
    parser.add_argument(
        "--board",
        type=parse_board,
        default=BOARD,
        help="Internal corner counts as COLS,ROWS (default 9,6). "
        "Count intersections inside the grid, not the number of squares.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_FILE)
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=Path("calibration_debug"),
        help="Folder for failed SPACE capture frames (empty string disables)",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-save when the board is steady in both views and pose has moved",
    )
    parser.add_argument(
        "--stable-frames",
        type=int,
        default=5,
        help="Consecutive steady preview frames required before an auto-save (default 5)",
    )
    parser.add_argument(
        "--max-motion-px",
        type=float,
        default=4.0,
        help="Max mean corner motion (px) to count as steady (default 4.0)",
    )
    parser.add_argument(
        "--min-move-px",
        type=float,
        default=25.0,
        help="Min board-center move (px) from last save before auto will capture again",
    )
    parser.add_argument(
        "--no-guess-board",
        action="store_true",
        help="Do not auto-try common board sizes when detection fails",
    )
    parser.add_argument(
        "--progress",
        type=Path,
        default=DEFAULT_PROGRESS,
        help=f"Where to save/load capture progress (default {DEFAULT_PROGRESS.name})",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue capturing from --progress, then calibrate when target pairs reached",
    )
    parser.add_argument(
        "--from-progress",
        action="store_true",
        help="Skip cameras; calibrate only from saved --progress pairs (needs >= min pairs)",
    )
    args = parser.parse_args()
    if args.resume and args.from_progress:
        parser.error("Use only one of --resume or --from-progress")
    if args.pairs < MIN_PAIRS or args.square_mm <= 0:
        parser.error(
            f"Use at least {MIN_PAIRS} pairs and a positive measured square size"
        )
    if args.stable_frames < 1 or args.max_motion_px <= 0 or args.min_move_px < 0:
        parser.error("Invalid auto-capture thresholds")

    debug_dir = args.debug_dir
    if debug_dir is not None and str(debug_dir).strip() in ("", "-", "none", "None"):
        debug_dir = None
    progress_path = args.progress

    print("Physical stereo calibration")
    print(f"  Left:  {args.left}")
    print(f"  Right: {args.right}")
    print(f"  Pairs: {args.pairs}")
    print(f"  Board: {args.board[0]}x{args.board[1]} internal corners")
    print(f"  Square size: {args.square_mm} mm")
    print(f"  Auto capture: {'ON' if args.auto else 'OFF (SPACE only)'}")
    print(f"  Progress file: {progress_path}")
    print(f"  Output: {args.output}")

    def _write_outputs(data: dict) -> None:
        np.savez(args.output, **data)
        write_k_txt(args.output.with_name("K.txt"), data["K_rect"], data["baseline"])
        print()
        print(f"Saved {args.output}")
        print(f"Saved {args.output.with_name('K.txt')}")
        print(
            "Next: double-click Launch_Monitor.bat "
            "(or run main.py with --require-real-calibration)."
        )
        print("Verify distances against tape/laser before flight-test use.")

    if args.from_progress:
        objects, left_points, right_points, size, board, square_size = load_progress(
            progress_path
        )
        if len(objects) < MIN_PAIRS:
            raise SystemExit(
                f"Need at least {MIN_PAIRS} pairs to calibrate; "
                f"{progress_path} has {len(objects)}. Capture more with --resume."
            )
        print(f"Finishing calibration from {len(objects)} saved pairs (no cameras).")
        data = calibrate(objects, left_points, right_points, size)
        _write_outputs(data)
        return

    print("Open both RTSP streams, then show the board to both cameras.")
    print(
        "Note: occasional H.264/RTP decode warnings are normal on these links "
        "and are mostly silenced now — watch the Left/Right windows, not the console."
    )
    if args.auto:
        print("Move/pause the board; pairs save automatically when steady. Q = cancel.")
    else:
        print("SPACE = save when corners are green in BOTH windows. Q = cancel.")

    resume_payload = None
    if args.resume:
        resume_payload = list(load_progress(progress_path))
        # Prefer board/square from the progress file over CLI defaults.
        args.board = resume_payload[4]
        loaded_square = resume_payload[5]
        if abs(loaded_square - args.square_mm / 1000.0) > 1e-9:
            print(
                f"Using square size from progress file: {loaded_square * 1000:.2f} mm "
                f"(CLI had {args.square_mm} mm)."
            )

    left = open_capture(args.left)
    right = open_capture(args.right)
    try:
        if not left.isOpened() or not right.isOpened():
            raise RuntimeError(
                "Could not open both cameras. Check Cosmostreamer RTSP URLs / network, "
                "then retry. Tip: run test_streams.py first."
            )
        try:
            collected = collect_pairs(
                left,
                right,
                args.pairs,
                args.square_mm / 1000.0,
                board=args.board,
                debug_dir=debug_dir,
                auto=args.auto,
                stable_frames=args.stable_frames,
                max_motion_px=args.max_motion_px,
                min_move_px=args.min_move_px,
                guess_board=not args.no_guess_board,
                progress_path=progress_path,
                resume=resume_payload,
            )
        except KeyboardInterrupt:
            raise SystemExit(
                "Capture stopped. Progress kept if any pairs were saved. "
                "Cool down, then --resume or --from-progress."
            ) from None
        data = calibrate(*collected)
        _write_outputs(data)
    finally:
        left.release()
        right.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
