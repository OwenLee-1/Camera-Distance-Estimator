"""Backward-compatible alias for calibration.py.

Prefer: `from calibration import load_calibration, rectify_frames`.
"""

from calibration import (  # noqa: F401
    DEFAULT_FILE,
    DEFAULT_K_TXT,
    get_depth_params,
    load_calibration,
    load_k_txt,
    rectify_frames,
    scale_intrinsics,
    valid_rectified_mask,
    write_k_txt,
)
