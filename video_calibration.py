"""Backward-compatible alias for calibration.py.

Prefer: `from calibration import load_calibration, rectify_frames`.
"""

from calibration import (  # noqa: F401
    DEFAULT_FILE,
    DEFAULT_K_TXT,
    TEST_ONLY_LABEL,
    get_depth_params,
    k_txt_test_label,
    load_calibration,
    load_k_txt,
    rectify_frames,
    scale_intrinsics,
    synthetic_test_label,
    valid_rectified_mask,
    write_k_txt,
)
