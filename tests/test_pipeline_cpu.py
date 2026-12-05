"""Hardware-independent unit tests (no CUDA required)."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibration import (  # noqa: E402
    TEST_ONLY_LABEL,
    load_calibration,
    load_k_txt,
    rectify_frames,
    scale_intrinsics,
    synthetic_test_label,
    valid_rectified_mask,
    write_k_txt,
)
from config import (  # noqa: E402
    DisplayConfig,
    LoggingConfig,
    ObstacleConfig,
    SgbmConfig,
    load_app_config,
)
from data_logger import FlightLogger  # noqa: E402
from display import annotate_camera_feed, compose_monitor_frame  # noqa: E402
from distance_calc import disparity_to_depth, make_synthetic_depth  # noqa: E402
from frame_sync import pair_from_buffers  # noqa: E402
from generate_test_calibration import (  # noqa: E402
    build_synthetic_calibration,
    resolve_output_dir,
    save_test_calibration,
)
from functions import configure_opencv_threads, downscale_for_preview  # noqa: E402
from main import invalidate_stale  # noqa: E402
from obstacle import ObstacleEstimator, ObstacleMeasurement, WarningState  # noqa: E402
from stereo_sgbm import (  # noqa: E402
    analyze_frame_sgbm,
    create_sgbm_matcher,
    fixed_point_disparity_to_float,
    resolve_backend,
)
from video_input import CaptureWorker, FramePacket  # noqa: E402


class TestKTxt(unittest.TestCase):
    def test_roundtrip(self):
        k = np.array(
            [[700.0, 0.0, 320.0], [0.0, 700.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "K.txt"
            write_k_txt(path, k, 0.12)
            k2, b2 = load_k_txt(path)
            np.testing.assert_allclose(k, k2)
            self.assertAlmostEqual(b2, 0.12)

    def test_demo_k_loads(self):
        demo = ROOT / "Fast-FoundationStereo" / "demo_data" / "K.txt"
        k, baseline = load_k_txt(demo)
        self.assertEqual(k.shape, (3, 3))
        self.assertGreater(baseline, 0)
        self.assertGreater(k[0, 0], 0)

    def test_scale_intrinsics(self):
        k = np.eye(3, dtype=np.float64)
        k[0, 0] = 100.0
        k[1, 1] = 100.0
        k[0, 2] = 50.0
        k[1, 2] = 40.0
        ks = scale_intrinsics(k, 0.5)
        self.assertAlmostEqual(ks[0, 0], 50.0)
        self.assertAlmostEqual(ks[0, 2], 25.0)


class TestDisparityDepth(unittest.TestCase):
    def test_known_depth(self):
        # Z = fx * B / d  =>  d = fx * B / Z
        fx, baseline, z = 500.0, 0.1, 10.0
        disp = np.full((4, 8), fx * baseline / z, dtype=np.float32)
        depth = disparity_to_depth(disp, fx, baseline, remove_invisible=False)
        np.testing.assert_allclose(depth, z, rtol=1e-5)

    def test_invalid_disparity_is_nan(self):
        disp = np.zeros((4, 4), dtype=np.float32)
        depth = disparity_to_depth(disp, 500.0, 0.1, remove_invisible=False)
        self.assertTrue(np.all(np.isnan(depth)))

    def test_remove_invisible(self):
        disp = np.full((2, 5), 10.0, dtype=np.float32)  # x - d < 0 for x < 10
        depth = disparity_to_depth(disp, 500.0, 0.1, remove_invisible=True)
        self.assertTrue(np.all(np.isnan(depth)))


class TestFrameSync(unittest.TestCase):
    def _pkt(self, name, arrival, source=None, has_source=False):
        return FramePacket(
            frame=np.zeros((2, 2, 3), dtype=np.uint8),
            arrival_monotonic=arrival,
            source_timestamp_s=source,
            frame_id=1,
            source_name=name,
            has_source_timestamp=has_source,
        )

    def test_pairs_closest(self):
        left = [self._pkt("left", 1.00), self._pkt("left", 1.05)]
        right = [self._pkt("right", 1.049)]
        pair, status = pair_from_buffers(
            left, right, max_pair_delta_s=0.05, max_frame_age_s=10.0, now_monotonic=1.06
        )
        self.assertTrue(status.ok)
        self.assertIsNotNone(pair)
        self.assertAlmostEqual(pair.left.arrival_monotonic, 1.05)

    def test_rejects_stale(self):
        left = [self._pkt("left", 0.0)]
        right = [self._pkt("right", 0.0)]
        pair, status = pair_from_buffers(
            left, right, max_pair_delta_s=0.05, max_frame_age_s=0.1, now_monotonic=5.0
        )
        self.assertFalse(status.ok)
        self.assertIsNone(pair)

    def test_ignores_independent_source_pts_by_default(self):
        # Large arrival gap, tiny independent PTS delta — must use arrival clock.
        left = [self._pkt("left", 100.0, source=1.00, has_source=True)]
        right = [self._pkt("right", 100.5, source=1.02, has_source=True)]
        pair, status = pair_from_buffers(
            left, right, max_pair_delta_s=0.05, max_frame_age_s=10.0, now_monotonic=101.0
        )
        self.assertFalse(status.ok)
        self.assertIsNone(pair)
        self.assertAlmostEqual(status.arrival_delta_s, 0.5, places=5)
        self.assertIn("source_pts_ignored=1", status.diagnostics)

    def test_arrival_pairing_when_source_pts_disagree(self):
        left = [self._pkt("left", 1.00, source=10.0, has_source=True)]
        right = [self._pkt("right", 1.02, source=90.0, has_source=True)]
        pair, status = pair_from_buffers(
            left, right, max_pair_delta_s=0.05, max_frame_age_s=10.0, now_monotonic=1.05
        )
        self.assertTrue(status.ok)
        self.assertFalse(pair.used_source_timestamps)
        self.assertEqual(pair.timestamp_reference, "arrival_monotonic")
        self.assertAlmostEqual(pair.pair_delta_s, 0.02, places=5)

    def test_opt_in_source_pts_pairing(self):
        left = [self._pkt("left", 100.0, source=1.00, has_source=True)]
        right = [self._pkt("right", 100.5, source=1.02, has_source=True)]
        pair, status = pair_from_buffers(
            left,
            right,
            max_pair_delta_s=0.05,
            max_frame_age_s=10.0,
            now_monotonic=101.0,
            allow_cross_stream_source_pts=True,
        )
        self.assertTrue(status.ok)
        self.assertTrue(pair.used_source_timestamps)
        self.assertEqual(pair.timestamp_reference, "source_pts")
        self.assertAlmostEqual(pair.pair_delta_s, 0.02, places=5)


class TestObstacleEstimator(unittest.TestCase):
    def test_detects_near_obstacle(self):
        depth = make_synthetic_depth(240, 320, obstacle_distance_m=6.0)
        cfg = ObstacleConfig(
            roi_norm=(0.2, 0.2, 0.8, 0.8),
            min_cluster_pixels=50,
            temporal_window=1,
            warning_m=8.0,
            caution_m=15.0,
        )
        est = ObstacleEstimator(cfg)
        m = est.estimate(depth)
        self.assertTrue(m.valid)
        self.assertIsNotNone(m.distance_m)
        self.assertLess(m.distance_m, 7.0)
        self.assertEqual(m.warning_state, WarningState.RED)

    def test_invalid_depth_is_gray(self):
        depth = np.full((120, 160), np.nan, dtype=np.float32)
        est = ObstacleEstimator(ObstacleConfig(temporal_window=1, min_cluster_pixels=10))
        m = est.estimate(depth)
        self.assertFalse(m.valid)
        self.assertEqual(m.warning_state, WarningState.GRAY)

    def test_far_obstacle_green(self):
        depth = make_synthetic_depth(240, 320, obstacle_distance_m=20.0, background_m=25.0)
        cfg = ObstacleConfig(
            min_cluster_pixels=50,
            temporal_window=1,
            warning_m=8.0,
            caution_m=15.0,
            near_band_m=1.0,
        )
        m = ObstacleEstimator(cfg).estimate(depth)
        self.assertTrue(m.valid)
        self.assertEqual(m.warning_state, WarningState.GREEN)


class TestSyntheticCalibration(unittest.TestCase):
    def test_files_match_application_loader(self):
        data = build_synthetic_calibration(80, 60, baseline_m=0.095, hfov_deg=110.0)
        with tempfile.TemporaryDirectory() as tmp:
            npz_path, k_path = save_test_calibration(Path(tmp), data)
            loaded = load_calibration(npz_path)
            self.assertEqual(loaded["image_size"], (80, 60))
            self.assertAlmostEqual(loaded["baseline"], 0.095, places=6)
            self.assertEqual(synthetic_test_label(loaded), TEST_ONLY_LABEL)
            k_txt, baseline_txt = load_k_txt(k_path)
            np.testing.assert_allclose(k_txt, loaded["K_rect"])
            self.assertAlmostEqual(baseline_txt, loaded["baseline"], places=9)
            self.assertIn(TEST_ONLY_LABEL, k_path.read_text(encoding="utf-8"))
            np.testing.assert_allclose(loaded["R"], np.eye(3), atol=1e-8)
            np.testing.assert_allclose(loaded["T"].reshape(-1), [-0.095, 0.0, 0.0])
            np.testing.assert_allclose(loaded["D_left"], 0.0)
            np.testing.assert_allclose(loaded["D_right"], 0.0)
            blank = np.zeros((60, 80, 3), dtype=np.uint8)
            left_r, right_r = rectify_frames(blank, blank, loaded)
            self.assertEqual(left_r.shape, blank.shape)
            self.assertEqual(right_r.shape, blank.shape)
            self.assertAlmostEqual(float(loaded["map_left_x"][30, 40]), 40.0, delta=1.0)
            self.assertAlmostEqual(float(loaded["map_left_y"][30, 40]), 30.0, delta=1.0)
            self.assertNotEqual(npz_path.resolve(), (ROOT / "calibration_data.npz").resolve())
            self.assertNotEqual(k_path.resolve(), (ROOT / "K.txt").resolve())

    def test_refuses_real_calibration_directory(self):
        with self.assertRaises(ValueError):
            resolve_output_dir(ROOT)

    def test_plain_calibration_has_no_test_label(self):
        self.assertIsNone(synthetic_test_label({"baseline": np.array(0.1)}))

    def test_monitor_labels_uncalibrated_distance(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        measurement = ObstacleMeasurement(
            distance_m=4.25,
            image_xy=(20, 20),
            valid=True,
            warning_state=WarningState.RED,
            reason="ok",
        )
        marked = compose_monitor_frame(
            frame,
            None,
            measurement,
            ObstacleConfig(),
            DisplayConfig(show_depth=False, show_right=False),
            calibration_notice=TEST_ONLY_LABEL,
        )
        self.assertGreater(marked.shape[0], frame.shape[0])
        annotated = annotate_camera_feed(frame, measurement, ObstacleConfig(), "LEFT")
        self.assertEqual(annotated.shape, frame.shape)


class TestRectifiedMask(unittest.TestCase):
    def test_border_fallback(self):
        calib = {"image_size": (100, 50)}
        mask = valid_rectified_mask((50, 100), calib, border=2)
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[25, 50])


class TestDemoImagesReadable(unittest.TestCase):
    def test_demo_pair(self):
        left = ROOT / "Fast-FoundationStereo" / "demo_data" / "left.png"
        right = ROOT / "Fast-FoundationStereo" / "demo_data" / "right.png"
        l = cv2.imread(str(left))
        r = cv2.imread(str(right))
        self.assertIsNotNone(l)
        self.assertIsNotNone(r)
        self.assertEqual(l.shape, r.shape)


class TestSgbmBackend(unittest.TestCase):
    def test_fixed_point_divide_by_16(self):
        raw = np.array([[160, 320], [0, -16]], dtype=np.int16)
        disp = fixed_point_disparity_to_float(raw, min_disparity=0)
        self.assertAlmostEqual(float(disp[0, 0]), 10.0)
        self.assertAlmostEqual(float(disp[0, 1]), 20.0)
        self.assertTrue(np.isnan(disp[1, 0]))
        self.assertTrue(np.isnan(disp[1, 1]))

    def test_resolve_backend_auto(self):
        self.assertEqual(
            resolve_backend("auto", cuda_ok=True, model_path_exists=True), "nvidia"
        )
        self.assertEqual(
            resolve_backend("auto", cuda_ok=False, model_path_exists=True), "sgbm"
        )
        self.assertEqual(
            resolve_backend("auto", cuda_ok=True, model_path_exists=False), "sgbm"
        )
        self.assertEqual(
            resolve_backend("sgbm", cuda_ok=True, model_path_exists=True), "sgbm"
        )

    def test_create_matcher_rejects_bad_num_disp(self):
        with self.assertRaises(ValueError):
            create_sgbm_matcher(SgbmConfig(num_disparities=100))

    def test_sgbm_on_demo_pair_produces_finite_depth(self):
        left_p = ROOT / "Fast-FoundationStereo" / "demo_data" / "left.png"
        right_p = ROOT / "Fast-FoundationStereo" / "demo_data" / "right.png"
        k_path = ROOT / "Fast-FoundationStereo" / "demo_data" / "K.txt"
        left = cv2.imread(str(left_p))
        right = cv2.imread(str(right_p))
        self.assertIsNotNone(left)
        self.assertIsNotNone(right)
        k, baseline = load_k_txt(k_path)
        scale = 0.5
        k_scaled = scale_intrinsics(k, scale)
        matcher = create_sgbm_matcher(SgbmConfig(num_disparities=128, block_size=5))
        result = analyze_frame_sgbm(
            matcher,
            left,
            right,
            k=k_scaled,
            baseline=baseline,
            scale=scale,
            remove_invisible=True,
        )
        self.assertEqual(
            result.input_hw,
            (int(round(left.shape[0] * scale)), int(round(left.shape[1] * scale))),
        )
        self.assertGreater(result.inference_ms, 0.0)
        finite = np.isfinite(result.depth_m)
        self.assertGreater(int(finite.sum()), 100)
        # Invalid disparity must become NaN depth (never "infinite clear air").
        self.assertTrue(np.all(~np.isfinite(result.disparity) | (result.disparity > 0)))
        self.assertTrue(
            np.all(np.isnan(result.depth_m[~np.isfinite(result.disparity)]))
        )


class TestConfigAndLogging(unittest.TestCase):
    def test_yaml_config_loads_rtsp_defaults(self):
        cfg = load_app_config(ROOT / "monitor_config.yaml")
        self.assertEqual(cfg.backend, "sgbm")
        self.assertIn("169.254.230.161", str(cfg.video.left_source))
        self.assertIn("169.254.199.113", str(cfg.video.right_source))
        self.assertFalse(cfg.video.allow_cross_stream_source_pts)
        self.assertAlmostEqual(cfg.obstacle.warning_m, 8.0)
        self.assertFalse(cfg.display.show_depth)
        self.assertFalse(cfg.display.show_debug_panel)
        self.assertEqual(cfg.opencv_num_threads, 4)

    def test_logger_skips_invalid_distance_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = FlightLogger(
                LoggingConfig(enabled=True, log_dir=Path(tmp), csv_prefix="t")
            )
            try:
                invalid = ObstacleMeasurement(
                    distance_m=3.5,
                    image_xy=(1, 1),
                    valid=False,
                    warning_state=WarningState.GRAY,
                    reason="sync:camera_disconnected",
                )
                logger.log(
                    invalid,
                    left_connected=False,
                    right_connected=True,
                    sync_ok=False,
                    sync_reason="camera_disconnected",
                    timestamp_reference="arrival_monotonic",
                    calibration_type="synthetic_test",
                    active_backend="sgbm",
                    processing_scale=0.5,
                )
                path = logger.path
            finally:
                logger.close()
            with path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["measurement_valid"], "0")
            self.assertEqual(rows[0]["obstacle_distance_m"], "")
            self.assertIn("camera_disconnected", rows[0]["sync_reason"])
            self.assertEqual(rows[0]["active_backend"], "sgbm")
            self.assertEqual(rows[0]["processing_scale"], "0.5000")
            self.assertEqual(rows[0]["calibration_type"], "synthetic_test")

    def test_unique_log_paths_per_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = FlightLogger(LoggingConfig(enabled=True, log_dir=Path(tmp), csv_prefix="u"))
            a.close()
            b = FlightLogger(LoggingConfig(enabled=True, log_dir=Path(tmp), csv_prefix="u"))
            b.close()
            self.assertIsNotNone(a.path)
            self.assertIsNotNone(b.path)
            self.assertNotEqual(a.path, b.path)

    def test_invalidate_stale_clears_distance(self):
        stale = ObstacleMeasurement(
            distance_m=7.0,
            image_xy=(10, 10),
            valid=True,
            warning_state=WarningState.RED,
            reason="ok",
        )
        cleared = invalidate_stale(stale, "sync:no_pair_within_tolerance")
        self.assertFalse(cleared.valid)
        self.assertIsNone(cleared.distance_m)
        self.assertEqual(cleared.warning_state, WarningState.GRAY)


class TestPerfHelpers(unittest.TestCase):
    def test_opencv_thread_config(self):
        n = configure_opencv_threads(2)
        self.assertEqual(n, 2)
        n2 = configure_opencv_threads(4)
        self.assertEqual(n2, 4)

    def test_preview_downscale_preserves_aspect(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        small = downscale_for_preview(frame, max_edge=960)
        self.assertEqual(small.shape[1], 960)
        self.assertEqual(small.shape[0], 540)

    def test_discard_up_to_prevents_reuse(self):
        worker = CaptureWorker(0, "left", buffer_size=3)
        with worker._lock:
            for i in range(1, 4):
                worker._buffer.append(
                    FramePacket(
                        frame=np.zeros((2, 2, 3), dtype=np.uint8),
                        arrival_monotonic=float(i),
                        source_timestamp_s=None,
                        frame_id=i,
                        source_name="left",
                        has_source_timestamp=False,
                    )
                )
        worker.discard_up_to(2)
        ids = [p.frame_id for p in worker.snapshot_buffer()]
        self.assertEqual(ids, [3])


if __name__ == "__main__":
    unittest.main()
