# Real-Time Stereo Vision Obstacle Proximity Monitor

Ground-based flight-test tool that estimates obstacle proximity from a dual DJI O4 Pro stereo pair. It helps the Ground Control Operator (GCO) independently check whether the aircraft’s onboard obstacle system is triggering near the intended ~8 m threshold.

Depth can be computed with either:

- **NVIDIA Fast-FoundationStereo** (CUDA GPU + model weights), or
- **OpenCV StereoSGBM** (CPU-only; no PyTorch, CUDA, or NVIDIA weights)

**This application does not control the aircraft.** It is experimental instrumentation. Do not treat a successful software run as operational validation. Invalid measurements must never be treated as clear airspace, and physical distance accuracy still requires measured validation.

## System overview

1. Acquire left/right video (USB, file, or network stream from Raspberry Pi / Cosmostreamer).
2. Soft-synchronize frames (independent wireless cameras are not genlocked).
3. Undistort/rectify with a one-time stereo calibration.
4. Run the selected stereo backend → disparity → metric forward depth \(Z = f_x B / d\).
5. Estimate nearest reliable obstacle inside a forward ROI.
6. Display status to the GCO (active backend, latency, FPS) and log CSV for post-flight comparison.

### Status colors

| Color | Meaning |
|-------|---------|
| Green | Valid measurement; no obstacle inside caution range |
| Yellow | Valid measurement; obstacle inside caution range |
| Red | Valid measurement; obstacle ≤ warning range (default 8 m) |
| Gray | Invalid, stale, disconnected, or insufficient data |

Missing depth is **never** treated as clear airspace.

### Distance definition

Reported range is **camera-axis forward depth Z**, not Euclidean 3D range and not aircraft-body distance unless the stereo rig coincides with that frame.

## Repository layout

| Path | Role |
|------|------|
| `main.py` | Application entry / pipeline orchestration |
| `config.py` | Central defaults (overridable by CLI), including SGBM params |
| `video_input.py` | Threaded capture workers + reconnection |
| `frame_sync.py` | Best-effort stereo pair timing |
| `calibration_setup.py` | One-time checkerboard stereo calibration |
| `calibration.py` | Load maps, rectify, scale K, read/write `K.txt` |
| `distance_calc.py` | Fast-FoundationStereo inference + shared depth conversion |
| `stereo_sgbm.py` | OpenCV StereoSGBM CPU backend |
| `obstacle.py` | ROI / cluster / temporal proximity estimate |
| `display.py` | OpenCV GCO monitor |
| `data_logger.py` | CSV (+ optional annotated video) logging |
| `functions.py` | Small utilities |
| `Fast-FoundationStereo/` | Upstream NVIDIA repo (do not modify unless required) |
| `tests/` | CUDA-free unit tests |

## Environment

### CPU laptop (Intel Core i5 / UHD Graphics, Python 3.12)

Use the OpenCV SGBM backend — no PyTorch or CUDA required:

```bash
cd Camera-Distance-Estimator
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py --mode demo --backend sgbm --once
```

### macOS / general development

Useful for video ingestion, calibration UI dry-runs, synthetic depth, and unit tests:

```bash
cd Camera-Distance-Estimator
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

CUDA / PyTorch are **not** required for `--backend sgbm`, `--mode synthetic`, or `tests/`.

### Windows ground computer with NVIDIA CUDA (HP ZBook + RTX)

Follow Fast-FoundationStereo’s setup (Python 3.12 recommended by NVIDIA):

```bash
conda create -n ffs python=3.12 && conda activate ffs
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r Fast-FoundationStereo/requirements.txt
pip install -r requirements.txt
```

Download research weights into `Fast-FoundationStereo/weights/` (for example `23-36-37/model_best_bp2_serialize.pth`) from the link in `Fast-FoundationStereo/readme.md`. Commercial weights use NVIDIA’s separate distribution terms.

Confirm the NVIDIA sample pair:

```bash
python main.py --mode demo --backend nvidia --once
# or let auto pick NVIDIA when CUDA + weights are present:
python main.py --mode demo --backend auto --once --no-display
```

## Stereo backends

| `--backend` | Engine | Requirements |
|-------------|--------|--------------|
| `auto` | NVIDIA if CUDA + weights exist, else SGBM | Depends on what is available |
| `nvidia` | Fast-FoundationStereo | CUDA GPU + `.pth` weights |
| `sgbm` | OpenCV `StereoSGBM` | `opencv-contrib-python` only |

SGBM notes:

- OpenCV returns fixed-point disparity; this project converts to float pixels by **dividing by 16**, then reuses the shared `disparity_to_depth` path.
- Invalid / failed matches are filtered to NaN depth (not treated as clear airspace).
- Tunables live in `config.py` → `SgbmConfig` (`num_disparities`, `block_size`, `P1`/`P2`, uniqueness, speckles, mode, …).
- Existing `--scale` still resizes the stereo pair and scales camera intrinsics accordingly.
- The GCO HUD shows **backend**, **inference_ms** (processing latency), and **fps**.

## Calibration (one time per fixed mount)

Printed board: **9×6 internal corners**, nominal **25 mm** squares (measure the real print).

```bash
python calibration_setup.py --left 0 --right 1 --pairs 35 --square-mm 25
```

Writes:

- `calibration_data.npz` — maps, `K_rect`, baseline, ROIs, quality metrics
- `K.txt` — NVIDIA format (flattened 3×3 K + baseline meters)

**Wide-angle note:** DJI O4 Pro lenses may need a fisheye model if residual error remains high with the standard OpenCV pinhole/distortion model. Validate vertical epipolar residual and measured-vs-estimated depth at known ranges (especially near 8 m) before flight-test use.

Electronic stabilization that changes intrinsics/extrinsics between calibration and flight will invalidate results—disable EIS or recalibrate in the flight imaging configuration.

## Running

```bash
# CPU demo on the sample stereo pair (no CUDA / weights)
python main.py --mode demo --backend sgbm --once

# Live cameras / streams (configure real sources)
python main.py --mode live --backend sgbm --left 0 --right 1
python main.py --mode live --left rtsp://pi-left/stream --right rtsp://pi-right/stream

# Prerecorded videos
python main.py --mode file --backend sgbm --left left.mp4 --right right.mp4 --skip-rectify --k-txt K.txt

# Synthetic depth pipeline (matcher bypass)
python main.py --mode synthetic --synthetic-distance 6 --once --no-display

# Tune inference / warnings
python main.py --mode live --backend sgbm --scale 0.5 --max-disp 128 --warning-m 8 --caution-m 15
```

Keys: `q` or `Esc` quits the monitor window.

Logs are written under `logs/` as timestamped CSV. Optional `--record-video` stores an annotated mosaic (bounded writer; frames are not kept unboundedly in RAM).

## Configuration highlights

Defaults live in `config.py`:

- Video buffer size, max pair delta, max frame age, reconnect delay
- Backend selection (`backend`) and `SgbmConfig` StereoSGBM parameters
- NVIDIA `valid_iters`, `max_disp`, inference `scale`, AMP
- Forward ROI (normalized), cluster size, depth percentile, temporal window
- Caution / warning thresholds (meters of camera-axis Z)

## Testing without aircraft hardware

```bash
python -m unittest discover -s tests -v
python main.py --mode synthetic --synthetic-distance 6 --once --no-display
python main.py --mode demo --backend sgbm --once --no-display
```

On a CUDA laptop with downloaded weights, also run `--mode demo --backend nvidia`.

## Engineering limitations (read before flight test)

- Independent DJI wireless paths are **not** hardware-synchronized. Pairing uses source PTS when available, otherwise **computer arrival time**, which is **not** true exposure time.
- Compression, radio latency, vibration, mount flex, and stereo mismatches all bias depth.
- Both backends expect **rectified, undistorted** imagery; left/right must not be swapped.
- SGBM is a classical matcher: denser NVIDIA depth and absolute range accuracy still need tape/laser validation on the flight mount.
- Prefer processing the **latest** suitable pair over building a backlog.
- Performance targets (~10–15 Hz depth, &lt;200 ms end-to-end) are engineering goals—measure on the target computer before relying on them.

## Outstanding hardware-dependent work

- Confirm Cosmostreamer URL/protocol for each Pi and set `--left` / `--right` accordingly.
- Download Fast-FoundationStereo weights onto the CUDA Windows machine (optional if using SGBM only).
- Run physical stereo calibration on the flight mount; archive RMS / vertical residual.
- Compare estimated Z against tape/laser ranges around 8 m for the selected backend.
- Characterize wireless latency and achievable soft-sync quality in flight RF conditions.
- Decide whether fisheye calibration is required from measured residuals.
- Optionally exclude visible airframe pixels via `ObstacleConfig.exclude_rois_norm`.
