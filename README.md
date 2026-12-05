# VFS Flight Operations — Stereo Obstacle Monitor

Ground-based flight-test instrumentation that estimates forward obstacle proximity from a dual **DJI O4 Pro** stereo pair. The Ground Control Operator (GCO) can independently check whether the aircraft onboard obstacle system is reacting near the intended **~8 m** threshold.

**This application does not control the aircraft.** It is experimental monitoring software. Do **not** claim physical distance accuracy, true camera exposure synchronization, or flight readiness until physical stereo calibration and measured validation are complete. Invalid measurements must never be treated as clear airspace.

## Project objective

Deliver a reliable Windows ground-computer tool that:

1. Ingests left/right RTSP video from Cosmostreamer on Raspberry Pi 4B units
2. Soft-pairs frames from independent wireless cameras
3. Rectifies with a one-time stereo calibration
4. Computes metric forward depth \(Z = f_x B / d\) (SGBM CPU or NVIDIA CUDA)
5. Estimates nearest obstacle inside a forward ROI
6. Displays status to the GCO and logs CSV for post-flight comparison

## Hardware configuration

| Item | Detail |
|------|--------|
| Ground computer | Windows 11, Intel Core i5-12450H, Intel UHD, 16 GB RAM |
| Cameras | 2× DJI O4 Pro @ 1920×1080 |
| Display / Air Unit path | 2× DJI Goggles N3 |
| Streamers | 2× Raspberry Pi 4B + Cosmostreamer |
| Default left URL | `rtsp://169.254.230.161:554/video` |
| Default right URL | `rtsp://169.254.199.113:554/video` |
| Physical baseline | **95 mm (0.095 m)** |
| Default backend | OpenCV StereoSGBM |

**IP note:** link-local Cosmostreamer addresses may change after a Pi reboot. Update `monitor_config.yaml` or pass `--left` / `--right`.

## Software architecture

| Module | Role |
|--------|------|
| `main.py` | Pipeline worker thread + Tkinter UI orchestration / shutdown |
| `monitor_config.yaml` | Central ground-computer defaults (CLI overrides) |
| `config.py` | Dataclass config + YAML loader |
| `video_input.py` | Threaded capture, timeouts, reconnect, stale/freeze detection |
| `frame_sync.py` | Soft pairing on **local arrival** time (not exposure sync) |
| `calibration_setup.py` | Physical checkerboard calibration (auto-capture, progress/resume) |
| `generate_test_calibration.py` | Temporary synthetic calibration (software checks only) |
| `calibration.py` | Load maps / `K.txt`, rectify (honors `cameras_swapped`) |
| `stereo_sgbm.py` / `distance_calc.py` | Depth backends (SGBM / NVIDIA) |
| `obstacle.py` | ROI / cluster proximity estimate + exclusion masks |
| `display.py` | Dark GCO monitor (Tkinter; no depth-map visualization) |
| `data_logger.py` | Unique timestamped CSV per session |
| `benchmark_scales.py` | Scale / latency / FPS benchmarking |
| `Launch_Calibration.bat` | Quick physical calib (auto, ~8 pairs, progress checkpoints) |
| `Launch_Calibration_Resume.bat` | Resume capture / raise pair count from progress file |
| `Launch_Test_Monitor.bat` | Live + synthetic calibration |
| `Launch_Monitor.bat` | Live + real calibration only |
| `docs/OSD_AND_EXCLUSION_MASKS.md` | OSD / airframe masking guidance |

Capture and stereo inference run off the UI thread so the monitor stays responsive during disconnects or slow SGBM frames.

## Installation (Windows)

```powershell
cd C:\Users\VFS\Camera-Distance-Estimator
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Optional CPU/memory stats in benchmarks:

```powershell
pip install psutil
```

CUDA / Fast-FoundationStereo are only required for `--backend nvidia`.

## Launch instructions

### Double-click launchers

| Launcher | Behavior |
|----------|----------|
| `Launch_Calibration.bat` | Physical checkerboard capture (AUTO mode, quick ~8 pairs); writes progress + final files |
| `Launch_Calibration_Resume.bat` | Continues from `calibration_progress.npz` to add more pairs / re-solve |
| `Launch_Test_Monitor.bat` | Uses `test_calibration\` synthetic files; shows **TEST ONLY - UNCALIBRATED**; uses `.venv` |
| `Launch_Monitor.bat` | Requires real `calibration_data.npz` + `K.txt`; rejects missing or synthetic files; uses `.venv` |

### PowerShell

```powershell
cd C:\Users\VFS\Camera-Distance-Estimator
.\.venv\Scripts\activate

# Synthetic uncalibrated live monitor
python main.py --config monitor_config.yaml --mode live --backend sgbm `
  --calibration test_calibration\calibration_data.npz --k-txt test_calibration\K.txt

# Real calibration (after checkerboard calibration exists)
python main.py --config monitor_config.yaml --mode live --backend sgbm `
  --calibration calibration_data.npz --k-txt K.txt --require-real-calibration

# Headless / demo / synthetic pipeline checks
python main.py --mode demo --backend sgbm --once --no-display
python main.py --mode synthetic --synthetic-distance 6 --once --no-display
```

Keys / exit: **Exit** button, window close, **Q**, **Esc**, **Ctrl+C**.

## Camera connection troubleshooting

1. Confirm Ethernet link-local addressing (`169.254.x.x`) on the ground PC NIC used for the Pis.
2. `ping 169.254.230.161` and `ping 169.254.199.113` (addresses may differ after reboot).
3. Run `python test_streams.py` and verify both OpenCV windows update.
4. If RTSP returns 503 / timeout, reboot Cosmostreamer / check Goggles ↔ O4 link.
5. Workers reconnect automatically; UI shows DOWN / STALE / FROZEN distinctly.
6. Stale distances are never kept as VALID when sync or cameras fail.
7. Occasional `[h264]` / `bad cseq` / `no frame!` console lines are normal on Cosmostreamer RTSP (dropped packets). Watch the OpenCV / monitor windows, not the console spam. Launchers set `OPENCV_FFMPEG_LOGLEVEL` to quiet most of it.

## Synthetic calibration (software only)

```powershell
python generate_test_calibration.py
```

Writes **only** under `test_calibration\`. Distances are **TEST ONLY — UNCALIBRATED** and must not be used for flight safety decisions.

## Physical checkerboard calibration

### Board

- Default search: **9×6 internal corners** (count **intersections**, not squares).
- A sheet labeled “9×6 squares” is usually **8×5** corners — pass `--board 8,5` or let auto-guess switch.
- Measure the real printed square size (mm) and pass `--square-mm`.
- Prefer flat board, good lighting, board filling both views; slow moves + short pauses (blur hurts quality).

### Quick first pass (recommended)

Double-click **`Launch_Calibration.bat`** (AUTO capture, target **8** pairs, lower quality / faster).

Or:

```powershell
.\.venv\Scripts\python.exe calibration_setup.py `
  --left rtsp://169.254.230.161:554/video `
  --right rtsp://169.254.199.113:554/video `
  --pairs 8 --square-mm 25 --auto
```

**Controls:** AUTO saves when both windows are green and the board is briefly steady; **SPACE** force-saves; **Q** quits and keeps progress.

**Outputs**

| File | Role |
|------|------|
| `calibration_progress.npz` | Checkpoint after **every** successful pair (safe if cameras overheat / you stop early) |
| `calibration_data.npz` | Final rectification maps + intrinsics (written after the solve) |
| `K.txt` | Rectified `K` + baseline (m) for the depth backends |

After the solve, check console RMS / vertical residual and that baseline ≈ **0.095 m** (rough 8-pair runs may land near ~0.09 m).

If left/right RTSP URLs are reversed vs the physical mount, the solver sets `cameras_swapped=1` and the live monitor still works with the same URLs.

### Resume / add more pairs (higher precision later)

Each pair is already in `calibration_progress.npz`. To continue later:

```powershell
# Capture more until 20 total, then re-solve (overwrites calibration_data.npz / K.txt)
.\.venv\Scripts\python.exe calibration_setup.py --resume --auto --pairs 20 --square-mm 25

# Or finish a solve now from whatever is saved (needs ≥ 5 pairs; no cameras)
.\.venv\Scripts\python.exe calibration_setup.py --from-progress
```

Double-click **`Launch_Calibration_Resume.bat`** for the resume path (default target **20** pairs).

For a higher-quality session from scratch, use `--pairs 35` with varied poses.

Wide-angle / OSD note: see `docs/OSD_AND_EXCLUSION_MASKS.md`. Fisheye may be required if residuals stay large.

## Performance benchmarking

Observed on this class of laptop with synthetic calibration / SGBM @ scale 0.5: ~6.5 FPS and ~216 ms inference before this optimization pass. Targets (not hard gates): **≥10 FPS**, **&lt;100 ms** inference when achievable, without picking the lowest scale from FPS alone (95 mm baseline needs disparity resolution near 8 m).

```powershell
# Offline demo images (always available)
python benchmark_scales.py --mode demo --seconds 8 --opencv-threads 4

# Live cameras (hardware-dependent)
python benchmark_scales.py --mode live --seconds 12 --opencv-threads 4 `
  --calibration test_calibration\calibration_data.npz --k-txt test_calibration\K.txt
```

Reports average FPS, avg / p95 inference ms, pair success %, valid depth %, skipped reused frames, and optional CPU/RSS. CSV → `benchmark_results\scale_benchmark.csv`.

Then set `model.scale` in `monitor_config.yaml` to the highest scale that still meets latency goals **and** later passes measured accuracy near 8 m.

## Static distance accuracy testing (after physical calibration)

1. Place a flat target on-axis at known tape/laser ranges: 2, 4, 6, **7, 8, 9**, 10, 12, 15 m.
2. Launch `Launch_Monitor.bat` (real calibration).
3. Record CSV distance vs truth; prioritize **7–9 m**.
4. Note ROI contents, lighting, and whether OSD exclusion masks are enabled.
5. Repeat at the candidate processing scales from the benchmark.

## Dynamic testing procedure

1. Confirm both cameras OK and pair success is stable on the ground.
2. Log a taxi / slow approach toward a known obstacle while an observer notes onboard obstacle alerts.
3. Compare CSV obstacle distance / warning state timestamps with onboard events (manual notes or separate avionics log).
4. Characterize wireless latency and soft-sync quality; remember arrival matching ≠ exposure sync.

## CSV logging

Each session creates a unique UTC-stamped file under `logs/` (never overwritten). Fields include:

- `timestamp_utc`, `elapsed_session_s`
- `obstacle_distance_m` (blank when invalid), `measurement_valid`, `warning_state`, `measurement_reason`
- `calibration_type`, `active_backend`, `processing_scale`
- Left/right arrival timestamps, source PTS (diagnostic), `timestamp_reference`, `pair_delta_s`
- `inference_ms`, `processing_fps`
- Camera connection + sync status

Logs flush continuously and close on shutdown / disconnect paths.

## GCO UI notes

- Dual live feeds (aspect preserved); depth maps are **not** displayed
- Synthetic sessions show persistent **TEST ONLY - UNCALIBRATED** and label numerical ranges as **TEST ESTIMATE**
- Stereo latency / pair delta include **ms** units; session runtime is shown
- Diagnostics are collapsed by default (**Show diagnostics**)
- History graph: 30 s with 8 m threshold; invalid samples are gaps

## Frame synchronization

Independent DJI wireless paths are **not** genlocked. Soft pairing uses a shared **local monotonic arrival** clock. Per-stream PTS values are logged separately and are **not** compared across cameras by default (`allow_cross_stream_source_pts: false`). A 0.000 ms UI delta means arrival stamps agreed within display precision — not simultaneous exposure. Paired frame IDs are consumed so old pairs are not reused after reconnect buffers reset.

## Known limitations

- No true hardware exposure synchronization
- Encode / radio / network latency in arrival times
- SGBM quality depends on texture, lighting, OSD, and calibration
- Short 95 mm baseline limits far-range disparity resolution
- Synthetic calibration is for software bring-up only
- NVIDIA backend needs CUDA + weights on a different machine class

## Remaining tasks before project completion

1. Improve physical calibration toward **15–35** pairs via `--resume` (keep varied poses)  
2. Verify calibrated baseline against measured **95 mm**  
3. Evaluate reprojection / vertical epipolar residuals  
4. Static accuracy tests **2–15 m**, prioritize **7–9 m**  
5. Choose processing scale from **accuracy +** benchmark FPS/latency  
6. Measure end-to-end latency and document sync limits  
7. Compare stereo estimates with onboard obstacle detection events  
8. Disable OSD or finalize exclusion masks  

## Unit tests

```powershell
python -m unittest discover -s tests -v
```

## Common troubleshooting

| Symptom | Action |
|---------|--------|
| Cameras DOWN | Check Pi power, Ethernet, updated RTSP URLs |
| `no_pair_within_tolerance` | Confirm arrival-based sync; inspect diagnostics; do not blindly widen tolerance |
| High latency / low FPS | Run `benchmark_scales.py`; try `opencv_num_threads: 4`; adjust `scale` carefully |
| OSD ghosts in depth | Disable goggles OSD or set `exclude_rois_norm` |
| Launcher refuses real mode | Missing/synthetic `K.txt` — run `calibration_setup.py` / `Launch_Calibration.bat` |
| H.264 / RTP console spam | Usually harmless packet loss; confirm live windows; quieted via launcher env + `silence_ffmpeg_spam()` |
| Board stays **NO BOARD** | Count internal corners; try `--board 8,5`; allow auto-guess; flatten/light the board |
| Stopped mid-calib / overheat | Pairs are in `calibration_progress.npz` — use `--resume` or `--from-progress` |
| `Expected horizontal stereo…` | Older runs only; current solver auto-swaps left/right when URLs are reversed |
