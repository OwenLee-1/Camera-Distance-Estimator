@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo  VFS Flight Operations / Stereo Obstacle Monitor
echo  TEST ONLY - UNCALIBRATED
echo  Using synthetic calibration in test_calibration\
echo  Distances are NOT accurate and must NOT be used for
echo  flight safety decisions.
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
  echo ERROR: Python virtual environment not found at .venv\Scripts\python.exe
  echo Create it with: python -m venv .venv ^&^& .venv\Scripts\activate ^&^& pip install -r requirements.txt
  pause
  exit /b 1
)

if not exist "test_calibration\calibration_data.npz" (
  echo Synthetic calibration files are missing.
  echo Generating test_calibration from the live RTSP streams...
  ".venv\Scripts\python.exe" generate_test_calibration.py
  if errorlevel 1 (
    echo Failed to generate synthetic calibration.
    pause
    exit /b 1
  )
)

set OPENCV_LOG_LEVEL=ERROR
set OPENCV_FFMPEG_LOGLEVEL=-8
".venv\Scripts\python.exe" main.py --config monitor_config.yaml --mode live --backend sgbm --calibration test_calibration\calibration_data.npz --k-txt test_calibration\K.txt
set EXITCODE=%ERRORLEVEL%
echo.
echo Monitor exited with code %EXITCODE%.
pause
exit /b %EXITCODE%
