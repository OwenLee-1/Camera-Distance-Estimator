@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo  VFS Flight Operations / Stereo Obstacle Monitor
echo  Physical calibration mode
echo  Experimental instrumentation - validate measured distances
echo  before flight-test conclusions.
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
  echo ERROR: Python virtual environment not found at .venv\Scripts\python.exe
  echo Create it with: python -m venv .venv ^&^& .venv\Scripts\activate ^&^& pip install -r requirements.txt
  pause
  exit /b 1
)

if not exist "calibration_data.npz" (
  echo ERROR: Real calibration_data.npz not found.
  echo Run: python calibration_setup.py --left ... --right ...
  echo Do not use Launch_Test_Monitor.bat results as a substitute for physical calibration.
  pause
  exit /b 1
)

if not exist "K.txt" (
  echo ERROR: Real K.txt not found next to calibration_data.npz.
  pause
  exit /b 1
)

findstr /C:"TEST ONLY" "K.txt" >nul
if not errorlevel 1 (
  echo ERROR: K.txt is marked TEST ONLY / synthetic.
  echo Refusing to launch. Use physical calibration files only.
  pause
  exit /b 1
)

echo Watch the monitor window for LIVE / distance status.
echo Occasional H.264/RTP decode lines are normal on Cosmostreamer RTSP —
echo they usually mean a dropped frame, not a failed launch.
echo.

set OPENCV_LOG_LEVEL=ERROR
set OPENCV_FFMPEG_LOGLEVEL=-8
".venv\Scripts\python.exe" main.py --config monitor_config.yaml --mode live --backend sgbm --calibration calibration_data.npz --k-txt K.txt --require-real-calibration
set EXITCODE=%ERRORLEVEL%
echo.
echo Monitor exited with code %EXITCODE%.
pause
exit /b %EXITCODE%
