@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo  Resume / improve stereo calibration from saved progress
echo ============================================================
echo  Progress file: calibration_progress.npz
echo  Default target: 20 pairs total (keeps existing pairs, adds more)
echo.
echo  Other options:
echo    Finish NOW from saved pairs only ^(needs at least 5^):
echo      .venv\Scripts\python.exe calibration_setup.py --from-progress
echo    Higher quality target example:
echo      ... calibration_setup.py --resume --auto --pairs 35 --square-mm 25
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
  echo ERROR: missing .venv\Scripts\python.exe
  pause
  exit /b 1
)

if not exist "calibration_progress.npz" (
  echo No calibration_progress.npz found.
  echo Run Launch_Calibration.bat first — pairs are saved after each capture.
  pause
  exit /b 1
)

set OPENCV_LOG_LEVEL=ERROR
set OPENCV_FFMPEG_LOGLEVEL=-8
".venv\Scripts\python.exe" calibration_setup.py --left rtsp://169.254.230.161:554/video --right rtsp://169.254.199.113:554/video --pairs 20 --square-mm 25 --auto --stable-frames 5 --max-motion-px 4 --min-move-px 25 --resume
set EXITCODE=%ERRORLEVEL%

echo.
if %EXITCODE%==0 (
  echo Calibration finished / updated.
  echo Next: Launch_Monitor.bat
) else (
  echo Exited with code %EXITCODE%. Progress file is kept if pairs were saved.
)
pause
exit /b %EXITCODE%
