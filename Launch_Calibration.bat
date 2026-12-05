@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo  VFS Flight Operations / Physical Stereo Calibration
echo ============================================================
echo  QUICK / LOWER-QUALITY mode (8 pairs)
echo  Board: starts at 9x6 internal corners; auto-guesses if needed
echo  Square size: 25 mm  (measure print and change --square-mm if needed)
echo  Left:  rtsp://169.254.230.161:554/video
echo  Right: rtsp://169.254.199.113:554/video
echo.
echo  Mode: AUTO capture (pause briefly when both windows are green)
echo  Controls:
echo    Auto   saves when board is steady and pose has moved
echo    SPACE  force-save when READY
echo    Q      quit ^(keeps progress^)
echo  Tip: fill BOTH camera views with the board, good lighting, flat paper.
echo       Each pair is written to calibration_progress.npz immediately.
echo       If you overheat / stop early: use Launch_Calibration_Resume.bat
echo.
echo  Output files (project root):
echo    calibration_progress.npz   (safe mid-session checkpoint)
echo    calibration_data.npz / K.txt  (final, after solve)
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
  echo ERROR: Python virtual environment not found at .venv\Scripts\python.exe
  echo Create it with: python -m venv .venv ^&^& .venv\Scripts\activate ^&^& pip install -r requirements.txt
  pause
  exit /b 1
)

echo Opening cameras and starting calibration...
echo If the windows do not appear, run test_streams.py first.
echo Watch the Left/Right video windows (READY / HOLD / AUTO SAVE).
echo H.264 decode noise is redirected to calibration_ffmpeg.log
echo.

set OPENCV_LOG_LEVEL=ERROR
set OPENCV_FFMPEG_LOGLEVEL=-8
REM Keep Python errors on the console; FFmpeg spam is mostly silenced in-script.
".venv\Scripts\python.exe" calibration_setup.py --left rtsp://169.254.230.161:554/video --right rtsp://169.254.199.113:554/video --pairs 8 --square-mm 25 --auto --stable-frames 5 --max-motion-px 4 --min-move-px 25
set EXITCODE=%ERRORLEVEL%

echo.
if %EXITCODE%==0 (
  echo Calibration finished ^(quick / lower quality^).
  echo Distances will be rough — re-run with more pairs later if needed.
  echo Next: double-click Launch_Monitor.bat to run with this calibration.
) else (
  echo Calibration exited with code %EXITCODE%.
  echo Check that both RTSP streams are live, then try again.
)
pause
exit /b %EXITCODE%
