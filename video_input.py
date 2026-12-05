"""Video source acquisition with independent capture workers.

Supports USB/webcam indices, prerecorded files, and network URLs (e.g. Raspberry
Pi / Cosmostreamer HTTP or RTSP streams). Sources are configured explicitly;
automatic discovery is not required.

Timing limitation:
  Frame timestamps recorded here are either (1) the monotonic time when the
  frame became available to this process, or (2) OpenCV source timestamps such
  as CAP_PROP_POS_MSEC when the backend provides them. Independent DJI O4 Pro
  wireless paths are not hardware-synchronized; computer-side arrival time is
  NOT the true camera exposure time. Per-stream source PTS values generally do
  NOT share a common origin across cameras and must not be compared for sync.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

SourceSpec = Union[int, str]


@dataclass
class FramePacket:
    """One captured frame with timing and health metadata."""

    frame: np.ndarray
    # Monotonic seconds when this process received the frame.
    arrival_monotonic: float
    # Best-effort source timestamp in seconds, if the backend provides one.
    source_timestamp_s: Optional[float]
    frame_id: int
    source_name: str
    # True when source_timestamp_s came from the media backend, not arrival time.
    has_source_timestamp: bool


@dataclass
class CameraHealth:
    connected: bool
    frames_received: int
    last_arrival_monotonic: Optional[float]
    reconnect_count: int
    last_error: Optional[str]
    stale: bool = False
    frozen: bool = False


class CaptureWorker:
    """Background reader for a single video source."""

    def __init__(
        self,
        source: SourceSpec,
        name: str,
        buffer_size: int = 2,
        reconnect_delay_s: float = 1.0,
        backend: Optional[int] = None,
        *,
        open_timeout_ms: int = 8000,
        read_timeout_ms: int = 5000,
        stale_timeout_s: float = 2.0,
        freeze_timeout_s: float = 3.0,
    ) -> None:
        self.source = source
        self.name = name
        self.buffer_size = max(1, int(buffer_size))
        self.reconnect_delay_s = float(reconnect_delay_s)
        self.backend = backend
        self.open_timeout_ms = int(open_timeout_ms)
        self.read_timeout_ms = int(read_timeout_ms)
        self.stale_timeout_s = float(stale_timeout_s)
        self.freeze_timeout_s = float(freeze_timeout_s)

        self._lock = threading.Lock()
        self._buffer: Deque[FramePacket] = deque(maxlen=self.buffer_size)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_id = 0
        self._health = CameraHealth(
            connected=False,
            frames_received=0,
            last_arrival_monotonic=None,
            reconnect_count=0,
            last_error=None,
        )
        self._last_signature: Optional[Tuple[int, ...]] = None
        self._signature_changed_monotonic: Optional[float] = None
        # File sources should not spin reconnect forever after EOF.
        self._is_file = isinstance(source, str) and _looks_like_file(source)
        self._is_network = isinstance(source, str) and _looks_like_network(source)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"CaptureWorker-{self.name}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._release_cap()
        with self._lock:
            self._buffer.clear()

    def get_latest(self) -> Optional[FramePacket]:
        with self._lock:
            if not self._buffer:
                return None
            return self._buffer[-1]

    def pop_latest(self) -> Optional[FramePacket]:
        with self._lock:
            if not self._buffer:
                return None
            packet = self._buffer[-1]
            self._buffer.clear()
            return packet

    def snapshot_buffer(self) -> List[FramePacket]:
        with self._lock:
            return list(self._buffer)

    def clear_buffer(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._last_signature = None
            self._signature_changed_monotonic = None

    def discard_up_to(self, frame_id: int) -> None:
        """Drop buffered frames at or before ``frame_id`` so pairs are not reused."""
        with self._lock:
            while self._buffer and self._buffer[0].frame_id <= int(frame_id):
                self._buffer.popleft()

    def health(self) -> CameraHealth:
        now = time.monotonic()
        with self._lock:
            last = self._health.last_arrival_monotonic
            stale = False
            frozen = False
            if last is None:
                stale = self._health.frames_received > 0 or self._health.reconnect_count > 0
            else:
                age = now - last
                if age > self.stale_timeout_s:
                    stale = True
                if (
                    self._signature_changed_monotonic is not None
                    and (now - self._signature_changed_monotonic) > self.freeze_timeout_s
                    and not stale
                ):
                    frozen = True
            connected = bool(self._health.connected) and not stale
            return CameraHealth(
                connected=connected,
                frames_received=self._health.frames_received,
                last_arrival_monotonic=self._health.last_arrival_monotonic,
                reconnect_count=self._health.reconnect_count,
                last_error=self._health.last_error,
                stale=stale,
                frozen=frozen,
            )

    def _open_cap(self) -> bool:
        self._release_cap()
        self.clear_buffer()
        backend = self.backend
        if backend is None and self._is_network:
            backend = cv2.CAP_FFMPEG
        try:
            # Prefer the constructor form used successfully with Cosmostreamer RTSP.
            if backend is not None:
                cap = cv2.VideoCapture(self.source, backend)
            else:
                cap = cv2.VideoCapture(self.source)
        except Exception as exc:  # noqa: BLE001 - surface backend failures
            with self._lock:
                self._health.connected = False
                self._health.last_error = str(exc)
            return False
        if not cap.isOpened():
            cap.release()
            with self._lock:
                self._health.connected = False
                self._health.last_error = f"Failed to open source: {self.source}"
            return False
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        # OpenCV only honors these on some backends; set after open when possible.
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            try:
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms)
            except Exception:
                pass
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            try:
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms)
            except Exception:
                pass
        self._cap = cap
        with self._lock:
            self._health.connected = True
            self._health.last_error = None
            self._last_signature = None
            self._signature_changed_monotonic = time.monotonic()
        return True

    def _release_cap(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        with self._lock:
            self._health.connected = False

    def _read_source_timestamp_s(self) -> Tuple[Optional[float], bool]:
        """Return (timestamp_seconds, is_genuine_source_ts)."""
        if self._cap is None:
            return None, False
        try:
            msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        except Exception:
            return None, False
        # Many live camera backends return 0 forever; treat that as unavailable.
        if not np.isfinite(msec) or msec <= 0.0:
            return None, False
        return msec / 1000.0, True

    @staticmethod
    def _frame_signature(frame: np.ndarray) -> Tuple[int, ...]:
        """Cheap content fingerprint for freeze detection (not cryptographic)."""
        small = cv2.resize(frame, (16, 16), interpolation=cv2.INTER_AREA)
        return tuple(int(v) for v in small.reshape(-1)[::8])

    def _run(self) -> None:
        eof_reached = False
        while not self._stop.is_set():
            if self._cap is None or not self._cap.isOpened():
                if eof_reached and self._is_file:
                    break
                opened = self._open_cap()
                if not opened:
                    with self._lock:
                        self._health.reconnect_count += 1
                    self._stop.wait(self.reconnect_delay_s)
                    continue

            ok, frame = self._cap.read()
            arrival = time.monotonic()
            if not ok or frame is None:
                with self._lock:
                    self._health.connected = False
                    self._health.last_error = "Frame read failed"
                self._release_cap()
                self.clear_buffer()
                if self._is_file:
                    eof_reached = True
                    break
                with self._lock:
                    self._health.reconnect_count += 1
                self._stop.wait(self.reconnect_delay_s)
                continue

            source_ts, has_source_ts = self._read_source_timestamp_s()
            signature = self._frame_signature(frame)
            with self._lock:
                if signature != self._last_signature:
                    self._last_signature = signature
                    self._signature_changed_monotonic = arrival
                self._frame_id += 1
                packet = FramePacket(
                    frame=frame,
                    arrival_monotonic=arrival,
                    source_timestamp_s=source_ts,
                    frame_id=self._frame_id,
                    source_name=self.name,
                    has_source_timestamp=has_source_ts,
                )
                self._buffer.append(packet)
                self._health.connected = True
                self._health.frames_received += 1
                self._health.last_arrival_monotonic = arrival
                self._health.last_error = None


def _looks_like_file(source: str) -> bool:
    lower = source.lower()
    if lower.startswith(("rtsp://", "rtsps://", "http://", "https://", "udp://", "tcp://")):
        return False
    return True


def _looks_like_network(source: str) -> bool:
    lower = source.lower()
    return lower.startswith(
        ("rtsp://", "rtsps://", "http://", "https://", "udp://", "tcp://")
    )


def get_video(source: SourceSpec, backend: Optional[int] = None):
    """Open a VideoCapture for simple / calibration use (blocking, no thread)."""
    if backend is not None:
        video = cv2.VideoCapture(source, backend)
    else:
        video = cv2.VideoCapture(source)
    if not video.isOpened():
        print(f"Error: could not open video source: {source}")
        video.release()
        return None
    print(f"Video feed connection success: {source}")
    return video


def get_video_inputs(sources, backend: Optional[int] = None):
    """Open multiple sources; release all if any fail."""
    cameras = []
    for source in sources:
        video = get_video(source, backend=backend)
        if video is not None:
            cameras.append(video)
        else:
            for camera in cameras:
                camera.release()
            return []
    return cameras


def get_frame(video):
    success, frame = video.read()
    if success:
        return frame
    return None


class StereoCapture:
    """Paired left/right capture workers with health summaries."""

    def __init__(
        self,
        left_source: SourceSpec,
        right_source: SourceSpec,
        buffer_size: int = 2,
        reconnect_delay_s: float = 1.0,
        backend: Optional[int] = None,
        *,
        open_timeout_ms: int = 8000,
        read_timeout_ms: int = 5000,
        stale_timeout_s: float = 2.0,
        freeze_timeout_s: float = 3.0,
    ) -> None:
        common = dict(
            buffer_size=buffer_size,
            reconnect_delay_s=reconnect_delay_s,
            backend=backend,
            open_timeout_ms=open_timeout_ms,
            read_timeout_ms=read_timeout_ms,
            stale_timeout_s=stale_timeout_s,
            freeze_timeout_s=freeze_timeout_s,
        )
        self.left = CaptureWorker(left_source, "left", **common)
        self.right = CaptureWorker(right_source, "right", **common)

    def start(self) -> None:
        self.left.start()
        self.right.start()

    def stop(self) -> None:
        self.left.stop()
        self.right.stop()

    def health(self) -> Dict[str, CameraHealth]:
        return {"left": self.left.health(), "right": self.right.health()}

    def __enter__(self) -> "StereoCapture":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
