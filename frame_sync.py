"""Best-effort stereo frame pairing for independent camera streams.

The two DJI O4 Pro Air Units are independent wireless systems. They are not
hardware-genlocked stereo cameras. Pairing therefore uses the best available
timestamps:

  1. Genuine source timestamps (e.g. container PTS via CAP_PROP_POS_MSEC)
     when both sides provide them.
  2. Otherwise, computer-side arrival monotonic times.

Computer arrival times include variable encode / radio / network latency and
must not be treated as true exposure times. Reject pairs that exceed the
configured maximum timing difference or that are stale relative to now.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from video_input import CameraHealth, FramePacket, StereoCapture


@dataclass
class StereoPair:
    left: FramePacket
    right: FramePacket
    # Absolute timing difference used for pairing (seconds).
    pair_delta_s: float
    # True when both frames contributed genuine source timestamps.
    used_source_timestamps: bool
    paired_monotonic: float


@dataclass
class SyncStatus:
    ok: bool
    reason: str
    pair_delta_s: Optional[float] = None
    left_age_s: Optional[float] = None
    right_age_s: Optional[float] = None
    left_connected: bool = False
    right_connected: bool = False


def _pair_time_s(packet: FramePacket) -> float:
    """Timestamp used for cross-camera pairing."""
    if packet.has_source_timestamp and packet.source_timestamp_s is not None:
        return float(packet.source_timestamp_s)
    return float(packet.arrival_monotonic)


def pair_from_buffers(
    left_packets: List[FramePacket],
    right_packets: List[FramePacket],
    max_pair_delta_s: float,
    max_frame_age_s: float,
    now_monotonic: Optional[float] = None,
) -> Tuple[Optional[StereoPair], SyncStatus]:
    """Select the closest in-time left/right pair from bounded buffers."""
    now = time.monotonic() if now_monotonic is None else now_monotonic
    if not left_packets or not right_packets:
        return None, SyncStatus(False, "missing_frames")

    best: Optional[Tuple[float, FramePacket, FramePacket, bool]] = None
    for left in left_packets:
        left_age = now - left.arrival_monotonic
        if left_age > max_frame_age_s:
            continue
        for right in right_packets:
            right_age = now - right.arrival_monotonic
            if right_age > max_frame_age_s:
                continue
            used_source = (
                left.has_source_timestamp and right.has_source_timestamp
            )
            # Only compare source timestamps against each other when both exist;
            # otherwise compare arrival clocks (same time base).
            if used_source:
                delta = abs(_pair_time_s(left) - _pair_time_s(right))
            else:
                delta = abs(left.arrival_monotonic - right.arrival_monotonic)
                used_source = False
            if delta > max_pair_delta_s:
                continue
            if best is None or delta < best[0]:
                best = (delta, left, right, used_source)

    if best is None:
        # Provide diagnostic ages from newest frames even if pairing failed.
        left_latest = left_packets[-1]
        right_latest = right_packets[-1]
        return None, SyncStatus(
            False,
            "no_pair_within_tolerance",
            pair_delta_s=abs(
                left_latest.arrival_monotonic - right_latest.arrival_monotonic
            ),
            left_age_s=now - left_latest.arrival_monotonic,
            right_age_s=now - right_latest.arrival_monotonic,
        )

    delta, left, right, used_source = best
    pair = StereoPair(
        left=left,
        right=right,
        pair_delta_s=delta,
        used_source_timestamps=used_source,
        paired_monotonic=now,
    )
    return pair, SyncStatus(
        True,
        "ok",
        pair_delta_s=delta,
        left_age_s=now - left.arrival_monotonic,
        right_age_s=now - right.arrival_monotonic,
    )


def get_synchronized_pair(
    stereo: StereoCapture,
    max_pair_delta_s: float,
    max_frame_age_s: float,
) -> Tuple[Optional[StereoPair], SyncStatus]:
    """Pair frames from a live StereoCapture."""
    left_health = stereo.left.health()
    right_health = stereo.right.health()
    pair, status = pair_from_buffers(
        stereo.left.snapshot_buffer(),
        stereo.right.snapshot_buffer(),
        max_pair_delta_s=max_pair_delta_s,
        max_frame_age_s=max_frame_age_s,
    )
    status.left_connected = left_health.connected
    status.right_connected = right_health.connected
    if pair is None and (not left_health.connected or not right_health.connected):
        status.reason = "camera_disconnected"
    return pair, status


def connection_summary(health: dict) -> str:
    left: CameraHealth = health["left"]
    right: CameraHealth = health["right"]
    def fmt(side: str, h: CameraHealth) -> str:
        state = "OK" if h.connected else "DOWN"
        return f"{side}:{state}"
    return f"{fmt('L', left)} {fmt('R', right)}"
