"""Best-effort stereo frame pairing for independent camera streams.

The two DJI O4 Pro systems are independent wireless video sources. They are
not hardware-genlocked. Software pairing does NOT establish true exposure
synchronization.

Default pairing clock
---------------------
Local process arrival time (monotonic) is the only shared time base for
independent RTSP cameras. Per-stream OpenCV / container PTS values usually
have different origins and must not be subtracted across cameras. Those
source timestamps are still logged for diagnostics.

Computer arrival times include encode / radio / network latency and are not
true camera exposure times. Reject pairs that exceed the configured maximum
arrival difference or that are stale relative to now.

A reported pair delta of 0.000 ms usually means both frames were stamped with
``time.monotonic()`` values that agree within a millisecond of UI rounding, not
that the two cameras exposed at the same instant. Matching arrival times does
not establish true exposure synchronization.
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
    # True only when an explicitly enabled shared source-clock path was used.
    used_source_timestamps: bool
    paired_monotonic: float
    # How the pair delta was measured.
    timestamp_reference: str  # arrival_monotonic | source_pts


@dataclass
class SyncStatus:
    ok: bool
    reason: str
    pair_delta_s: Optional[float] = None
    arrival_delta_s: Optional[float] = None
    source_pts_delta_s: Optional[float] = None
    left_age_s: Optional[float] = None
    right_age_s: Optional[float] = None
    left_connected: bool = False
    right_connected: bool = False
    timestamp_reference: str = "arrival_monotonic"
    diagnostics: str = ""


def arrival_delta_s(left: FramePacket, right: FramePacket) -> float:
    return abs(float(left.arrival_monotonic) - float(right.arrival_monotonic))


def source_pts_delta_s(left: FramePacket, right: FramePacket) -> Optional[float]:
    if (
        left.has_source_timestamp
        and right.has_source_timestamp
        and left.source_timestamp_s is not None
        and right.source_timestamp_s is not None
    ):
        return abs(float(left.source_timestamp_s) - float(right.source_timestamp_s))
    return None


def pair_from_buffers(
    left_packets: List[FramePacket],
    right_packets: List[FramePacket],
    max_pair_delta_s: float,
    max_frame_age_s: float,
    now_monotonic: Optional[float] = None,
    *,
    allow_cross_stream_source_pts: bool = False,
) -> Tuple[Optional[StereoPair], SyncStatus]:
    """Select the closest in-time left/right pair from bounded buffers.

    By default, only local arrival times are compared. Cross-stream source PTS
    pairing is opt-in and disabled for independent RTSP cameras.
    """
    now = time.monotonic() if now_monotonic is None else now_monotonic
    if not left_packets or not right_packets:
        return None, SyncStatus(False, "missing_frames")

    use_source = bool(allow_cross_stream_source_pts)
    best: Optional[Tuple[float, FramePacket, FramePacket, bool, str]] = None

    for left in left_packets:
        left_age = now - left.arrival_monotonic
        if left_age > max_frame_age_s:
            continue
        for right in right_packets:
            right_age = now - right.arrival_monotonic
            if right_age > max_frame_age_s:
                continue

            arrival_delta = arrival_delta_s(left, right)
            pts_delta = source_pts_delta_s(left, right)
            if use_source and pts_delta is not None:
                delta = pts_delta
                used_source = True
                reference = "source_pts"
            else:
                delta = arrival_delta
                used_source = False
                reference = "arrival_monotonic"

            if delta > max_pair_delta_s:
                continue
            if best is None or delta < best[0]:
                best = (delta, left, right, used_source, reference)

    left_latest = left_packets[-1]
    right_latest = right_packets[-1]
    arrival_now = arrival_delta_s(left_latest, right_latest)
    pts_now = source_pts_delta_s(left_latest, right_latest)
    diag_parts = [
        f"arrival_delta_ms={arrival_now * 1000.0:.1f}",
        f"left_age_ms={(now - left_latest.arrival_monotonic) * 1000.0:.1f}",
        f"right_age_ms={(now - right_latest.arrival_monotonic) * 1000.0:.1f}",
        f"left_has_src_pts={int(left_latest.has_source_timestamp)}",
        f"right_has_src_pts={int(right_latest.has_source_timestamp)}",
    ]
    if pts_now is not None:
        diag_parts.append(f"source_pts_delta_ms={pts_now * 1000.0:.1f}")
        if not use_source:
            diag_parts.append("source_pts_ignored=1")
    diagnostics = " ".join(diag_parts)

    if best is None:
        return None, SyncStatus(
            False,
            "no_pair_within_tolerance",
            pair_delta_s=arrival_now,
            arrival_delta_s=arrival_now,
            source_pts_delta_s=pts_now,
            left_age_s=now - left_latest.arrival_monotonic,
            right_age_s=now - right_latest.arrival_monotonic,
            timestamp_reference="arrival_monotonic",
            diagnostics=diagnostics,
        )

    delta, left, right, used_source, reference = best
    pair = StereoPair(
        left=left,
        right=right,
        pair_delta_s=delta,
        used_source_timestamps=used_source,
        paired_monotonic=now,
        timestamp_reference=reference,
    )
    return pair, SyncStatus(
        True,
        "ok",
        pair_delta_s=delta,
        arrival_delta_s=arrival_delta_s(left, right),
        source_pts_delta_s=source_pts_delta_s(left, right),
        left_age_s=now - left.arrival_monotonic,
        right_age_s=now - right.arrival_monotonic,
        timestamp_reference=reference,
        diagnostics=diagnostics,
    )


def get_synchronized_pair(
    stereo: StereoCapture,
    max_pair_delta_s: float,
    max_frame_age_s: float,
    *,
    allow_cross_stream_source_pts: bool = False,
) -> Tuple[Optional[StereoPair], SyncStatus]:
    """Pair frames from a live StereoCapture using local arrival times."""
    left_health = stereo.left.health()
    right_health = stereo.right.health()
    pair, status = pair_from_buffers(
        stereo.left.snapshot_buffer(),
        stereo.right.snapshot_buffer(),
        max_pair_delta_s=max_pair_delta_s,
        max_frame_age_s=max_frame_age_s,
        allow_cross_stream_source_pts=allow_cross_stream_source_pts,
    )
    status.left_connected = left_health.connected
    status.right_connected = right_health.connected
    if pair is None:
        if not left_health.connected or not right_health.connected:
            status.reason = "camera_disconnected"
        elif left_health.stale or right_health.stale:
            status.reason = "camera_stale"
        elif left_health.frozen or right_health.frozen:
            status.reason = "camera_frozen"
    return pair, status


def connection_summary(health: dict) -> str:
    left: CameraHealth = health["left"]
    right: CameraHealth = health["right"]

    def fmt(side: str, h: CameraHealth) -> str:
        if h.frozen:
            state = "FROZEN"
        elif h.stale:
            state = "STALE"
        elif h.connected:
            state = "OK"
        else:
            state = "DOWN"
        return f"{side}:{state}"

    return f"{fmt('L', left)} {fmt('R', right)}"
