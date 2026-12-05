"""VFS Flight Operations GCO monitor (Tkinter).

OpenCV HighGUI proved insufficient for clean window-close handling, resize, and
an Exit control on the target Windows ground computer. Tkinter is used instead
because it ships with CPython and needs no extra packages. Capture and stereo
inference run off the UI thread; this module only renders the latest snapshot.
"""

from __future__ import annotations

import queue
import tkinter as tk
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from config import DisplayConfig, ObstacleConfig
from obstacle import ObstacleMeasurement, WarningState, roi_abs_box


_STATE_COLORS = {
    WarningState.GREEN: "#3CB43C",
    WarningState.YELLOW: "#E6B800",
    WarningState.RED: "#D62828",
    WarningState.GRAY: "#6E6E6E",
}

_STATE_BGR = {
    WarningState.GREEN: (60, 180, 60),
    WarningState.YELLOW: (0, 220, 255),
    WarningState.RED: (40, 40, 220),
    WarningState.GRAY: (110, 110, 110),
}


@dataclass
class HistorySample:
    t_monotonic: float
    distance_m: Optional[float]
    valid: bool


@dataclass
class MonitorSnapshot:
    """One UI update produced by the processing worker."""

    left_bgr: Optional[np.ndarray] = None
    right_bgr: Optional[np.ndarray] = None
    measurement: Optional[ObstacleMeasurement] = None
    status: Dict[str, str] = field(default_factory=dict)
    calibration_notice: Optional[str] = None
    history: Optional[Deque[HistorySample]] = None
    shutdown: bool = False


def colorize_depth(
    depth_m: np.ndarray,
    max_m: float = 20.0,
) -> np.ndarray:
    """Colorize metric depth for optional debug/recording (BGR)."""
    depth = np.asarray(depth_m, dtype=np.float32)
    vis = np.zeros((*depth.shape, 3), dtype=np.uint8)
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        vis[:] = (40, 40, 40)
        return vis
    clipped = np.clip(depth, 0.0, max_m)
    norm = 1.0 - (clipped / max_m)
    norm_u8 = np.zeros(depth.shape, dtype=np.uint8)
    norm_u8[valid] = (norm[valid] * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO)
    vis[valid] = colored[valid]
    vis[~valid] = (40, 40, 40)
    return vis


def annotate_camera_feed(
    frame_bgr: np.ndarray,
    measurement: ObstacleMeasurement,
    obstacle_cfg: ObstacleConfig,
    label: str,
    *,
    available: bool = True,
) -> np.ndarray:
    """Draw ROI / marker overlays for one camera panel."""
    if frame_bgr is None or not available:
        canvas = np.full((360, 640, 3), 28, dtype=np.uint8)
        cv2.putText(
            canvas,
            f"{label}: UNAVAILABLE",
            (40, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (180, 180, 180),
            2,
            cv2.LINE_AA,
        )
        return canvas

    out = frame_bgr.copy()
    h, w = out.shape[:2]
    x0, y0, x1, y1 = roi_abs_box(h, w, obstacle_cfg.roi_norm)
    color = _STATE_BGR.get(measurement.warning_state, _STATE_BGR[WarningState.GRAY])
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), color, 2)
    if measurement.valid and measurement.image_xy is not None:
        cx, cy = measurement.image_xy
        cv2.drawMarker(out, (cx, cy), color, cv2.MARKER_CROSS, 24, 2)
    cv2.putText(
        out,
        label,
        (12, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    return out


def compose_monitor_frame(
    left_bgr: np.ndarray,
    depth_m: Optional[np.ndarray],
    measurement: ObstacleMeasurement,
    obstacle_cfg: ObstacleConfig,
    display_cfg: DisplayConfig,
    right_bgr: Optional[np.ndarray] = None,
    hud: Optional[Dict[str, str]] = None,
    obstacle_mask: Optional[np.ndarray] = None,
    calibration_notice: Optional[str] = None,
) -> np.ndarray:
    """Legacy mosaic used for optional video recording / headless debug dumps."""
    left = annotate_camera_feed(left_bgr, measurement, obstacle_cfg, "LEFT")
    panels = [left]
    if display_cfg.show_right and right_bgr is not None:
        panels.append(annotate_camera_feed(right_bgr, measurement, obstacle_cfg, "RIGHT"))
    if display_cfg.show_depth and depth_m is not None:
        depth_vis = colorize_depth(depth_m, max_m=display_cfg.depth_vis_max_m)
        panels.append(depth_vis)
    h = panels[0].shape[0]
    mosaic = np.concatenate(
        [
            cv2.resize(
                p,
                (int(round(p.shape[1] * h / p.shape[0])), h),
                interpolation=cv2.INTER_AREA,
            )
            for p in panels
        ],
        axis=1,
    )
    if mosaic.shape[1] > display_cfg.max_display_width:
        scale = display_cfg.max_display_width / float(mosaic.shape[1])
        mosaic = cv2.resize(
            mosaic,
            (display_cfg.max_display_width, max(1, int(round(mosaic.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    banner_h = 72
    color = _STATE_BGR.get(measurement.warning_state, _STATE_BGR[WarningState.GRAY])
    banner = np.full((banner_h, mosaic.shape[1], 3), color, dtype=np.uint8)
    dist = (
        f"{measurement.distance_m:.2f} m"
        if measurement.valid and measurement.distance_m is not None
        else "NO VALID RANGE"
    )
    cv2.putText(
        banner,
        f"Nearest obstacle: {dist}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    if calibration_notice:
        cv2.putText(
            banner,
            calibration_notice.replace("\u2014", "-"),
            (12, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
    return np.concatenate([banner, mosaic], axis=0)


def _bgr_to_photo(frame_bgr: np.ndarray, max_w: int, max_h: int) -> tk.PhotoImage:
    """Resize preserving aspect ratio and convert to a Tk PhotoImage (no Pillow).

    Uses binary PPM so UI encoding stays cheap compared with PNG on 1080p feeds.
    """
    h, w = frame_bgr.shape[:2]
    scale = min(max_w / float(w), max_h / float(h), 1.0)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    if (nw, nh) != (w, h):
        frame_bgr = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    header = f"P6\n{nw} {nh}\n255\n".encode("ascii")
    return tk.PhotoImage(data=header + rgb.tobytes())


class GcoMonitorApp:
    """Dark-themed GCO monitor driven by a queue of MonitorSnapshot updates."""

    def __init__(
        self,
        update_queue: "queue.Queue[MonitorSnapshot]",
        stop_event,
        *,
        display_cfg: Optional[DisplayConfig] = None,
        obstacle_cfg: Optional[ObstacleConfig] = None,
        calibration_notice: Optional[str] = None,
    ) -> None:
        self.update_queue = update_queue
        self.stop_event = stop_event
        self.display_cfg = display_cfg or DisplayConfig()
        self.obstacle_cfg = obstacle_cfg or ObstacleConfig()
        self.calibration_notice = calibration_notice
        self._history: Deque[HistorySample] = deque()
        self._photos: Dict[str, tk.PhotoImage] = {}
        self._closed = False

        title = self.display_cfg.window_title or self.display_cfg.window_name
        # Avoid broken Unicode / em-dash titles on Windows.
        title = title.replace("\u2014", "-").replace("\u2013", "-")

        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg="#121417")
        self.root.minsize(1100, 720)
        self.root.protocol("WM_DELETE_WINDOW", self.request_exit)
        self.root.bind("<Escape>", lambda _e: self.request_exit())
        self.root.bind("<q>", lambda _e: self.request_exit())
        self.root.bind("<Q>", lambda _e: self.request_exit())

        self._build()
        self.root.after(self.display_cfg.ui_poll_ms, self._poll)

    def _build(self) -> None:
        bg = "#121417"
        panel = "#1B1F24"
        text = "#E8EAED"
        muted = "#9AA0A6"

        header = tk.Frame(self.root, bg=bg)
        header.pack(fill="x", padx=16, pady=(12, 4))
        tk.Label(
            header,
            text="VFS Flight Operations / Stereo Obstacle Monitor",
            bg=bg,
            fg=text,
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")
        self.exit_btn = tk.Button(
            header,
            text="Exit",
            command=self.request_exit,
            bg="#3A3F46",
            fg=text,
            activebackground="#50565E",
            activeforeground=text,
            relief="flat",
            padx=16,
            pady=4,
            font=("Segoe UI", 10, "bold"),
        )
        self.exit_btn.pack(side="right")

        self.test_banner = tk.Label(
            self.root,
            text="",
            bg="#7A1212",
            fg="#FFFFFF",
            font=("Segoe UI", 11, "bold"),
            pady=4,
        )
        if self.calibration_notice:
            self.test_banner.configure(
                text=self.calibration_notice.replace("\u2014", "-")
            )
            self.test_banner.pack(fill="x", padx=16, pady=(0, 6))

        distance_row = tk.Frame(self.root, bg=panel)
        distance_row.pack(fill="x", padx=16, pady=6)
        self.distance_label = tk.Label(
            distance_row,
            text="--.- m",
            bg=panel,
            fg=text,
            font=("Segoe UI", 42, "bold"),
        )
        self.distance_label.pack(side="left", padx=16, pady=8)
        meta = tk.Frame(distance_row, bg=panel)
        meta.pack(side="left", fill="y", padx=8, pady=8)
        self.validity_label = tk.Label(
            meta, text="Measurement: INVALID", bg=panel, fg=muted, font=("Segoe UI", 12)
        )
        self.validity_label.pack(anchor="w")
        self.state_label = tk.Label(
            meta, text="State: GRAY", bg=panel, fg=muted, font=("Segoe UI", 12)
        )
        self.state_label.pack(anchor="w")
        self.threshold_label = tk.Label(
            meta,
            text=f"Warning threshold: {self.obstacle_cfg.warning_m:.1f} m",
            bg=panel,
            fg=muted,
            font=("Segoe UI", 12),
        )
        self.threshold_label.pack(anchor="w")
        self.runtime_label = tk.Label(
            meta, text="Session: 0:00", bg=panel, fg=muted, font=("Segoe UI", 12)
        )
        self.runtime_label.pack(anchor="w")

        feeds = tk.Frame(self.root, bg=bg)
        feeds.pack(fill="both", expand=True, padx=16, pady=6)
        feeds.columnconfigure(0, weight=1, uniform="cams")
        feeds.columnconfigure(1, weight=1, uniform="cams")
        feeds.rowconfigure(0, weight=1)

        left_box = tk.Frame(feeds, bg=panel)
        left_box.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        right_box = tk.Frame(feeds, bg=panel)
        right_box.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(left_box, text="LEFT CAMERA", bg=panel, fg=muted, font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=8, pady=(6, 0)
        )
        tk.Label(right_box, text="RIGHT CAMERA", bg=panel, fg=muted, font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=8, pady=(6, 0)
        )
        self.left_feed = tk.Label(left_box, bg="#0B0D10")
        self.left_feed.pack(fill="both", expand=True, padx=8, pady=8)
        self.right_feed = tk.Label(right_box, bg="#0B0D10")
        self.right_feed.pack(fill="both", expand=True, padx=8, pady=8)

        bottom = tk.Frame(self.root, bg=bg)
        bottom.pack(fill="both", expand=False, padx=16, pady=(0, 12))
        bottom.columnconfigure(0, weight=2)
        bottom.columnconfigure(1, weight=1)

        graph_box = tk.Frame(bottom, bg=panel)
        graph_box.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(
            graph_box,
            text="Obstacle distance history (30 s)",
            bg=panel,
            fg=muted,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", padx=8, pady=(6, 0))
        self.graph = tk.Canvas(graph_box, bg="#0B0D10", height=160, highlightthickness=0)
        self.graph.pack(fill="both", expand=True, padx=8, pady=8)

        status_box = tk.Frame(bottom, bg=panel)
        status_box.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(
            status_box,
            text="System status",
            bg=panel,
            fg=muted,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", padx=8, pady=(6, 0))
        self.status_vars: Dict[str, tk.StringVar] = {}
        for key, label in (
            ("left_cam", "Left camera"),
            ("right_cam", "Right camera"),
            ("sync", "Frame sync"),
            ("fps", "Processing FPS"),
            ("inference_ms", "Stereo latency"),
            ("pair_delta_ms", "Pair delta"),
            ("runtime", "Session runtime"),
            ("backend", "Stereo backend"),
            ("logging", "Data logging"),
            ("calibration", "Calibration"),
        ):
            row = tk.Frame(status_box, bg=panel)
            row.pack(fill="x", padx=8, pady=1)
            tk.Label(row, text=f"{label}:", bg=panel, fg=muted, width=16, anchor="w").pack(
                side="left"
            )
            var = tk.StringVar(value="--")
            self.status_vars[key] = var
            tk.Label(row, textvariable=var, bg=panel, fg=text, anchor="w").pack(
                side="left", fill="x", expand=True
            )

        self.debug_var = tk.StringVar(value="")
        self._diagnostics_visible = bool(self.display_cfg.show_debug_panel)
        diag_header = tk.Frame(self.root, bg=bg)
        diag_header.pack(fill="x", padx=16, pady=(0, 4))
        self.diag_btn = tk.Button(
            diag_header,
            text="Show diagnostics",
            command=self._toggle_diagnostics,
            bg="#2A2F36",
            fg=muted,
            activebackground="#3A3F46",
            activeforeground=text,
            relief="flat",
            padx=10,
            pady=2,
            font=("Segoe UI", 9),
        )
        self.diag_btn.pack(side="left")
        self.debug_label = tk.Label(
            self.root,
            textvariable=self.debug_var,
            bg=bg,
            fg="#7A8088",
            font=("Consolas", 9),
            anchor="nw",
            justify="left",
            wraplength=1080,
        )
        if self._diagnostics_visible:
            self.diag_btn.configure(text="Hide diagnostics")
            self.debug_label.pack(fill="x", padx=16, pady=(0, 8))

    def request_exit(self) -> None:
        if self._closed:
            return
        self.stop_event.set()
        self._closed = True
        try:
            self.root.quit()
        except Exception:
            pass

    def _toggle_diagnostics(self) -> None:
        self._diagnostics_visible = not self._diagnostics_visible
        if self._diagnostics_visible:
            self.diag_btn.configure(text="Hide diagnostics")
            self.debug_label.pack(fill="x", padx=16, pady=(0, 8))
        else:
            self.diag_btn.configure(text="Show diagnostics")
            self.debug_label.pack_forget()

    def run(self) -> None:
        try:
            self.root.mainloop()
        finally:
            self.request_exit()
            try:
                self.root.destroy()
            except Exception:
                pass

    def _poll(self) -> None:
        if self.stop_event.is_set():
            self.request_exit()
            return
        latest: Optional[MonitorSnapshot] = None
        try:
            while True:
                latest = self.update_queue.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            if latest.shutdown:
                self.request_exit()
                return
            self._apply(latest)
        if not self._closed:
            self.root.after(self.display_cfg.ui_poll_ms, self._poll)

    def _apply(self, snap: MonitorSnapshot) -> None:
        measurement = snap.measurement or ObstacleMeasurement(
            distance_m=None,
            image_xy=None,
            valid=False,
            warning_state=WarningState.GRAY,
            reason="waiting",
        )
        color = _STATE_COLORS.get(measurement.warning_state, _STATE_COLORS[WarningState.GRAY])
        notice = snap.calibration_notice or self.calibration_notice
        synthetic = bool(notice)
        if measurement.valid and measurement.distance_m is not None:
            self.distance_label.configure(text=f"{measurement.distance_m:.2f} m", fg=color)
            validity = (
                "Measurement: TEST ESTIMATE"
                if synthetic
                else "Measurement: VALID"
            )
            self.validity_label.configure(text=validity, fg="#E8EAED")
        else:
            reason = (measurement.reason or "").lower()
            if "disconnect" in reason:
                invalid_text = "Measurement: INVALID (camera disconnected)"
            elif "stale" in reason or "frozen" in reason:
                invalid_text = "Measurement: INVALID (stale/frozen feed)"
            elif "sync" in reason or "pair" in reason:
                invalid_text = "Measurement: INVALID (unsynchronized)"
            else:
                invalid_text = "Measurement: INVALID"
            self.distance_label.configure(text="NO VALID RANGE", fg=color)
            self.validity_label.configure(text=invalid_text, fg="#E8EAED")
        self.state_label.configure(
            text=f"State: {measurement.warning_state.value.upper()} | {measurement.reason}",
            fg=color,
        )
        if "runtime" in snap.status:
            self.runtime_label.configure(text=f"Session: {snap.status['runtime']}")

        if notice:
            self.test_banner.configure(text=notice.replace("\u2014", "-"))
            if not self.test_banner.winfo_ismapped():
                self.test_banner.pack(fill="x", padx=16, pady=(0, 6), after=self.root.winfo_children()[0])

        left_state = snap.status.get("left_cam", "DOWN")
        right_state = snap.status.get("right_cam", "DOWN")
        left_ok = left_state.startswith("OK")
        right_ok = right_state.startswith("OK")
        left_img = annotate_camera_feed(
            snap.left_bgr if snap.left_bgr is not None else np.zeros((360, 640, 3), np.uint8),
            measurement,
            self.obstacle_cfg,
            f"LEFT ({left_state})",
            available=snap.left_bgr is not None and left_ok,
        )
        right_img = annotate_camera_feed(
            snap.right_bgr if snap.right_bgr is not None else np.zeros((360, 640, 3), np.uint8),
            measurement,
            self.obstacle_cfg,
            f"RIGHT ({right_state})",
            available=snap.right_bgr is not None and right_ok,
        )
        self._set_feed(self.left_feed, "left", left_img)
        self._set_feed(self.right_feed, "right", right_img)

        for key, var in self.status_vars.items():
            if key in snap.status:
                var.set(snap.status[key])

        if snap.history is not None:
            self._history = snap.history
        self._draw_history()

        debug = snap.status.get("debug", "")
        if debug:
            self.debug_var.set(debug)
            # Keep wrap length matched to the current window width.
            self.debug_label.configure(wraplength=max(640, self.root.winfo_width() - 48))

    def _set_feed(self, widget: tk.Label, key: str, frame_bgr: np.ndarray) -> None:
        widget.update_idletasks()
        max_w = max(320, widget.winfo_width() - 8)
        max_h = max(180, widget.winfo_height() - 8)
        photo = _bgr_to_photo(frame_bgr, max_w, max_h)
        self._photos[key] = photo
        widget.configure(image=photo)

    def _draw_history(self) -> None:
        canvas = self.graph
        canvas.update_idletasks()
        width = max(200, canvas.winfo_width())
        height = max(120, canvas.winfo_height())
        canvas.delete("all")
        canvas.configure(width=width, height=height)

        pad_l, pad_r, pad_t, pad_b = 36, 12, 10, 22
        plot_w = max(1, width - pad_l - pad_r)
        plot_h = max(1, height - pad_t - pad_b)
        warn = float(self.obstacle_cfg.warning_m)
        y_max = max(warn * 1.5, 10.0)

        def y_of(dist: float) -> float:
            return pad_t + (1.0 - (dist / y_max)) * plot_h

        # Grid + warning threshold.
        canvas.create_rectangle(
            pad_l, pad_t, pad_l + plot_w, pad_t + plot_h, outline="#2A2F36", fill="#0B0D10"
        )
        warn_y = y_of(warn)
        canvas.create_line(pad_l, warn_y, pad_l + plot_w, warn_y, fill="#D62828", dash=(4, 3))
        canvas.create_text(
            pad_l - 4,
            warn_y,
            text=f"{warn:.0f}m",
            fill="#D62828",
            anchor="e",
            font=("Segoe UI", 8),
        )
        canvas.create_text(
            pad_l - 4,
            pad_t,
            text=f"{y_max:.0f}",
            fill="#6E757C",
            anchor="e",
            font=("Segoe UI", 8),
        )
        canvas.create_text(
            pad_l - 4,
            pad_t + plot_h,
            text="0",
            fill="#6E757C",
            anchor="e",
            font=("Segoe UI", 8),
        )

        if not self._history:
            return
        now = self._history[-1].t_monotonic
        window = float(self.display_cfg.history_seconds)
        points = []
        for sample in self._history:
            age = now - sample.t_monotonic
            if age > window:
                continue
            x = pad_l + ((window - age) / window) * plot_w
            if sample.valid and sample.distance_m is not None and np.isfinite(sample.distance_m):
                points.append((x, y_of(float(np.clip(sample.distance_m, 0.0, y_max))), True))
            else:
                points.append((x, None, False))

        # Draw contiguous valid segments; invalid samples create gaps.
        segment = []
        for x, y, valid in points:
            if valid and y is not None:
                segment.append((x, y))
            else:
                if len(segment) >= 2:
                    flat = [c for pt in segment for c in pt]
                    canvas.create_line(*flat, fill="#5B9BD5", width=2, smooth=False)
                segment = []
        if len(segment) >= 2:
            flat = [c for pt in segment for c in pt]
            canvas.create_line(*flat, fill="#5B9BD5", width=2, smooth=False)


# Backward-compatible name used by older call sites.
class MonitorWindow:
    """Deprecated OpenCV window wrapper. Prefer GcoMonitorApp."""

    def __init__(self, config: Optional[DisplayConfig] = None) -> None:
        self.config = config or DisplayConfig()
        self._opened = False

    def show(self, frame_bgr: np.ndarray) -> int:
        if not self._opened:
            cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)
            self._opened = True
        cv2.imshow(self.config.window_name, frame_bgr)
        key = cv2.waitKey(1) & 0xFF
        # Treat window close as quit.
        try:
            if cv2.getWindowProperty(self.config.window_name, cv2.WND_PROP_VISIBLE) < 1:
                return ord("q")
        except Exception:
            return ord("q")
        return key

    def close(self) -> None:
        if self._opened:
            try:
                cv2.destroyWindow(self.config.window_name)
            except Exception:
                pass
            self._opened = False
