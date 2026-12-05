# DJI Goggles OSD and Exclusion Masks

Live Cosmostreamer RTSP feeds from DJI O4 Pro / Goggles N3 may include on-screen
display (OSD) overlays (battery, signal, flight mode, etc.). Those pixels are
**not** the real scene and can bias StereoSGBM matches near the edges.

## Preferred fix: disable OSD in hardware / goggles settings

Check the current DJI Goggles N3 / Air Unit menus for OSD / HUD / telemetry
overlay options and disable any setting that burns graphics into the video
stream used by Cosmostreamer. Exact menu names vary by firmware; if a clean
pass-through stream is available, use that URL instead of an OSD-composited one.

If Cosmostreamer offers a secondary stream without overlays, prefer that URL in
`monitor_config.yaml` (`video.left_source` / `video.right_source`).

## Software fallback: exclusion masks

When OSD cannot be removed, exclude permanent overlay / airframe regions from
obstacle estimation via normalized rectangles in `monitor_config.yaml`:

```yaml
obstacle:
  exclude_rois_norm:
    - [0.00, 0.00, 1.00, 0.08]   # top OSD band (example)
    - [0.00, 0.92, 1.00, 1.00]   # bottom OSD band (example)
    # Optional airframe / landing-gear self-mask in normalized image coords
    # - [0.35, 0.70, 0.65, 1.00]
```

Coordinates are fractions of image width/height: `[x0, y0, x1, y1]` in `[0, 1]`.

Notes:

- Masks affect **obstacle estimation validity**, not the displayed camera feeds.
- Keep the forward ROI (`roi_norm`) large enough for stereo matching around the
  8 m operating point.
- Do not over-mask; a short 95 mm baseline already limits disparity resolution.
