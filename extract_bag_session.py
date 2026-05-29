# ******************************************************************************
#  extract_bag_session.py
#  High-quality .bag extractor for Orbbec Gemini 2
#
#  Merges logic from:
#    02_playback.py        — PlaybackDevice + pipeline + status callback
#    09_post_processing.py — sensor.get_recommended_filters() depth chain
#    16_coordinate_transform.py — SDK-native intrinsics / extrinsics
#    03_save_image_to_disk.py   — correct 16-bit depth + MJPEG RGB export
#
#  Output:
#    session/
#      rgb/          *.jpg   (MJPEG decoded, quality 95)
#      depth/        *.png   (16-bit, metric mm, no normalization)
#      pointcloud/   *.ply   (colorized, metric metres, SDK intrinsics)
#      timestamps.txt
#      intrinsics.json
#      metadata.json
#
#  Usage:
#    python extract_bag_session.py --bag "path/to/file.bag" --out ./session
#    python extract_bag_session.py --bag "path/to/file.bag" --out ./session --no_pointcloud
# ******************************************************************************

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

# ── pyorbbecsdk import ─────────────────────────────────────────────────────────
try:
    import pyorbbecsdk as ob
    from pyorbbecsdk import (
        Config,
        OBFormat,
        OBPlaybackStatus,
        OBSensorType,
        Pipeline,
        PlaybackDevice,
    )
except ImportError as e:
    print(f"[FATAL] pyorbbecsdk not found: {e}")
    print("        Install: pip install pyorbbecsdk")
    sys.exit(1)

# ── Raw depth formats the filter chain can handle ──────────────────────────────
# From 09_post_processing.py — these are the uncompressed pixel formats.
# Y12C4 is the RLE-compressed disparity format used by Gemini 2;
# DisparityTransform decompresses it to Y16 before further processing.
_RAW_DEPTH_FORMATS = {OBFormat.Y16, OBFormat.Z16}
try:
    _RAW_DEPTH_FORMATS.add(OBFormat.Y12C4)
except AttributeError:
    pass  # older SDK versions may not expose Y12C4


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE  (shared between playback callback and main thread)
# ══════════════════════════════════════════════════════════════════════════════

class SessionState:
    def __init__(self):
        self.lock            = threading.Lock()
        self.status_lock     = threading.Lock()
        self.done            = threading.Event()       # set when bag is exhausted
        self.frame_queue     = []                      # list of (color_bgr, depth_u16, ts_us, idx)
        self.playback_status = None
        self.frame_count     = 0
        self.dropped         = 0
        self.intrinsics      = None                    # dict, filled at startup
        self.depth_scale     = 1.0                     # metres-per-unit from SDK
        self.color_profile   = None                    # kept for extrinsic queries
        self.depth_profile   = None
        # Post-processing filter chain (filled at startup from 09 pattern)
        self.disparity_filter  = None                  # always applied (mandatory)
        self.optional_filters  = []                    # applied in order at defaults


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — PLAYBACK SETUP  (from 02_playback.py)
# ══════════════════════════════════════════════════════════════════════════════

def setup_playback(bag_path: str, state: SessionState):
    """
    Open the .bag file via PlaybackDevice and build a Pipeline + Config
    that mirrors what Orbbec Viewer does.

    Source: 02_playback.py  →  PlaybackDevice + setup_camera()
    """
    if not os.path.isfile(bag_path):
        raise FileNotFoundError(f"Bag file not found: {bag_path}")

    # ── PlaybackDevice wraps the .bag as if it were a live device ─────────────
    playback = PlaybackDevice(bag_path)

    pipeline = Pipeline(playback)
    config   = Config()

    # Enable COLOR + DEPTH from whatever streams the bag recorded.
    # We iterate the sensor list (same pattern as 02_playback.py) and only
    # request what is available, so the script won't crash on depth-only bags.
    sensor_list = playback.get_sensor_list()
    enabled = []
    for i in range(sensor_list.get_count()):
        try:
            stype = sensor_list.get_sensor_by_index(i).get_type()
            if stype in (OBSensorType.COLOR_SENSOR, OBSensorType.DEPTH_SENSOR):
                config.enable_stream(stype)
                enabled.append(stype)
        except Exception:
            continue

    if OBSensorType.DEPTH_SENSOR not in enabled:
        raise RuntimeError("Bag does not contain a DEPTH stream — cannot extract.")

    has_color = OBSensorType.COLOR_SENSOR in enabled
    print(f"[SETUP] Streams enabled: {['DEPTH', 'COLOR'] if has_color else ['DEPTH']}")

    # Request synchronized framesets — equivalent to FULL_FRAME_REQUIRE in
    # 03_save_image_to_disk.py, but using the softer ANY_SITUATION so we don't
    # lose frames when color and depth have slightly different timestamps.
    try:
        config.set_frame_aggregate_output_mode(
            ob.OBFrameAggregateOutputMode.OB_FRAME_AGGREGATE_OUTPUT_ANY_SITUATION
        )
    except AttributeError:
        pass  # SDK < 2.x

    return playback, pipeline, config, has_color


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — INTRINSICS EXTRACTION  (from 16_coordinate_transform.py)
# ══════════════════════════════════════════════════════════════════════════════

def extract_intrinsics(pipeline: Pipeline, state: SessionState):
    """
    Extract SDK-native camera intrinsics and depth scale.
    Never hardcodes values — uses depth_profile.get_intrinsic() exactly as
    shown in 16_coordinate_transform.py (get_frame_data()).

    We get the profiles from the first frameset rather than from the profile
    list because the playback pipeline reports profiles after start().
    """
    # Wait for one frameset to get live profiles with correct metadata
    frames = None
    for _ in range(50):          # up to 5 s
        frames = pipeline.wait_for_frames(100)
        if frames is not None:
            break

    if frames is None:
        raise RuntimeError("Could not get initial frame to read intrinsics.")

    depth_frame = frames.get_depth_frame()
    color_frame = frames.get_color_frame()

    if depth_frame is None:
        raise RuntimeError("First frameset has no depth frame.")

    # ── Depth intrinsics ───────────────────────────────────────────────────────
    # Pattern from 16_coordinate_transform.py → get_frame_data()
    depth_vf      = depth_frame.as_video_frame()
    depth_profile = depth_vf.get_stream_profile()
    depth_intr    = depth_profile.get_intrinsic()   # OBCameraIntrinsic
    depth_dist    = depth_profile.get_distortion()  # OBCameraDistortion

    state.depth_profile = depth_profile
    sdk_scale = depth_frame.get_depth_scale()

    print("[DEBUG] SDK depth scale:", sdk_scale)

    # Gemini 2 bag seems to report 1.0 incorrectly
    if sdk_scale == 1.0:
        state.depth_scale = 0.001
        print("[FIX] Using 0.001 m/unit fallback")
    else:
        state.depth_scale = sdk_scale

    print(
        "[DEBUG] depth scale:",
        state.depth_scale
    )
    print(
        "[DEBUG] center raw depth:",
        np.frombuffer(
            depth_frame.get_data(),
            dtype=np.uint16
        )[500000]
    )  # metres per unit (usually 0.001)

    intr_dict = {
        "fx":     depth_intr.fx,
        "fy":     depth_intr.fy,
        "cx":     depth_intr.cx,
        "cy":     depth_intr.cy,
        "width":  depth_vf.get_width(),
        "height": depth_vf.get_height(),
    }

    # ── Color intrinsics (if available) ───────────────────────────────────────
    color_intr_dict = None
    extrinsic_dict  = None

    if color_frame is not None:
        color_vf       = color_frame.as_video_frame()
        color_profile  = color_vf.get_stream_profile()
        color_intr     = color_profile.get_intrinsic()
        color_dist     = color_profile.get_distortion()

        state.color_profile = color_profile

        # Extrinsic: depth → color coordinate frame
        # Pattern from 16_coordinate_transform.py → get_frame_data()
        try:
            extrinsic = depth_profile.get_extrinsic_to(color_profile)
            extrinsic_dict = {
                "rotation":    [list(row) for row in extrinsic.rot],   # 3×3
                "translation": list(extrinsic.trans),                   # [tx, ty, tz] mm
            }
        except Exception as e:
            print(f"[WARN] Could not read extrinsic: {e}")

        color_intr_dict = {
            "fx":    color_intr.fx,
            "fy":    color_intr.fy,
            "cx":    color_intr.cx,
            "cy":    color_intr.cy,
            "width":  color_vf.get_width(),
            "height": color_vf.get_height(),
        }

    state.intrinsics = {
        "depth":      intr_dict,
        "color":      color_intr_dict,
        "extrinsic":  extrinsic_dict,
        "depth_scale_m_per_unit": state.depth_scale,
    }

    print(f"[INTR] Depth  : {intr_dict['width']}×{intr_dict['height']} "
          f"fx={intr_dict['fx']:.2f} fy={intr_dict['fy']:.2f} "
          f"cx={intr_dict['cx']:.2f} cy={intr_dict['cy']:.2f}")
    print(f"[INTR] Depth scale: {state.depth_scale} m/unit  "
          f"({1.0/state.depth_scale:.0f} units/m)")

    return frames   # return the frameset so the caller can process it too


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — POST-PROCESSING FILTER CHAIN  (from 09_post_processing.py)
# ══════════════════════════════════════════════════════════════════════════════

def setup_filters(pipeline: Pipeline, state: SessionState):
    """
    Build the Viewer-quality post-processing chain.

    Source: 09_post_processing.py → print_filters_info() + main()

    Filter chain (same order as Orbbec Viewer):
      1. DisparityTransform  — MANDATORY. Decompresses RLE-encoded disparity
                               (Y12C4) to raw 16-bit depth (Y16). On streams
                               that are already Y16, it is a near-identity pass.
      2. ThresholdFilter     — Clips depth to [min, max] mm. Eliminates
                               out-of-range noise.
      3. (Optional) SpatialFilter, TemporalFilter, HoleFilling — applied at
                               their SDK default settings, same as Viewer.
                               Decimation is intentionally left disabled to
                               preserve native resolution.

    We obtain the filter list from the LIVE device sensor, not the playback
    sensor, because get_recommended_filters() may not be available on
    PlaybackDevice. If the live device is not connected we fall back to
    constructing DisparityTransform manually.
    """
    device = pipeline.get_device()
    filters_ok = False

    try:
        sensor = device.get_sensor(OBSensorType.DEPTH_SENSOR)
        rec_filters = sensor.get_recommended_filters()

        for f in rec_filters:
            name = f.get_name()
            if f.is_disparity_transform_filter():
                # Always on — mandatory baseline
                f.enable(True)
                state.disparity_filter = f
                print(f"[FILT] {name} → ENABLED (mandatory baseline)")
            elif f.is_threshold_filter():
                # Keep on at defaults — clips wild values
                f.enable(True)
                state.optional_filters.append(f)
                print(f"[FILT] {name} → ENABLED (threshold clip)")
            elif "Decimation" in name or "decimation" in name:
                # Disable: would reduce resolution — exactly what we don't want
                f.enable(False)
                print(f"[FILT] {name} → DISABLED (resolution preserved)")
            else:
                # Spatial / Temporal / HoleFilling: keep at SDK defaults
                f.enable(True)
                state.optional_filters.append(f)
                print(f"[FILT] {name} → ENABLED (SDK defaults)")

        filters_ok = state.disparity_filter is not None

    except Exception as e:
        print(f"[WARN] get_recommended_filters failed ({e}). "
              f"Will construct DisparityTransform manually.")

    if not filters_ok:
        # Fallback: construct just DisparityTransform (always available)
        try:
            state.disparity_filter = ob.DisparityTransform(True)
            state.disparity_filter.enable(True)
            print("[FILT] DisparityTransform → constructed manually")
        except Exception as e2:
            print(f"[WARN] DisparityTransform construction failed: {e2}")
            print("[WARN] Depth will be processed without filter chain.")


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — DEPTH PROCESSING  (from 09_post_processing.py + 03_save_image_to_disk.py)
# ══════════════════════════════════════════════════════════════════════════════

def process_depth_frame(depth_frame, state: SessionState):
    """
    Apply the Orbbec filter chain to a raw depth frame and return
    uint16 depth in mm + float32 depth in metres.
    """

    if depth_frame is None:
        return None, None

    # ─────────────────────────────────────────────────────────
    # Check format
    # ─────────────────────────────────────────────────────────
    fmt = depth_frame.get_format()

    if fmt not in _RAW_DEPTH_FORMATS:
        return None, None

    # ─────────────────────────────────────────────────────────
    # IMPORTANT FIX:
    # ONLY apply DisparityTransform to compressed Y12C4 depth.
    # Gemini .bag playback is already Y16.
    # Re-transforming Y16 corrupts geometry.
    # ─────────────────────────────────────────────────────────
    if (
        hasattr(OBFormat, "Y12C4")
        and fmt == OBFormat.Y12C4
        and state.disparity_filter is not None
    ):
        try:
            processed = state.disparity_filter.process(depth_frame)

            if processed is None:
                processed = depth_frame

        except Exception as e:
            print(f"[WARN] DisparityTransform failed: {e}")
            processed = depth_frame

    else:
        # Already Y16 → leave untouched
        processed = depth_frame

    # ─────────────────────────────────────────────────────────
    # Optional filters
    # Spatial / Temporal / HoleFill / Threshold
    # ─────────────────────────────────────────────────────────
    for f in state.optional_filters:
        try:
            if f.is_enabled():
                result = f.process(processed)

                if result is not None:
                    processed = result

        except Exception as e:
            print(f"[WARN] Filter {f.get_name()} failed: {e}")

    # ─────────────────────────────────────────────────────────
    # Convert raw frame → numpy
    # ─────────────────────────────────────────────────────────
    try:
        raw = np.frombuffer(
            processed.get_data(),
            dtype=np.uint16
        )

        depth_raw = raw.reshape(
            processed.get_height(),
            processed.get_width()
        )

    except Exception as e:
        print(f"[WARN] Depth reshape failed: {e}")
        return None, None

    # ─────────────────────────────────────────────────────────
    # Convert units
    # ─────────────────────────────────────────────────────────
    depth_m = (
        depth_raw.astype(np.float32)
        * state.depth_scale
    )

    # ─────────────────────────────────────────────────────────
    # One-time scale debug
    # ─────────────────────────────────────────────────────────
    if not hasattr(state, "_scale_debug_done"):
        cy = depth_raw.shape[0] // 2
        cx = depth_raw.shape[1] // 2

        raw_center = int(depth_raw[cy, cx])
        metric_center = float(depth_m[cy, cx])

        print("\n[SCALE DEBUG]")
        print(f"depth_scale = {state.depth_scale}")
        print(f"center raw  = {raw_center}")
        print(f"center metr = {metric_center:.3f} m\n")

        state._scale_debug_done = True

    depth_mm = (
        depth_m * 1000.0
    ).astype(np.uint16)

    return depth_mm, depth_m


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 5 — RGB DECODE  (from 03_save_image_to_disk.py + 02_playback.py)
# ══════════════════════════════════════════════════════════════════════════════

def decode_color_frame(color_frame):
    """
    Decode a color frame to a BGR uint8 numpy array.
    Handles MJPEG (most common from Gemini 2) and raw RGB/BGR.

    Source: 03_save_image_to_disk.py → frame_to_bgr_image (utils.py pattern)
            02_playback.py → process_color()
    """
    if color_frame is None:
        return None

    fmt = color_frame.get_format()
    raw = np.frombuffer(color_frame.get_data(), dtype=np.uint8)

    if fmt == OBFormat.MJPG:
        # MJPEG: decode with OpenCV, result is BGR
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            return None  # corrupted JPEG
        return bgr

    elif fmt in (OBFormat.RGB, OBFormat.RGB888):
        # Packed RGB → convert to BGR
        rgb = raw.reshape(color_frame.get_height(), color_frame.get_width(), 3)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    elif fmt == OBFormat.BGR:
        return raw.reshape(color_frame.get_height(), color_frame.get_width(), 3)

    elif fmt == OBFormat.YUYV:
        yuyv = raw.reshape(color_frame.get_height(), color_frame.get_width(), 2)
        return cv2.cvtColor(yuyv, cv2.COLOR_YUV2BGR_YUYV)

    else:
        # Attempt generic imdecode as last resort
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        return bgr


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 6 — POINT CLOUD GENERATION  (from 16_coordinate_transform.py)
# ══════════════════════════════════════════════════════════════════════════════

def build_point_cloud(
    depth_m: np.ndarray,
    color_bgr,
    intr: dict
) -> o3d.geometry.PointCloud:
    """
    Build a point cloud from metric depth + RGB.

    Uses SDK intrinsics.
    Depth is already in metres.
    """

    H, W = depth_m.shape

    # ── Open3D intrinsics from SDK ─────────────────────────────
    o3d_intr = o3d.camera.PinholeCameraIntrinsic(
        width=intr["width"],
        height=intr["height"],
        fx=intr["fx"],
        fy=intr["fy"],
        cx=intr["cx"],
        cy=intr["cy"],
    )

    # ── Depth image ────────────────────────────────────────────
    # remove garbage depth spikes
    depth_clean = depth_m.copy()

    # keep only sensible range
    depth_clean[
        (depth_clean < 0.1) |
        (depth_clean > 5.0)
    ] = 0

    print(
        "[DEBUG] valid depth pixels:",
        np.count_nonzero(depth_clean)
    )

    depth_o3d = o3d.geometry.Image(
        depth_clean.astype(np.float32)
    )

    # ── Color handling ─────────────────────────────────────────
    # Open3D RGBD requires SAME resolution + SAME camera frame.
    # Since D2C alignment is not working yet, disable colorization
    # if resolutions mismatch.
    if color_bgr is not None:
        if color_bgr.shape[:2] != (H, W):
            print(
                "[WARN] RGB/depth resolution mismatch. "
                "Skipping colorization (no D2C alignment)."
            )
            color_bgr = None

    if color_bgr is not None:
        color_rgb = cv2.cvtColor(
            color_bgr,
            cv2.COLOR_BGR2RGB
        )

        color_o3d = o3d.geometry.Image(
            color_rgb.astype(np.uint8)
        )

    else:
        grey = np.ones(
            (H, W, 3),
            dtype=np.uint8
        ) * 180

        color_o3d = o3d.geometry.Image(grey)

    # Build geometry ONLY from depth
    pcd = o3d.geometry.PointCloud.create_from_depth_image(
        depth_o3d,
        o3d_intr,
        depth_scale=1.0,   # already in metres
        depth_trunc=10.0
    )

    # Optional color
    if color_bgr is not None:
        pts = np.asarray(pcd.points)

        if len(pts) > 0:
            color_rgb = cv2.cvtColor(
                color_bgr,
                cv2.COLOR_BGR2RGB
            )

            flat_colors = (
                color_rgb.reshape(-1, 3)
                .astype(np.float32) / 255.0
            )

            if len(flat_colors) >= len(pts):
                pcd.colors = o3d.utility.Vector3dVector(
                    flat_colors[:len(pts)]
                )

    print(
        "[DEBUG] point count:",
        np.asarray(pcd.points).shape[0]
    )

    return pcd



# ══════════════════════════════════════════════════════════════════════════════
# STAGE 7 — FRAME EXPORT  (from 03_save_image_to_disk.py)
# ══════════════════════════════════════════════════════════════════════════════

def save_rgb(bgr: np.ndarray, path: str):
    """Save color frame as high-quality JPEG (quality 95, lossless enough)."""
    cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])


def save_depth(depth_mm: np.ndarray, path: str):
    """
    Save depth as 16-bit PNG. No normalization, no uint8 conversion.
    Each pixel value = depth in millimetres.

    Source: 03_save_image_to_disk.py → save_depth_frame()
            cv2.IMWRITE_PNG_COMPRESSION=0 for maximum fidelity / speed.
    """
    cv2.imwrite(path, depth_mm, [cv2.IMWRITE_PNG_COMPRESSION, 0])


def save_ply(pcd: o3d.geometry.PointCloud, path: str):
    """Save point cloud and report failures."""

    ok = o3d.io.write_point_cloud(
        str(path),
        pcd,
        write_ascii=False,
        compressed=False
    )

    if not ok:
        raise RuntimeError(
            f"write_point_cloud failed: {path}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN EXTRACTION LOOP
# ══════════════════════════════════════════════════════════════════════════════

def on_playback_status(status, state: SessionState):
    """
    Playback status callback — from 02_playback.py → on_playback_status_change().
    Sets done event when the bag has been fully read.
    """
    with state.status_lock:
        state.playback_status = status
    if status == OBPlaybackStatus.STOPPED:
        print("\n[PLAY] Bag finished.")
        state.done.set()


def extract(args):
    bag_path    = args.bag
    out_dir     = Path(args.out)
    skip_pcd    = args.no_pointcloud
    #  = args.max_frames  # 0 = unlimited
    if args.validation_mode:
        max_frames = 200
        frame_stride = 10 if args.validation_mode else 1
    else:
        max_frames = args.max_frames
        frame_stride = 1

    # ── Create output directories ─────────────────────────────────────────────
    (out_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (out_dir / "depth").mkdir(parents=True, exist_ok=True)
    if not skip_pcd:
        (out_dir / "pointcloud").mkdir(parents=True, exist_ok=True)

    state = SessionState()

    # ── Stage 1: Open bag + build pipeline ───────────────────────────────────
    print(f"\n[BAG] Opening: {bag_path}")
    playback, pipeline, config, has_color = setup_playback(bag_path, state)

    # Register status callback so we know when the bag ends
    playback.set_playback_status_change_callback(
        lambda s: on_playback_status(s, state)
    )

    # ── Stage 2: Start pipeline to get first frame for intrinsics ────────────
    print("[INIT] Starting pipeline (intrinsics pass)...")
    pipeline.start(config)

    first_frameset = extract_intrinsics(pipeline, state)
    pipeline.stop()
    state.done.clear()
    # reset playback to frame 0
    try:
        playback.seek(0)
        print("[PLAY] Rewound playback to start")
    except Exception as e:
        print(f"[WARN] Playback rewind failed: {e}")

    state.done.clear()

    # ── Stage 3: Set up filter chain ─────────────────────────────────────────
    print("[FILT] Setting up post-processing chain...")
    setup_filters(pipeline, state)

    # ── Restart pipeline in synchronous poll mode for frame-accurate export ──
    # We use wait_for_frames() (synchronous) instead of async callback so we
    # process frames in order without dropping any due to queue overflow.
    print("[PLAY] Restarting pipeline for extraction...\n")
    pipeline.start(config)

    timestamps   = []
    frame_idx    = 0
    intr         = state.intrinsics["depth"]   # shorthand

    # ── Process frames ────────────────────────────────────────────────────────
    consecutive_timeouts = 0
    MAX_TIMEOUTS = 30  # ~3 s of silence → assume bag ended

    try:
        while True:
            # Check if bag signalled done
            if state.done.is_set():
                break
            if max_frames > 0 and frame_idx >= max_frames:
                print(f"\n[STOP] Reached --max_frames {max_frames}")
                break

            frameset = pipeline.wait_for_frames(100)  # 100 ms timeout

            if frameset is None:
                consecutive_timeouts += 1
                if consecutive_timeouts >= MAX_TIMEOUTS:
                    print("\n[STOP] No frames for 3 s — assuming bag ended.")
                    break
                continue
            consecutive_timeouts = 0

            frame_idx += 1
            # validation mode:
            # keep every 10th frame so viewpoints change
            if frame_idx % frame_stride != 0:
                continue
            n_str = f"{frame_idx:06d}"

            # ── Depth ─────────────────────────────────────────────────────────
            depth_frame = frameset.get_depth_frame()
            depth_ok    = False
            depth_mm    = None
            depth_m     = None

            if depth_frame is not None:
                depth_mm, depth_m = process_depth_frame(depth_frame, state)
                if depth_mm is not None:
                    save_depth(depth_mm, str(out_dir / "depth" / f"{n_str}.png"))
                    depth_ok = True
                else:
                    state.dropped += 1

            # ── Timestamp ─────────────────────────────────────────────────────
            ts_us = depth_frame.get_timestamp_us() if depth_frame else 0
            timestamps.append(f"{n_str}\t{ts_us}")

            # ── Color ──────────────────────────────────────────────────────────
            color_frame = frameset.get_color_frame() if has_color else None
            color_ok    = False
            color_bgr   = None

            if color_frame is not None:
                color_bgr = decode_color_frame(color_frame)
                if color_bgr is not None:
                    save_rgb(color_bgr, str(out_dir / "rgb" / f"{n_str}.jpg"))
                    color_ok = True
                else:
                    print(f"[WARN] Frame {frame_idx}: MJPEG decode failed")

            # ── Point cloud ────────────────────────────────────────────────────
            pcd_ok = False
            should_make_pcd = (
                not skip_pcd and
                depth_ok and
                depth_m is not None and
                (
                    not args.validation_mode or frame_idx == 10
                )
            )

            if should_make_pcd:
                try:
                    pcd = build_point_cloud(depth_m, color_bgr, intr)
                    save_ply(pcd, str(out_dir / "pointcloud" / f"{n_str}.ply"))
                    pcd_ok = True
                except Exception as e:
                    import traceback

                    print(f"\n[ERROR] Point cloud failed on frame {frame_idx}")
                    traceback.print_exc()

            # ── Progress ───────────────────────────────────────────────────────
            rgb_sym = "✓" if color_ok  else ("–" if not has_color else "✗")
            dep_sym = "✓" if depth_ok  else "✗"
            pcd_sym = "✓" if pcd_ok    else ("–" if skip_pcd else "✗")
            print(f"\r[{frame_idx:>5}] rgb {rgb_sym}  depth {dep_sym}  "
                  f"pointcloud {pcd_sym}  ts={ts_us}µs", end="", flush=True)

    except KeyboardInterrupt:
        print("\n[STOP] Interrupted by user.")

    finally:
        pipeline.stop()

    # ── Write timestamps.txt ──────────────────────────────────────────────────
    ts_path = out_dir / "timestamps.txt"
    ts_path.write_text("frame\ttimestamp_us\n" + "\n".join(timestamps))
    print(f"\n[OUT] timestamps.txt  → {len(timestamps)} entries")

    # ── Write intrinsics.json ─────────────────────────────────────────────────
    intr_path = out_dir / "intrinsics.json"
    intr_path.write_text(json.dumps(state.intrinsics, indent=2))
    print(f"[OUT] intrinsics.json → depth fx={intr['fx']:.2f}")

    # ── Write metadata.json ───────────────────────────────────────────────────
    device       = pipeline.get_device()
    device_info  = device.get_device_info() if device else None

    meta = {
        "bag_path":          bag_path,
        "total_frames":      frame_idx,
        "dropped_frames":    state.dropped,
        "has_color":         has_color,
        "depth_scale_m":     state.depth_scale,
        "depth_resolution":  f"{intr['width']}×{intr['height']}",
        "pointcloud":        not skip_pcd,
        "filters_applied":   (
            ([state.disparity_filter.get_name()] if state.disparity_filter else []) +
            [f.get_name() for f in state.optional_filters if f.is_enabled()]
        ),
        "camera_model":      device_info.get_name() if device_info else "unknown",
        "serial_number":     device_info.get_serial_number() if device_info else "unknown",
    }

    if state.intrinsics.get("color"):
        ci = state.intrinsics["color"]
        meta["color_resolution"] = f"{ci['width']}×{ci['height']}"

    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[OUT] metadata.json")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Bag:         {bag_path}")
    print(f"  Output:      {out_dir}")
    print(f"  Frames:      {frame_idx}  (dropped: {state.dropped})")
    print(f"  Filters:     {meta['filters_applied']}")
    print(f"  Depth scale: {state.depth_scale} m/unit → saved as uint16 mm")
    print(f"{'─'*60}\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="High-quality .bag extractor for Orbbec Gemini 2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python extract_bag_session.py --bag recording.bag --out ./session
  python extract_bag_session.py --bag recording.bag --out ./session --no_pointcloud
  python extract_bag_session.py --bag recording.bag --out ./session --max_frames 100
        """
    )
    parser.add_argument(
        "--bag", required=True,
        help='Path to .bag file. E.g. "C:\\...\\recording.bag"'
    )
    parser.add_argument(
        "--out", default="./session",
        help="Output directory (created if not exists). Default: ./session"
    )
    parser.add_argument(
        "--no_pointcloud", action="store_true",
        help="Skip point cloud generation (faster, smaller output)"
    )
    parser.add_argument(
        "--max_frames", type=int, default=0,
        help="Stop after N frames (0 = process entire bag)"
    )
    parser.add_argument(
        "--validation_mode",
        action="store_true",
        help="Process only first 10 frames and generate one point cloud"
    )
    args = parser.parse_args()

    extract(args)


if __name__ == "__main__":
    main()