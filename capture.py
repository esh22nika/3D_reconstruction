"""
PART 1: LOCAL CAPTURE SCRIPT
Runs on the laptop directly connected to the Gemini 2 via USB.
Handles:
  - Real-time RGB-D + IMU streaming from Orbbec SDK
  - RTABMap-based SLAM for live pose estimation
  - Real-time obstacle/geometry display
  - Saves all data to disk for JupyterHub transfer

Requirements (install on local laptop):
  pip install pyorbbecsdk numpy open3d opencv-python scipy
  sudo apt install ros-noetic-rtabmap-ros  # OR use RTABMap standalone
  # RTABMap Python bindings: pip install rtabmap  (if available)
  # Otherwise use Open3D odometry as fallback (included here)

Usage:
  python capture.py --output_dir ./session_001 --duration 60
"""

import argparse
import os
import time
import json
import threading
import queue
import struct
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2
import open3d as o3d
from scipy.spatial.transform import Rotation
from pyorbbecsdk import *

# ── Orbbec SDK import ──────────────────────────────────────────────────────────
# Install: pip install pyorbbecsdk
# Or build from source: https://github.com/orbbec/pyorbbecsdk
try:
    from pyorbbecsdk import (
        Pipeline, Config, OBSensorType, OBFormat,
        OBStreamType, FrameSet
    )

    ORBBEC_AVAILABLE = True
    print("[OK] Orbbec SDK loaded")

except Exception as e:
    print(f"[WARN] Orbbec SDK failed: {e}")
    print("[WARN] Running in MOCK mode for testing.")
    ORBBEC_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# MOCK STREAM (for testing pipeline without physical camera)
# ══════════════════════════════════════════════════════════════════════════════

class MockOrbbecStream:
    """Generates synthetic RGB-D + IMU data for pipeline testing."""
    def __init__(self, width=640, height=480, fps=30):
        self.W, self.H, self.fps = width, height, fps
        self.fx, self.fy = 525.0, 525.0
        self.cx, self.cy = width / 2, height / 2
        self.t = 0.0

    def get_intrinsics(self):
        return {"fx": self.fx, "fy": self.fy,
                "cx": self.cx, "cy": self.cy,
                "width": self.W, "height": self.H}

    def get_frame(self):
        self.t += 1.0 / self.fps
        # Synthetic scene: checkerboard + depth gradient
        color = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        block = 40
        for i in range(self.H):
            for j in range(self.W):
                if ((i // block) + (j // block)) % 2 == 0:
                    color[i, j] = [200, 200, 200]
                else:
                    color[i, j] = [50, 50, 50]

        # Depth: flat plane at 2m with slight variation
        depth = np.ones((self.H, self.W), dtype=np.float32) * 2.0
        depth += np.random.randn(self.H, self.W) * 0.01
        depth[self.H//4:3*self.H//4, self.W//4:3*self.W//4] = 1.0  # object at 1m

        imu = {
            "timestamp": self.t,
            "gyro": [0.0, 0.01 * np.sin(self.t), 0.0],  # slow rotation
            "accel": [0.0, 0.0, 9.81]
        }
        return color, depth, imu


# ══════════════════════════════════════════════════════════════════════════════
# REAL ORBBEC STREAM
# ══════════════════════════════════════════════════════════════════════════════

class OrbbecStream:
    """Wraps pyorbbecsdk for RGB-D + IMU streaming from Gemini 2."""
    def __init__(self, depth_width=640, depth_height=400, fps=30):
        self.pipeline = Pipeline()
        cfg = Config()

        # ----- COLOR -----
        color_profiles = self.pipeline.get_stream_profile_list(
            OBSensorType.COLOR_SENSOR
        )
        color_profile = color_profiles.get_default_video_stream_profile()

        print(
            f"[COLOR] "
            f"{color_profile.get_width()}x{color_profile.get_height()} "
            f"{color_profile.get_fps()}fps "
            f"{color_profile.get_format()}"
        )

        cfg.enable_stream(color_profile)

        # ----- DEPTH -----
        depth_profiles = self.pipeline.get_stream_profile_list(
            OBSensorType.DEPTH_SENSOR
        )
        depth_profile = depth_profiles.get_video_stream_profile(
            1280,
            800,
            OBFormat.Y16,
            30
        )

        print(
            f"[DEPTH] "
            f"{depth_profile.get_width()}x{depth_profile.get_height()} "
            f"{depth_profile.get_fps()}fps "
            f"{depth_profile.get_format()}"
        )

        cfg.enable_stream(depth_profile)

        print(
            f"[DEPTH] "
            f"{depth_profile.get_width()}x{depth_profile.get_height()} "
            f"{depth_profile.get_fps()}fps "
            f"{depth_profile.get_format()}"
        )

        cfg.enable_stream(depth_profile)
        self.pipeline.enable_frame_sync()

        try:
            cfg.set_align_mode(OBAlignMode.ALIGN_D2C_HW)
            print("[ALIGN] Depth aligned to color")
        except Exception as e:
            print("[ALIGN FAIL]", e)

        # ----- IMU -----
        # try:
        #     accel_profiles = self.pipeline.get_stream_profile_list(
        #         OBSensorType.ACCEL_SENSOR
        #     )
        #     accel_profile = accel_profiles.get_accel_stream_profile()

        #     gyro_profiles = self.pipeline.get_stream_profile_list(
        #         OBSensorType.GYRO_SENSOR
        #     )
        #     gyro_profile = gyro_profiles.get_gyro_stream_profile()

        #     cfg.enable_stream(accel_profile)
        #     cfg.enable_stream(gyro_profile)

        #     print("[IMU] Enabled")

        # except Exception as e:
        #     print(f"[IMU] Could not enable IMU: {e}")

        # Start pipeline
        self.pipeline.start(cfg)

        print("[CAM] Gemini stream started")
        self.camera_param = self.pipeline.get_camera_param()

    def get_intrinsics(self):
        p = self.camera_param.depth_intrinsic
        return {
            "fx": p.fx, "fy": p.fy,
            "cx": p.cx, "cy": p.cy,
            "width": p.width, "height": p.height
        }

    def get_frame(self, timeout_ms=100):
        frameset = self.pipeline.wait_for_frames(timeout_ms)
        if frameset is None:
            return None, None, None

        depth_frame = frameset.get_depth_frame()
        color_frame = frameset.get_color_frame()
        accel_frame = frameset.get_accel_frame()
        gyro_frame  = frameset.get_gyro_frame()

        if depth_frame is None or color_frame is None:
            return None, None, None

        # Depth → float32 metres
        depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth = depth_data.reshape(depth_frame.get_height(), depth_frame.get_width())
        depth = depth.astype(np.float32) * depth_frame.get_depth_scale()

        print(
            "[DEBUG DEPTH]",
            depth.shape,
            depth.dtype,
            np.min(depth),
            np.max(depth)
        )

        # Color frame (MJPG → BGR)
        color_data = np.frombuffer(
            color_frame.get_data(),
            dtype=np.uint8
        )

        # Decode MJPG using OpenCV
        color = cv2.imdecode(color_data, cv2.IMREAD_COLOR)

        if color is None:
            return None, None, None
        
        # Match color resolution to depth
        if color.shape[:2] != depth.shape[:2]:
            color = cv2.resize(
                color,
                (depth.shape[1], depth.shape[0]),
                interpolation=cv2.INTER_LINEAR
            )

        # IMU
        imu = None
        if accel_frame and gyro_frame:
            imu = {
                "timestamp": time.time(),
                "accel": list(accel_frame.get_accel_data()),
                "gyro":  list(gyro_frame.get_gyro_data())
            }

        return color, depth, imu

    def stop(self):
        self.pipeline.stop()


# ══════════════════════════════════════════════════════════════════════════════
# REAL-TIME SLAM / ODOMETRY  (Open3D RGB-D Odometry)
# For best results replace with ORB-SLAM3 via subprocess or ROS bridge.
# ══════════════════════════════════════════════════════════════════════════════

class RealtimeSLAM:
    """
    Lightweight RGB-D odometry using Open3D.
    Accumulates a sparse global pose graph for robot geometry.
    Optionally integrates IMU for rotation prior.
    """
    def __init__(self, intrinsics: dict):
        K = intrinsics
        self.o3d_intrinsics = o3d.camera.PinholeCameraIntrinsic(
            K["width"], K["height"],
            K["fx"], K["fy"],
            K["cx"], K["cy"]
        )
        self.prev_rgbd = None
        self.T_cumulative = np.eye(4)       # world-from-camera
        self.pose_history = [np.eye(4)]     # list of 4x4 poses
        self.timestamps = [time.time()]

        # IMU state for rotation prior
        self.imu_rotation = Rotation.identity()
        self.last_imu_t = None

        # Online point cloud (downsampled global map)
        self.global_pcd = o3d.geometry.PointCloud()
        self.frame_count = 0

    def integrate_imu(self, imu: dict):
        """Integrate gyroscope to get rotation prior between frames."""
        if imu is None:
            return
        t = imu["timestamp"]
        if self.last_imu_t is None:
            self.last_imu_t = t
            return
        dt = t - self.last_imu_t
        self.last_imu_t = t
        gyro = np.array(imu["gyro"])
        angle = np.linalg.norm(gyro) * dt
        if angle > 1e-8:
            axis = gyro / np.linalg.norm(gyro)
            delta_rot = Rotation.from_rotvec(axis * angle)
            self.imu_rotation = self.imu_rotation * delta_rot

    def process_frame(self, color: np.ndarray, depth: np.ndarray,
                      imu: dict = None):
        """
        Returns:
            T_world_cam: 4x4 camera pose in world frame
            frame_pcd:   coloured point cloud for this frame
            obstacles:   list of obstacle dicts {position, distance}
        """
        self.integrate_imu(imu)

        # Build Open3D RGBD image
        color_o3d = o3d.geometry.Image(cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                                       if color.shape[2] == 3 else color)
        depth_o3d = o3d.geometry.Image(depth)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1000.0,       # already in metres
            depth_trunc=5.0,
            convert_rgb_to_intensity=False
        )

        # Odometry
        if self.prev_rgbd is not None:
            # Use IMU rotation as initial guess
            imu_R = self.imu_rotation.as_matrix()
            init_T = np.eye(4)
            init_T[:3, :3] = imu_R

            success, T_delta, info = o3d.pipelines.odometry.compute_rgbd_odometry(
                rgbd, self.prev_rgbd,
                self.o3d_intrinsics,
                init_T,
                o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm()
            )
            if success:
                self.T_cumulative = self.T_cumulative @ np.linalg.inv(T_delta)
                self.imu_rotation = Rotation.identity()  # reset after visual correction

        self.prev_rgbd = rgbd
        self.pose_history.append(self.T_cumulative.copy())
        self.timestamps.append(time.time())

        # Build frame point cloud
        frame_pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, self.o3d_intrinsics
        )
        frame_pcd.transform(self.T_cumulative)

        # Merge into global (voxel-downsampled to stay fast)
        self.global_pcd += frame_pcd
        if self.frame_count % 10 == 0:
            self.global_pcd = self.global_pcd.voxel_down_sample(0.05)

        self.frame_count += 1

        # Obstacle detection: points within 1.5m of camera origin
        cam_pos = self.T_cumulative[:3, 3]
        pts = np.asarray(frame_pcd.points)
        if len(pts) > 0:
            dists = np.linalg.norm(pts - cam_pos, axis=1)
            close_mask = dists < 1.5
            close_pts = pts[close_mask]
            obstacles = []
            if len(close_pts) > 50:  # enough points to be real
                centroid = close_pts.mean(axis=0)
                obstacles.append({
                    "position": centroid.tolist(),
                    "distance": float(np.min(dists[close_mask])),
                    "point_count": int(close_mask.sum())
                })
        else:
            obstacles = []

        return self.T_cumulative.copy(), frame_pcd, obstacles


# ══════════════════════════════════════════════════════════════════════════════
# DATA RECORDER
# ══════════════════════════════════════════════════════════════════════════════

class DataRecorder:
    """
    Saves all data needed for offline JupyterHub processing.
    Structure:
        session_dir/
            color/  0000.jpg  0001.jpg  ...
            depth/  0000.npy  0001.npy  ...
            imu.jsonl
            poses.npy          (Nx4x4 camera poses from SLAM)
            timestamps.npy
            intrinsics.json
            metadata.json
    """
    def __init__(self, session_dir: str):
        self.session_dir = Path(session_dir)
        (self.session_dir / "color").mkdir(parents=True, exist_ok=True)
        (self.session_dir / "depth").mkdir(parents=True, exist_ok=True)

        self.imu_file = open(self.session_dir / "imu.jsonl", "w")
        self.frame_idx = 0
        self.poses = []
        self.timestamps = []

    def record_frame(self, color, depth, imu, pose, timestamp):
        idx = self.frame_idx
        # Save color as JPEG (quality 95)
        cv2.imwrite(str(self.session_dir / "color" / f"{idx:06d}.jpg"),
                    color, [cv2.IMWRITE_JPEG_QUALITY, 95])
        # Save depth as float32 numpy (lossless, ~1.2MB per frame at 640x400)
        np.save(str(self.session_dir / "depth" / f"{idx:06d}.npy"), depth)
        # IMU
        if imu:
            self.imu_file.write(json.dumps({**imu, "frame": idx}) + "\n")
        # Pose
        self.poses.append(pose.tolist())
        self.timestamps.append(timestamp)
        self.frame_idx += 1

    def save_intrinsics(self, intrinsics):
        with open(self.session_dir / "intrinsics.json", "w") as f:
            json.dump(intrinsics, f, indent=2)

    def finalize(self, metadata: dict):
        self.imu_file.close()
        np.save(str(self.session_dir / "poses.npy"), np.array(self.poses))
        np.save(str(self.session_dir / "timestamps.npy"), np.array(self.timestamps))
        metadata["total_frames"] = self.frame_idx
        metadata["session_dir"] = str(self.session_dir)
        with open(self.session_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"\n[DONE] Session saved: {self.session_dir}")
        print(f"       Frames: {self.frame_idx}")
        print(f"       Approx size: {self.frame_idx * 2.5:.0f} MB")
        print(f"\n[NEXT] Transfer to JupyterHub:")
        print(f"       rsync -avz {self.session_dir}/ user@jupyterhub:/data/sessions/")
        print(f"       OR: zip -r session.zip {self.session_dir}/ && upload via browser")


# ══════════════════════════════════════════════════════════════════════════════
# REAL-TIME VISUALISER (Open3D non-blocking)
# ══════════════════════════════════════════════════════════════════════════════

class RealtimeVisualizer:
    def __init__(self):
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window("Gemini 2 — Live Scene", width=960, height=540)
        self.pcd = o3d.geometry.PointCloud()
        self.vis.add_geometry(self.pcd)
        self.first = True
        # Coordinate frame at origin
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
        self.vis.add_geometry(frame)

    def update(self, frame_pcd: o3d.geometry.PointCloud, obstacles: list):
        # Merge and downsample for display
        self.pcd.points = frame_pcd.points
        self.pcd.colors = frame_pcd.colors
        if self.first:
            self.vis.reset_view_point(True)
            self.first = False
        self.vis.update_geometry(self.pcd)
        self.vis.poll_events()
        self.vis.update_renderer()

        # Print obstacle warnings to terminal
        for obs in obstacles:
            print(f"  [OBSTACLE] dist={obs['distance']:.2f}m  "
                  f"pos={[f'{v:.2f}' for v in obs['position']]}")

    def close(self):
        self.vis.destroy_window()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN CAPTURE LOOP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default=f"./session_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument("--duration",   type=int, default=60, help="Recording duration in seconds")
    parser.add_argument("--fps_target", type=int, default=15, help="Target capture FPS (15 recommended for balance)")
    parser.add_argument("--mock",       action="store_true", help="Use mock camera (no Gemini 2 required)")
    parser.add_argument("--no_display", action="store_true", help="Disable real-time viewer (faster)")
    args = parser.parse_args()

    # ── Camera init ─────────────────────────────────────────────────────────
    if args.mock or not ORBBEC_AVAILABLE:
        print("[MODE] Mock camera")
        stream = MockOrbbecStream(width=640, height=480, fps=args.fps_target)
    else:
        print("[MODE] Gemini 2 (real)")
        stream = OrbbecStream(fps=args.fps_target)

    intrinsics = stream.get_intrinsics()
    print(f"[CAM] Intrinsics: {intrinsics}")

    # ── SLAM + Recorder + Visualizer init ───────────────────────────────────
    slam     = RealtimeSLAM(intrinsics)
    recorder = DataRecorder(args.output_dir)
    recorder.save_intrinsics(intrinsics)
    vis = RealtimeVisualizer() if not args.no_display else None

    # ── Capture loop ────────────────────────────────────────────────────────
    frame_interval = 1.0 / args.fps_target
    t_start = time.time()
    t_last  = t_start
    frame_count = 0

    print(f"\n[REC] Recording for {args.duration}s → {args.output_dir}")
    print("[REC] Press Ctrl+C to stop early\n")

    try:
        while time.time() - t_start < args.duration:
            t_now = time.time()
            if t_now - t_last < frame_interval:
                time.sleep(0.001)
                continue
            t_last = t_now

            # Get frame
            if args.mock or not ORBBEC_AVAILABLE:
                color, depth, imu = stream.get_frame()
            else:
                result = stream.get_frame()
                if result[0] is None:
                    continue
                color, depth, imu = result

            # SLAM
            pose, frame_pcd, obstacles = slam.process_frame(color, depth, imu)

            # Record
            recorder.record_frame(color, depth, imu, pose, t_now)

            # Display
            if vis is not None:
                vis.update(frame_pcd, obstacles)

            frame_count += 1
            elapsed = t_now - t_start
            print(f"\r[REC] {elapsed:.1f}s | frame {frame_count} | "
                  f"pose: [{pose[0,3]:.2f}, {pose[1,3]:.2f}, {pose[2,3]:.2f}] | "
                  f"obstacles: {len(obstacles)}", end="", flush=True)

    except KeyboardInterrupt:
        print("\n[STOP] Interrupted by user")

    finally:
        if vis:
            vis.close()
        if not (args.mock or not ORBBEC_AVAILABLE):
            stream.stop()
        recorder.finalize({
            "duration_s": time.time() - t_start,
            "fps_target": args.fps_target,
            "intrinsics": intrinsics
        })


if __name__ == "__main__":
    main()