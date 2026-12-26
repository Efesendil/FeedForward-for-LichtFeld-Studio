# SPDX-FileCopyrightText: 2026 FeedForward contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Linux half of the cuVSLAM backend. Runs in WSL2 on Windows, or directly on Linux.

The adapter sends this file over stdin, followed by one JSON header line and
raw grayscale frames. It must stay self-contained: standard library, NumPy and
cuVSLAM only. Replies are JSON lines on the original stdout.
"""

import ctypes
import json
import os
from pathlib import Path
import struct
import sys

FRAME = struct.Struct("<qi")  # timestamp in ns, training image index, -1 or IMU
IMU_TAG = -2
IMU = struct.Struct("<6d")  # gyro xyz in rad/s, accelerometer xyz in m/s^2
CUDA_LIBRARIES = ("libnvJitLink.so.*", "libcublasLt.so.*", "libcublas.so.*", "libcusparse.so.*", "libcusolver.so.*")
MAX_REPROJECTION_PX = 3.0


def load_cuda(root):
    """cuVSLAM 17 expects a system CUDA Toolkit. Load NVIDIA's wheels first so none is needed."""
    for pattern in CUDA_LIBRARIES:
        for library in sorted(Path(root).glob("nvidia/*/lib/" + pattern)):
            ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
            break


def read_exact(stream, size):
    data = bytearray()
    while len(data) < size:
        block = stream.read(size - len(data))
        if not block:
            raise EOFError("The reconstruction worker stopped sending frames.")
        data += block
    return data


def matrix(np, pose):
    x, y, z, w = (float(v) for v in pose.rotation)
    n = (x * x + y * y + z * z + w * w) ** 0.5
    x, y, z, w = x / n, y / n, z / n, w / n
    result = np.eye(4)
    result[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    result[:3, 3] = [float(v) for v in pose.translation]
    return result


def sparse_points(state, focal, principal):
    """Return [id, u, v, camera-Z] for landmarks that reproject onto their own observation."""
    landmarks = {lm.id: lm.coords for lm in state.landmarks}
    points = []
    for obs in state.observations:
        xyz = landmarks.get(obs.id)
        if xyz is None or getattr(obs, "camera_index", 0) != 0:
            continue
        x, y, z = (float(v) for v in xyz)
        if not 1e-6 < z < 1e6:  # Also rejects NaN.
            continue
        u, v = focal[0] * x / z + principal[0], focal[1] * y / z + principal[1]
        if (u - obs.u) ** 2 + (v - obs.v) ** 2 <= MAX_REPROJECTION_PX ** 2:
            points.append([int(obs.id), round(float(obs.u), 2), round(float(obs.v), 2), z])
    return points


def vslam_pose(vslam, np, values):
    """Rigid 4x4 matrix to a cuVSLAM pose with an x, y, z, w quaternion."""
    m = np.array(values, float)
    R = m[:3, :3]
    # The largest component is recovered first, so no rotation divides by a small number.
    squares = np.array([1 + R[0, 0] - R[1, 1] - R[2, 2], 1 - R[0, 0] + R[1, 1] - R[2, 2],
                        1 - R[0, 0] - R[1, 1] + R[2, 2], 1 + np.trace(R)])
    k = int(np.argmax(squares))
    q = [
        [squares[0], R[1, 0] + R[0, 1], R[0, 2] + R[2, 0], R[2, 1] - R[1, 2]],
        [R[1, 0] + R[0, 1], squares[1], R[2, 1] + R[1, 2], R[0, 2] - R[2, 0]],
        [R[0, 2] + R[2, 0], R[2, 1] + R[1, 2], squares[2], R[1, 0] - R[0, 1]],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], squares[3]],
    ][k]
    q = np.array(q) / np.linalg.norm(q)
    return vslam.Pose(rotation=q.tolist(), translation=m[:3, 3].tolist())


def odometry_config(vslam, job):
    """An IMU needs a stereo pair (Inertial) or a depth camera (Multisensor)."""
    modes, setup, imu = vslam.Tracker.OdometryMode, job["setup"], bool(job.get("imu"))
    options = {}
    if setup == "stereo":
        mode = modes.Inertial if imu else modes.Multicamera
    elif setup == "rgbd" and imu:
        mode = modes.Multisensor
        options["multisensor_settings"] = vslam.Tracker.OdometryMultisensorSettings(
            depth_camera_ids=[0], depth_scale_factor=job["depth_scale"])
    elif setup == "rgbd":
        mode = modes.RGBD
        options["rgbd_settings"] = vslam.Tracker.OdometryRGBDSettings(
            depth_camera_id=0, depth_scale_factor=job["depth_scale"])
    elif imu:
        raise ValueError("cuVSLAM cannot fuse an IMU with one camera without depth.")
    else:
        mode = modes.Mono
    return vslam.Tracker.OdometryConfig(
        odometry_mode=mode, async_sba=False, enable_observations_export=True, enable_landmarks_export=True, **options)


def build_rig(vslam, np, job):
    cameras = []
    for item in job["cameras"]:
        camera = vslam.Camera()
        camera.size = job["size"]
        camera.focal = item["focal"]
        camera.principal = item["principal"]
        camera.rig_from_camera = vslam_pose(vslam, np, item["rig_from_camera"])
        cameras.append(camera)
    if not job.get("imu"):
        return vslam.Rig(cameras)
    imu = vslam.ImuCalibration()
    for name, value in job["imu"].items():
        setattr(imu, name, vslam_pose(vslam, np, value) if name == "rig_from_imu" else value)
    return vslam.Rig(cameras, [imu])


def run(vslam, np, job, stream, send):
    width, height = job["size"]
    first = job["cameras"][0]
    odometry = odometry_config(vslam, job)
    slam = None
    if job["loop_closure"]:
        # Offline use. Keep every pose graph node, and do not cut landmarks at
        # 100 units because monocular scale is arbitrary.
        slam = vslam.Tracker.SlamConfig(sync_mode=True, max_map_size=0, max_landmarks_distance=10000.0)
    tracker = vslam.Tracker(build_rig(vslam, np, job), odometry, slam)

    raw, training, gravity, segments = {}, [], [], {}
    segment, tracking, count, loops, last_loop = -1, False, 0, 0, None
    while True:
        stamp, index = FRAME.unpack(read_exact(stream, FRAME.size))
        if stamp < 0:
            break
        if index == IMU_TAG:
            values = IMU.unpack(read_exact(stream, IMU.size))
            sample = vslam.ImuMeasurement()
            sample.timestamp_ns = stamp
            sample.angular_velocities = values[:3]
            sample.linear_accelerations = values[3:]
            tracker.register_imu_measurement(0, sample)
            continue
        images = [np.frombuffer(read_exact(stream, width * height), np.uint8).reshape(height, width)
                  for _ in job["cameras"]]
        depths = None
        if job["setup"] == "rgbd":
            depths = [np.frombuffer(read_exact(stream, 2 * width * height), np.uint16).reshape(height, width)]
        estimate, _ = tracker.track(stamp, images, depths=depths)
        state = tracker.odom.get_state()
        # Monocular tracking always returns a pose. While it initializes or is
        # lost it repeats the previous one and only reports warming_up.
        valid = estimate.world_from_rig is not None and not state.warming_up
        if valid and not tracking:
            segment += 1
        tracking = valid
        if valid:
            raw[stamp] = matrix(np, estimate.world_from_rig.pose)
            segments[stamp] = segment
            if job.get("imu") and state.gravity is not None:
                gravity.append((stamp, [float(v) for v in state.gravity]))
        if slam is not None:
            closures = tracker.slam.get_loop_closure_poses()
            latest = closures[-1].timestamp_ns if closures else None
            if latest is not None and latest != last_loop:
                loops, last_loop = loops + 1, latest
        if index >= 0:
            training.append(dict(
                index=index, stamp=stamp, segment=segment if valid else -1,
                points=sparse_points(state, first["focal"], first["principal"]) if valid else [],
            ))
        count += 1
        if count % 10 == 0:
            send(event="progress", frames=count)

    # Recompute past poses from the final pose graph. A frame missing there
    # inherits the correction of the closest earlier frame.
    optimized = {}
    if slam is not None:
        optimized = {p.timestamp_ns: matrix(np, p.pose) for p in tracker.get_all_slam_poses()}
    correction, final = np.eye(4), {}
    for stamp in sorted(raw):
        if stamp in optimized:
            correction = optimized[stamp] @ np.linalg.inv(raw[stamp])
        final[stamp] = correction @ raw[stamp]
    for item in training:
        stamp = item.pop("stamp")
        item["pose"] = final[stamp].tolist() if item["segment"] >= 0 else None
    # Gravity is reported in the moving rig frame. Bring it to world axes per segment.
    down = [[segments[s], (final[s][:3, :3] @ g).tolist()] for s, g in gravity]
    trajectory = [[s, segments[s], final[s].tolist()] for s in sorted(final)] if job.get("trajectory") else []
    send(event="result", gravity=down, trajectory=trajectory, views=training, frames=count, segments=segment + 1, loop_closures=loops,
         version=str(vslam.get_version()[0]))


def main():
    # Native libraries can print to stdout. Keep the protocol on a private descriptor.
    pipe = os.fdopen(os.dup(1), "w", encoding="utf8")
    os.dup2(2, 1)
    stream = sys.stdin.buffer

    def send(**message):
        pipe.write(json.dumps(message) + "\n")
        pipe.flush()

    try:
        job = json.loads(stream.readline())
        root = os.path.expanduser(job["root"])
        sys.path.insert(0, root)
        load_cuda(root)
        import numpy as np
        import cuvslam as vslam

        vslam.warm_up_gpu()
        send(event="ready", version=str(vslam.get_version()[0]))
        if not job.get("check"):
            run(vslam, np, job, stream, send)
    except BaseException as exc:
        send(event="error", message=f"{type(exc).__name__}: {exc}"[:600])
        sys.exit(1)


if __name__ == "__main__":
    main()
