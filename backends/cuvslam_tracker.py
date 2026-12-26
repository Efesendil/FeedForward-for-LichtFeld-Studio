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

FRAME = struct.Struct("<qi")  # timestamp in ns, training image index or -1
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
        if xyz is None:
            continue
        x, y, z = (float(v) for v in xyz)
        if not 1e-6 < z < 1e6:  # Also rejects NaN.
            continue
        u, v = focal[0] * x / z + principal[0], focal[1] * y / z + principal[1]
        if (u - obs.u) ** 2 + (v - obs.v) ** 2 <= MAX_REPROJECTION_PX ** 2:
            points.append([int(obs.id), round(float(obs.u), 2), round(float(obs.v), 2), z])
    return points


def run(vslam, np, job, stream, send):
    width, height = job["size"]
    camera = vslam.Camera()
    camera.size = (width, height)
    camera.focal = job["focal"]
    camera.principal = job["principal"]
    odometry = vslam.Tracker.OdometryConfig(
        odometry_mode=vslam.Tracker.OdometryMode.Mono,
        async_sba=False,
        enable_observations_export=True,
        enable_landmarks_export=True,
    )
    slam = None
    if job["loop_closure"]:
        # Offline use. Keep every pose graph node, and do not cut landmarks at
        # 100 units because monocular scale is arbitrary.
        slam = vslam.Tracker.SlamConfig(sync_mode=True, max_map_size=0, max_landmarks_distance=10000.0)
    tracker = vslam.Tracker(vslam.Rig([camera]), odometry, slam)

    raw, training = {}, []
    segment, tracking, count, loops, last_loop = -1, False, 0, 0, None
    while True:
        stamp, index = FRAME.unpack(read_exact(stream, FRAME.size))
        if stamp < 0:
            break
        image = np.frombuffer(read_exact(stream, width * height), np.uint8).reshape(height, width)
        estimate, _ = tracker.track(stamp, [image])
        state = tracker.odom.get_state()
        # Monocular tracking always returns a pose. While it initializes or is
        # lost it repeats the previous one and only reports warming_up.
        valid = estimate.world_from_rig is not None and not state.warming_up
        if valid and not tracking:
            segment += 1
        tracking = valid
        if valid:
            raw[stamp] = matrix(np, estimate.world_from_rig.pose)
        if slam is not None:
            closures = tracker.slam.get_loop_closure_poses()
            latest = closures[-1].timestamp_ns if closures else None
            if latest is not None and latest != last_loop:
                loops, last_loop = loops + 1, latest
        if index >= 0:
            training.append(dict(
                index=index, stamp=stamp, segment=segment if valid else -1,
                points=sparse_points(state, job["focal"], job["principal"]) if valid else [],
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
    send(event="result", views=training, frames=count, segments=segment + 1, loop_closures=loops,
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
