# SPDX-FileCopyrightText: 2026 FeedForward contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Calibrated sensor recordings in the EuRoC folder layout. Used by cuVSLAM only.

cam0 (and cam1, depth0, imu0) each hold sensor.yaml, data.csv and data/. The parent
folder of mav0 also works. Images are undistorted here, so tracking and export
both see an ideal pinhole camera.
"""

import csv
from pathlib import Path

import numpy as np

SETUPS = ("mono", "stereo", "rgbd")
LABELS = {"mono": "Monocular", "stereo": "Stereo", "rgbd": "RGB-D"}
STEREO_TOLERANCE = 1_000_000  # ns, cuVSLAM's own limit for a synchronized rig.
DEPTH_TOLERANCE = 20_000_000
NOISE = ("gyroscope_noise_density", "gyroscope_random_walk", "accelerometer_noise_density", "accelerometer_random_walk")


def locate(folder):
    root = Path(folder).expanduser()
    for candidate in (root, root / "mav0"):
        if (candidate / "cam0/data.csv").is_file():
            return candidate
    raise ValueError("Choose a recording folder with cam0/data.csv and cam0/sensor.yaml (EuRoC layout).")


def _config(folder):
    import yaml

    path = next((folder / n for n in ("sensor_recalibrated.yaml", "sensor.yaml") if (folder / n).is_file()), None)
    if path is None:
        raise ValueError(f"Missing {folder.name}/sensor.yaml.")
    text = path.read_text(encoding="utf8")
    if text.startswith("%YAML"):
        text = text.split("\n", 1)[1]  # OpenCV writes a header that YAML 1.1 parsers reject.
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        data = None
    if not isinstance(data, dict):
        raise ValueError(f"Cannot read {folder.name}/{path.name}.")
    return data


def _transform(config, name):
    value = config.get("T_BS")
    value = value.get("data") if isinstance(value, dict) else value
    try:
        matrix = np.array(value, float).reshape(4, 4)
    except (TypeError, ValueError):
        raise ValueError(f"{name}/sensor.yaml needs a 4 x 4 T_BS transform.") from None
    R = matrix[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-2) or np.linalg.det(R) < 0:
        raise ValueError(f"T_BS in {name}/sensor.yaml is not a rigid transform.")
    u, _, vt = np.linalg.svd(R)
    matrix[:3, :3] = u @ vt
    return matrix


def _rows(folder):
    path = folder / "data.csv"
    if not path.is_file():
        raise ValueError(f"Missing {folder.name}/data.csv.")
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [[c.strip() for c in row] for row in csv.reader(f) if row and not row[0].lstrip().startswith("#")]
    if rows and not rows[0][0].isdigit():
        rows = rows[1:]  # Header without a comment marker.
    try:
        return sorted(((int(row[0]), row[1:]) for row in rows), key=lambda r: r[0])
    except ValueError:
        raise ValueError(f"{folder.name}/data.csv needs integer timestamps in nanoseconds.") from None


def _images(folder):
    base = (folder / "data").resolve()
    result = []
    for stamp, row in _rows(folder):
        path = (base / (row[0] if row else f"{stamp}.png")).resolve()
        if path.parent != base:
            raise ValueError(f"{folder.name}/data.csv must name files inside {folder.name}/data.")
        if path.is_file():
            result.append((stamp, path))
    if not result:
        raise ValueError(f"No images listed in {folder.name}/data.csv were found.")
    return result


def _match(reference, other, tolerance):
    """Nearest item per reference timestamp, or None."""
    stamps = np.array([s for s, _ in other], np.int64)
    matched = []
    for stamp, _ in reference:
        i = int(np.searchsorted(stamps, stamp))
        near = min((j for j in (i - 1, i) if 0 <= j < len(stamps)), key=lambda j: abs(int(stamps[j]) - stamp))
        matched.append(other[near][1] if abs(int(stamps[near]) - stamp) <= tolerance else None)
    return matched


class Camera:
    def __init__(self, folder):
        import cv2

        config, name = _config(folder), folder.name
        try:
            fx, fy, cx, cy = map(float, config["intrinsics"])
            self.size = tuple(int(v) for v in config["resolution"])
            width, height = self.size
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{name}/sensor.yaml needs resolution and intrinsics (fu, fv, cu, cv).") from None
        if min(fx, fy, width, height) <= 0:
            raise ValueError(f"{name}/sensor.yaml has invalid intrinsics.")
        self.body, self.name = _transform(config, name), name
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        coefficients = np.array(config.get("distortion_coefficients") or [], float)
        model = str(config.get("distortion_model") or "none").lower()
        self.K, self.maps = K, None
        if not coefficients.any() or model in ("none", "pinhole"):
            return
        if model in ("radial-tangential", "radtan", "plumb_bob", "brown") and len(coefficients) in (4, 5, 8):
            # OpenCV order: k1 k2 p1 p2 k3 ...
            self.K, _ = cv2.getOptimalNewCameraMatrix(K, coefficients, self.size, 0)
            self.maps = cv2.initUndistortRectifyMap(K, coefficients, None, self.K, self.size, cv2.CV_32FC1)
        elif model in ("equidistant", "fisheye") and len(coefficients) == 4:
            self.K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, coefficients, self.size, np.eye(3), balance=0.0)
            self.maps = cv2.fisheye.initUndistortRectifyMap(K, coefficients, np.eye(3), self.K, self.size, cv2.CV_32FC1)
        else:
            raise ValueError(f"Unsupported distortion model {model} in {name}/sensor.yaml.")
        self.K = np.array([[self.K[0, 0], 0, self.K[0, 2]], [0, self.K[1, 1], self.K[1, 2]], [0, 0, 1.0]])

    def read(self, path, *, color=False, depth=False):
        import cv2

        flag = cv2.IMREAD_UNCHANGED if depth else cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
        image = cv2.imdecode(np.fromfile(path, np.uint8), flag)
        if image is None or image.shape[1::-1] != self.size:
            raise ValueError(f"Unreadable image or wrong resolution: {Path(path).name} in {self.name}.")
        if depth and (image.ndim != 2 or image.dtype != np.uint16):
            raise ValueError("Depth images must be single-channel 16-bit PNG files.")
        if self.maps is None:
            return image
        return cv2.remap(image, *self.maps, cv2.INTER_NEAREST if depth else cv2.INTER_LINEAR)


class Recording:
    def __init__(self, folder, setup, use_imu):
        root = locate(folder)
        if setup not in SETUPS:
            raise ValueError("Choose Monocular, Stereo or RGB-D.")
        self.setup, self.cameras = setup, [Camera(root / "cam0")]
        frames = _images(root / "cam0")
        second = [None] * len(frames)
        self.depth_scale = None
        if setup == "stereo":
            self.cameras.append(Camera(root / "cam1"))
            if self.cameras[1].size != self.cameras[0].size:
                raise ValueError("Both stereo cameras need the same resolution.")
            second = _match(frames, _images(root / "cam1"), STEREO_TOLERANCE)
        elif setup == "rgbd":
            try:
                self.depth_scale = float(_config(root / "depth0")["depth_scale"])
            except (KeyError, TypeError, ValueError):
                self.depth_scale = 0
            if not self.depth_scale > 0:
                raise ValueError("depth0/sensor.yaml needs depth_scale, the pixel value of one meter (often 1000).")
            second = _match(frames, _images(root / "depth0"), DEPTH_TOLERANCE)
        if setup != "mono":
            kept = [(s, a, b) for (s, a), b in zip(frames, second) if b is not None]
            if len(kept) < 0.5 * len(frames):
                raise ValueError(f"Only {len(kept)} of {len(frames)} cam0 images have a matching "
                                 f"{'cam1' if setup == 'stereo' else 'depth0'} image. Check the timestamps.")
        else:
            kept = [(s, a, None) for s, a in frames]
        # Repeated timestamps cannot be tracked.
        kept = [row for i, row in enumerate(kept) if not i or row[0] > kept[i - 1][0]]
        self.origin = kept[0][0]
        self.frames = kept
        self.rig = [np.linalg.inv(self.cameras[0].body) @ c.body for c in self.cameras]
        self.imu = self.imu_config = self.rig_from_imu = None
        if use_imu:
            self._load_imu(root / "imu0")

    def _load_imu(self, folder):
        config = _config(folder)
        try:
            self.imu_config = {k: float(config[k]) for k in NOISE}
            self.imu_config["frequency"] = float(config["rate_hz"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("imu0/sensor.yaml needs rate_hz and " + ", ".join(NOISE) + ".") from None
        if min(self.imu_config.values()) <= 0:
            raise ValueError("IMU noise values and rate_hz must be positive.")
        self.rig_from_imu = np.linalg.inv(self.cameras[0].body) @ _transform(config, "imu0")
        try:
            rows = [(stamp, [float(v) for v in row[:6]]) for stamp, row in _rows(folder)]
            samples = np.array([[self.seconds(s), *v] for s, v in rows], float).reshape(-1, 7)
        except ValueError:
            raise ValueError("imu0/data.csv needs timestamp, gyro x y z (rad/s), accelerometer x y z (m/s^2).") from None
        if not np.isfinite(samples).all():
            raise ValueError("imu0/data.csv contains invalid numbers.")
        self.imu = samples[np.concatenate(([True], np.diff(samples[:, 0]) > 0))] if len(samples) else samples
        end = self.seconds(self.frames[-1][0])
        overlap = self.imu[(self.imu[:, 0] >= 0) & (self.imu[:, 0] <= end)]
        if len(overlap) < 0.5 * end * 50:
            raise ValueError("The IMU data does not cover the images. Both need the same clock, and at least 100 Hz is advised.")
        still = np.median(np.linalg.norm(overlap[:, 4:7], axis=1))
        if not 5 < still < 15:
            raise ValueError(f"Typical accelerometer reading is {still:.2f}, expected about 9.81. Use m/s^2 and keep gravity in the data.")

    def seconds(self, stamp):
        return (stamp - self.origin) / 1e9


def fingerprint_files(folder):
    root = locate(folder)
    return sorted(p for name in ("cam0", "cam1", "depth0", "imu0") for p in (root / name).glob("*.*") if p.is_file())


def stage_images(settings, output, cancel, progress):
    """Write undistorted candidates named by timestamp. Selection continues in extract_frames."""
    import cv2

    recording = Recording(settings["input_path"], settings["camera_setup"], settings["use_imu"])
    output.mkdir()
    due, chosen = 0.0, []
    for stamp, path, _ in recording.frames:
        if recording.seconds(stamp) >= due - 1e-3:
            chosen.append((stamp, path))
            due = max(due + 1 / settings["fps"], recording.seconds(stamp))
    limit = settings["max_frames"] * (3 if settings.get("adaptive") else 1)
    if len(chosen) > limit:
        chosen = [chosen[round(i * (len(chosen) - 1) / max(1, limit - 1))] for i in range(limit)]
    for i, (stamp, path) in enumerate(chosen):
        if cancel.is_set():
            raise InterruptedError()
        image = recording.cameras[0].read(path, color=True)
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 97])
        if not ok:
            raise RuntimeError("Could not write a training image.")
        data.tofile(output / f"{stamp}.jpg")
        if i % 20 == 0:
            progress(0.1 * i / len(chosen), f"Undistorting images {i + 1}/{len(chosen)}")
    return output
