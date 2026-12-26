# SPDX-FileCopyrightText: 2026 FeedForward contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""cuVSLAM adapter and runtime. A stand-in module replaces NVIDIA's library, so no GPU is needed.

The stand-in mirrors the cuvslam 17.0.1 Python API and answers with known poses.
It checks the process protocol, coordinates and export, never tracking quality.
"""

import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import worker

worker.bootstrap()
import cv2
import numpy as np

from feedforward import cuvslam_runtime as runtime, installer, pipeline
from feedforward.backends import MODELS, cuvslam, source_problem, validate

SIZE, FOCAL, FPS, COUNT = (640, 360), 520.0, 30, 150
K = np.array([[FOCAL, 0, (SIZE[0] - 1) / 2], [0, FOCAL, (SIZE[1] - 1) / 2], [0, 0, 1.0]])

FAKE = '''
import json, os
from types import SimpleNamespace as N
import numpy as np
print("native library noise on stdout")
WORLD = json.load(open(os.path.join(os.path.dirname(__file__), "world.json")))
def get_version(): return ("17.0.1+fake", 17, 0, 1)
def warm_up_gpu(): pass
class Camera: pass
class Rig:
    def __init__(self, cameras, imus=()): self.cameras, self.imus = cameras, imus
class ImuCalibration: pass
class ImuMeasurement: pass
def Pose(*, rotation, translation): return N(rotation=rotation, translation=translation)
def mat(p):
    x, y, z, w = p.rotation; m = np.eye(4)
    m[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                 [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    m[:3, 3] = p.translation
    return m
def pose(m):
    m = np.array(m); t = np.trace(m[:3, :3]); w = np.sqrt(1 + t) / 2
    q = [(m[2,1]-m[1,2])/(4*w), (m[0,2]-m[2,0])/(4*w), (m[1,0]-m[0,1])/(4*w), w]
    return N(rotation=q, translation=list(m[:3, 3]))
class Tracker:
    OdometryMode = N(Multicamera="stereo", Inertial="inertial", RGBD="rgbd", Multisensor="multi")
    @staticmethod
    def OdometryMultisensorSettings(*, depth_camera_ids, depth_scale_factor):
        assert depth_camera_ids == [0]
        return depth_scale_factor
    @staticmethod
    def OdometryRGBDSettings(*, depth_camera_id, depth_scale_factor):
        assert depth_camera_id == 0
        return depth_scale_factor
    @staticmethod
    def OdometryConfig(*, odometry_mode, async_sba, enable_observations_export, enable_landmarks_export,
                       multisensor_settings=None, rgbd_settings=None):
        assert (odometry_mode == "multi") == (multisensor_settings is not None)
        assert (odometry_mode == "rgbd") == (rgbd_settings is not None)
        return N(mode=odometry_mode, depth_scale=multisensor_settings or rgbd_settings)
    @staticmethod
    def SlamConfig(*, sync_mode, max_map_size):
        assert sync_mode and max_map_size == 0
        return True
    def __init__(self, rig, odometry, slam=None):
        self.cam, self.n, self.last, self.poses = rig.cameras[0], 0, -1, []
        self.rig, self.config, self.imu = rig, odometry, []
        assert np.allclose(mat(self.cam.rig_from_camera), np.eye(4))
        mode = odometry.mode
        assert len(rig.cameras) == (2 if mode in ("stereo", "inertial") else 1)
        assert len(rig.imus) == (mode in ("inertial", "multi"))
        if len(rig.cameras) == 2:
            assert np.allclose(mat(rig.cameras[1].rig_from_camera), WORLD["cam1"], atol=1e-6)
        if rig.imus:
            assert np.allclose(mat(rig.imus[0].rig_from_imu), WORLD["imu"], atol=1e-6)
            assert rig.imus[0].frequency == 200 and rig.imus[0].gyroscope_noise_density > 0
        self.odom = N(get_state=lambda: self.state)
        self.slam = N(get_loop_closure_poses=lambda: [N(timestamp_ns=5)]) if slam else None
    def register_imu_measurement(self, sensor, m):
        assert sensor == 0 and m.timestamp_ns >= self.last
        assert len(m.angular_velocities) == len(m.linear_accelerations) == 3
        assert 5 < np.linalg.norm(m.linear_accelerations) < 15
        self.last = m.timestamp_ns; self.imu.append(m.timestamp_ns)
    def check_sensors(self, stamp, images, depths):
        """Second images must show the same scene through the calibrated rig."""
        if self.rig.imus and self.n > 1:
            assert len(self.imu) >= 3 and max(self.imu) <= stamp and stamp - max(self.imu) < 6e6, self.imu
        self.imu = []
        assert (depths is not None) == (self.config.mode in ("rgbd", "multi"))
        if depths is not None:
            assert depths[0].dtype == np.uint16 and depths[0].shape == images[0].shape
            match = []
            for o, lm in zip(self.state.observations, self.state.landmarks):
                around = depths[0][max(0, int(o.v)-1):int(o.v)+3, max(0, int(o.u)-1):int(o.u)+3] / self.config.depth_scale
                if o.id % 50 and np.ptp(around) < 0.05:
                    match.append(abs(around.mean() - lm.coords[2]) < 0.06)
            assert np.mean(match) > 0.7  # The rest is hidden behind the foreground.
        if len(images) == 2:
            other, errors, wrong = self.rig.cameras[1], [], []
            to_other = np.linalg.inv(mat(other.rig_from_camera))
            for o, lm in zip(self.state.observations, self.state.landmarks):
                if o.id % 50 == 0: continue
                x = to_other[:3, :3] @ lm.coords + to_other[:3, 3]
                u, v = (int(round(other.focal[k] * x[k] / x[2] + other.principal[k])) for k in (0, 1))
                a, b = int(round(o.u)), int(round(o.v))
                if 4 <= u < images[1].shape[1]-4 and 4 <= v < images[1].shape[0]-4 and 4 <= a < images[0].shape[1]-4 and 4 <= b < images[0].shape[0]-4:
                    p, q, r = (i[y-4:y+5, z-4:z+5].astype(float) for i, y, z in ((images[0], b, a), (images[1], v, u), (images[1], b, a)))
                    errors.append(np.abs(p - q).mean()); wrong.append(np.abs(p - r).mean())
            assert np.median(errors) < 0.6 * np.median(wrong), (np.median(errors), np.median(wrong))
    def track(self, stamp, images, depths=None):
        assert stamp > self.last and images[0].dtype == np.uint8 and images[0].ndim == 2
        assert images[0].shape == (self.cam.size[1], self.cam.size[0])
        self.last = stamp; self.n += 1
        # Identify the true frame from its pixels, independently of the protocol.
        small = images[0][::12, ::12].astype(int)
        errors = [np.abs(small - np.array(s)).mean() for s in WORLD["thumbs"]]
        self.frame = int(np.argmin(errors))
        c2w = np.array(WORLD["poses"][self.frame]); w2c = np.linalg.inv(c2w)
        lost = self.frame in WORLD["lost"]
        obs, lms = [], []
        for i, p in enumerate(WORLD["points"]):
            x = w2c[:3, :3] @ p + w2c[:3, 3]
            u, v = (self.cam.focal[k] * x[k] / x[2] + self.cam.principal[k] for k in (0, 1))
            if x[2] > 0 and 0 <= u < self.cam.size[0] - 1 and 0 <= v < self.cam.size[1] - 1:
                obs.append(N(id=i, u=u, v=v))
                lms.append(N(id=i, coords=list(x) if i % 50 else [x[0] + 5, x[1], x[2]]))
        gravity = list(c2w[:3, :3].T @ np.array(WORLD["down"]) * 9.81) if self.rig.imus and self.n > 10 else None
        self.state = N(warming_up=False, observations=obs, landmarks=lms, gravity=gravity)
        self.check_sensors(stamp, images, depths)
        if lost: return N(world_from_rig=None), None
        self.poses.append(N(timestamp_ns=stamp, pose=pose(c2w)))
        drift = c2w.copy(); drift[0, 3] += 0.01 * ((self.n - 1) // 3)
        return N(world_from_rig=N(pose=pose(drift if self.slam else c2w))), None
    def get_all_slam_poses(self): return self.poses[::3]
'''


def true_pose(i):
    """Smooth in i, so IMU samples can be derived between frames."""
    a = 0.12 * np.sin(i / 25)
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    pose[:3, 3] = 0.024 * i, 0.12 * np.sin(i / 12), 0.005 * i
    return pose


def project(planes, w2c, K, size, *, depth=False):
    image = np.zeros(size[::-1], np.float32 if depth else np.uint8)
    rays = np.linalg.inv(K) @ np.stack([*map(np.ravel, np.meshgrid(np.arange(size[0]), np.arange(size[1]))), np.ones(size[0] * size[1])])
    for origin, right, down, texture in planes:
        a, b, o = w2c[:3, :3] @ right, w2c[:3, :3] @ down, w2c[:3, :3] @ origin + w2c[:3, 3]
        H = K @ np.column_stack([a, b, o])
        mask = cv2.warpPerspective(np.full_like(texture, 255), H, size) > 127
        if depth:
            normal = np.cross(a, b)
            values = (normal @ o / (normal @ rays)).reshape(size[::-1])
        else:
            values = cv2.warpPerspective(texture, H, size)
        image = np.where(mask, values, image)
    return image


def scene():
    """Three textured planes with parallax, viewed by a moving pinhole camera."""
    rng = np.random.default_rng(3)
    planes = []  # origin, axis per texture pixel, axis per texture pixel
    for origin, right, down in (([-4, -3, 6], [10, 0, 0], [0, 5, 0]), ([-4, 1.4, 1], [10, 0, 0], [0, 0, 5]),
                                ([0.2, -0.6, 3.6], [1.6, 0, 0.3], [0, 1.2, 0])):
        h, w = int(110 * np.linalg.norm(down)), int(110 * np.linalg.norm(right))
        texture = np.full((h, w), 110, np.uint8)
        for _ in range(w * h // 260):
            x, y, r = rng.integers(0, w), rng.integers(0, h), rng.integers(2, 13)
            cv2.rectangle(texture, (int(x), int(y)), (int(x + r), int(y + rng.integers(2, 13))), int(rng.integers(0, 255)), -1)
        planes.append((np.array(origin, float), np.array(right) / w, np.array(down) / h, cv2.GaussianBlur(texture, (3, 3), 0)))
    points = [o + r * rng.uniform(0, t.shape[1]) + d * rng.uniform(0, t.shape[0])
              for o, r, d, t in planes for _ in range(150)]
    return planes, np.array(points)


def render():
    planes, points = scene()
    return [project(planes, np.linalg.inv(true_pose(i)), K, SIZE) for i in range(COUNT)], points


def rigid(rx, ry, rz, *t):
    from scipy.spatial.transform import Rotation

    m = np.eye(4)
    m[:3, :3], m[:3, 3] = Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix(), t or (0, 0, 0)
    return m


DOWN = rigid(12, 0, -9)[:3, :3] @ [0, 1, 0]  # The first camera is tilted, so world axes are not level.
BODY_CAM0, BODY_CAM1, BODY_IMU = rigid(5, -80, 90, 0.1, 0.02, 0.03), None, rigid(1, 2, 178, 0.01, -0.04, 0.02)
CAM0_CAM1 = rigid(0.4, -0.7, 0.3, 0.14, 0.002, -0.001)
BODY_CAM1 = BODY_CAM0 @ CAM0_CAM1
CAM0_IMU = np.linalg.inv(BODY_CAM0) @ BODY_IMU
GYRO_BIAS, ACCEL_BIAS = np.array([0.02, -0.013, 0.008]), np.array([0.05, -0.04, 0.03])


def imu_samples(pose, duration, *, rate=200, noise=1.0, seed=1):
    """Differentiate a camera trajectory (seconds to camera-to-world) and measure it like a biased, noisy IMU."""
    from scipy.spatial.transform import Rotation

    rng, h, rows = np.random.default_rng(seed), 1e-3, []
    for t in np.arange(0, duration, 1 / rate):
        a, b, c = (pose(t + d) @ CAM0_IMU for d in (-h, 0, h))
        gyro = Rotation.from_matrix(a[:3, :3].T @ c[:3, :3]).as_rotvec() / (2 * h)
        force = b[:3, :3].T @ ((a[:3, 3] - 2 * b[:3, 3] + c[:3, 3]) / h**2 - 9.81 * DOWN)
        rows.append([t, *(gyro + GYRO_BIAS + noise * 0.003 * rng.normal(size=3)),
                     *(force + ACCEL_BIAS + noise * 0.03 * rng.normal(size=3))])
    return np.array(rows)


def write_recording(folder, *, distorted=False, start=1403636579763555584):
    """A small EuRoC-style recording of the rendered scene with every sensor."""
    planes, _ = scene()
    intrinsics = {"cam0": K, "cam1": np.array([[505.0, 0, 316], [0, 507, 183], [0, 0, 1]]), "depth0": K}
    coefficients = [-0.12, 0.03, 0.001, -0.0008] if distorted else [0, 0, 0, 0]
    maps = {}
    for name in ("cam0", "cam1", "depth0"):
        k = intrinsics[name]
        (folder / name / "data").mkdir(parents=True)
        body = dict(cam0=BODY_CAM0, cam1=BODY_CAM1, depth0=BODY_CAM0)[name]
        (folder / name / "sensor.yaml").write_text(
            f"T_BS:\n  cols: 4\n  rows: 4\n  data: {body.ravel().tolist()}\nresolution: {list(SIZE)}\n"
            f"intrinsics: [{k[0, 0]}, {k[1, 1]}, {k[0, 2]}, {k[1, 2]}]\ndistortion_model: radial-tangential\n"
            f"distortion_coefficients: {coefficients}\ndepth_scale: 1000\n")
        # For each distorted pixel, the ideal pixel to copy from an oversized rendering.
        grid = np.stack(np.meshgrid(*map(np.arange, SIZE)), -1).reshape(-1, 1, 2).astype(np.float64)
        ideal = cv2.undistortPoints(grid, k, np.array(coefficients), R=None, P=k)
        maps[name] = (ideal.reshape(*SIZE[::-1], 2) + PAD).astype(np.float32)
    rows = []
    for i in range(COUNT):
        stamp = start + round(i * 1e9 / FPS)
        rows.append(f"{stamp},{stamp}.png")
        for name in maps:
            pose = true_pose(i) @ (CAM0_CAM1 if name == "cam1" else np.eye(4))
            k = intrinsics[name] + [[0, 0, PAD], [0, 0, PAD], [0, 0, 0]]
            image = project(planes, np.linalg.inv(pose), k, (SIZE[0] + 2 * PAD, SIZE[1] + 2 * PAD), depth=name == "depth0")
            if name == "depth0":
                image = np.clip(image * 1000, 0, 65535).astype(np.uint16)
            method = cv2.INTER_NEAREST if name == "depth0" else cv2.INTER_LINEAR
            cv2.imwrite(str(folder / name / "data" / f"{stamp}.png"), cv2.remap(image, maps[name], None, method))
    for name in maps:
        (folder / name / "data.csv").write_text("#timestamp [ns],filename\n" + "\n".join(rows) + "\n")
    (folder / "imu0").mkdir()
    (folder / "imu0/sensor.yaml").write_text(
        f"T_BS:\n  cols: 4\n  rows: 4\n  data: {BODY_IMU.ravel().tolist()}\nrate_hz: 200\n"
        "gyroscope_noise_density: 1.7e-4\ngyroscope_random_walk: 1.9e-5\n"
        "accelerometer_noise_density: 2.0e-3\naccelerometer_random_walk: 3.0e-3\n")
    samples = imu_samples(lambda t: true_pose(t * FPS), COUNT / FPS)
    (folder / "imu0/data.csv").write_text("#timestamp,w_x,w_y,w_z,a_x,a_y,a_z\n" + "".join(
        ",".join([str(start + round(r[0] * 1e9)), *(repr(float(v)) for v in r[1:])]) + "\n" for r in samples))


PAD = 60


@unittest.skipIf(os.name == "nt", "The stand-in runs with a Linux python3")
class RecordingTests(unittest.TestCase):
    """Stereo and RGB-D, with and without the IMU, through the full export."""

    @classmethod
    def setUpClass(cls):
        cls.images, cls.points = render()
        cls.storage = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.storage.cleanup)
        cls.plain, cls.lens = Path(cls.storage.name) / "plain/mav0", Path(cls.storage.name) / "lens/mav0"
        write_recording(cls.plain)
        write_recording(cls.lens, distorted=True)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch.object(runtime, "command", lambda distro, *a: [sys.executable, *a]))

    def install(self, lost=(), images=None):
        site = self.root / "site"
        (site / "cuvslam").mkdir(parents=True, exist_ok=True)
        (site / "cuvslam/__init__.py").write_text(FAKE)
        (site / "cuvslam/world.json").write_text(json.dumps(dict(
            poses=[true_pose(i).tolist() for i in range(COUNT)], points=self.points.tolist(), lost=list(lost),
            thumbs=[i[::12, ::12].tolist() for i in images or self.images],
            cam1=CAM0_CAM1.tolist(), imu=CAM0_IMU.tolist(), down=DOWN.tolist())))
        runtime.marker().parent.mkdir(parents=True, exist_ok=True)
        runtime.marker().write_text(json.dumps(dict(version=runtime.VERSION, distro="", root=str(site))))

    def settings(self, setup, imu, folder=None, **extra):
        return dict(MODELS["cuvslam"].options(), input_path=str((folder or self.plain).parent), input_is_images=True,
                    recording=True, camera_setup=setup, use_imu=imu, fps=6.0, output_dir=str(self.root / "out"),
                    point_budget=5000, auto_level=False, tracking_size=640) | extra

    def run_job(self, settings):
        output = pipeline.run_pipeline(settings, Event(), lambda *_: None)
        report = json.loads((output / "feedforward.json").read_text())
        rows = [r.split() for r in (output / "sparse/0/images.txt").read_text().splitlines() if r]
        return output, report, rows, np.loadtxt(output / "sparse/0/points3D.txt")

    def record(self, setup, imu, folder=None, lost=(), **extra):
        images = None
        if folder:  # Only lets the stand-in recognize frames. Geometry is compared with an independent rendering.
            from feedforward.recording import Recording

            source = Recording(folder, "stereo", False)
            images = [source.cameras[0].read(path) for _, path, _ in source.frames]
        self.install(lost, images)
        return self.run_job(self.settings(setup, imu, folder, **extra))

    def test_finished_dataset_is_reopened(self):
        output, report, *_ = self.record("stereo", True)
        self.assertEqual(report["diagnostics"]["loop_closures"], 1)
        self.assertEqual(report["diagnostics"]["frames_tracked"], (COUNT // 5 - 1) * 5 + 1)
        self.assertIn("NVIDIA Community License", (output / "MODEL_USAGE_NOTICE.txt").read_text())
        with patch.object(pipeline, "infer") as again:
            self.assertEqual(self.run_job(self.settings("stereo", True))[0], output)
            again.assert_not_called()

    def test_lost_tracking_keeps_one_segment(self):
        output, report, rows, _ = self.record("stereo", False, lost=range(30, 34), loop_closure=False)
        self.assertEqual(report["image_count"], len(rows))
        self.assertGreater(len(report["omitted_images"]), 4)
        self.assertEqual(len(rows) + len(report["omitted_images"]), COUNT // 5)
        self.assertEqual(len(list((output / "images").iterdir())), len(rows))
        self.assertTrue(all(r[9] > max(report["omitted_images"]) for r in rows))
        self.assertIn("without a reliable pose", report["diagnostics"]["notes"][0])

    def test_total_loss_and_tracker_errors_are_reported(self):
        with self.assertRaisesRegex(RuntimeError, "tracked only"):
            self.record("stereo", False, lost=range(COUNT))
        (self.root / "site/cuvslam/__init__.py").write_text("raise RuntimeError('no CUDA device')")
        with self.assertRaisesRegex(RuntimeError, "no CUDA device"):
            self.run_job(self.settings("stereo", False))
        with self.assertRaisesRegex(RuntimeError, "no CUDA device"):
            cuvslam.check_imports()
        self.assertFalse(any(p.name.startswith("plain") for p in (self.root / "out").iterdir()))

    def test_cancel_stops_the_tracker(self):
        self.install()
        cancel = Event()

        def progress(_, message):
            if message.startswith("Tracking"):
                cancel.set()

        with self.assertRaises(InterruptedError):
            pipeline.run_pipeline(self.settings("rgbd", True), cancel, progress)

    def true_points(self, points):
        """Distance from every exported point to the closest scene plane, in meters."""
        planes, _ = scene()
        distance = []
        for origin, right, down, texture in planes:
            normal = np.cross(right, down)
            normal /= np.linalg.norm(normal)
            distance.append(np.abs((points[:, 1:4] - origin) @ normal))
        return np.min(distance, axis=0)

    def check(self, report, rows):
        from scipy.spatial.transform import Rotation

        self.assertEqual(len(rows), COUNT // 5)
        for row, frame in zip(rows, report["frames"], strict=True):
            true = true_pose((int(Path(frame["source"]).stem) - 1403636579763555584) * FPS / 1e9)
            qw, qx, qy, qz, *t = map(float, row[1:8])
            R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            np.testing.assert_allclose(R, true[:3, :3].T, atol=1e-4)
            np.testing.assert_allclose(-R.T @ t, true[:3, 3], atol=2e-3)

    def test_stereo_and_stereo_inertial(self):
        for imu in (False, True):
            output, report, rows, points = self.record("stereo", imu)
            self.check(report, rows)
            self.assertEqual(report["scale"], "metric")
            self.assertEqual(report["diagnostics"]["imu"]["applied"], imu)
            self.assertFalse((output / "depths").exists())
            self.assertLess(np.percentile(self.true_points(points), 95), 0.05)
            self.assertTrue(output.name.startswith("plain_stereo"))

    def test_rgbd_and_rgbd_inertial_export_measured_depth(self):
        for imu in (False, True):
            output, report, rows, points = self.record("rgbd", imu)
            self.check(report, rows)
            self.assertEqual(report["scale"], "metric")
            self.assertEqual(report["depth_maps"], COUNT // 5)
            self.assertGreater(len(points), 4000)
            self.assertLess(np.percentile(self.true_points(points), 95), 0.03)

    def test_gravity_levels_the_scene(self):
        for setup in ("stereo", "rgbd"):
            _, report, rows, _ = self.record(setup, True, auto_level=True)
            from scipy.spatial.transform import Rotation
            qw, qx, qy, qz = map(float, rows[0][1:5])
            true = true_pose((int(Path(report["frames"][0]["source"]).stem) - 1403636579763555584) * FPS / 1e9)
            exported_from_world = Rotation.from_quat([qx, qy, qz, qw]).as_matrix().T @ true[:3, :3].T
            angle = np.degrees(np.arccos(np.clip(exported_from_world @ DOWN @ [0, 1, 0], -1, 1)))
            self.assertLess(angle, 1.0, setup)

    def test_distorted_recording_becomes_pinhole(self):
        # The stand-in checks stereo and depth consistency on the undistorted images it receives.
        for setup in ("stereo", "rgbd"):
            output, report, rows, points = self.record(setup, True, self.lens)
            self.check(report, rows)
            fx, fy, cx, cy = map(float, (output / "sparse/0/cameras.txt").read_text().split()[4:8])
            image = cv2.imread(str(output / "images" / rows[4][9]), cv2.IMREAD_GRAYSCALE).astype(float)
            ideal = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]])
            i = (int(Path(report["frames"][4]["source"]).stem) - 1403636579763555584) * FPS / 1e9
            planes, _ = scene()
            expected = project(planes, np.linalg.inv(true_pose(i)), ideal, SIZE).astype(float)
            shifted = np.abs(image[:, 2:] - expected[:, :-2]).mean()
            self.assertLess(np.abs(image - expected).mean(), 0.35 * shifted)
            self.assertLess(np.percentile(self.true_points(points), 95), 0.06)

    def test_invalid_recordings_explain_the_problem(self):
        import shutil
        from feedforward.recording import Recording

        broken = self.root / "broken"
        shutil.copytree(self.plain, broken)
        text = (broken / "imu0/data.csv").read_text().splitlines()
        cases = [("imu0/data.csv", "\n".join(text[:40]), "same clock"),
                 ("imu0/data.csv", "\n".join(",".join([*r.split(",")[:4], "0", "0", "1"]) for r in text[1:]), "9.81"),
                 ("imu0/sensor.yaml", "rate_hz: 200\n", "gyroscope_noise_density")]
        for name, content, message in cases:
            original = (broken / name).read_text()
            (broken / name).write_text(content)
            with self.assertRaisesRegex(ValueError, message):
                Recording(broken, "stereo", True)
            Recording(broken, "stereo", False)
            (broken / name).write_text(original)
        (broken / "cam1/data.csv").write_text("#t,f\n" + "\n".join(
            f"{int(r.split(',')[0]) + 9_000_000},{r.split(',')[1]}" for r in (broken / "cam1/data.csv").read_text().splitlines()[1:]))
        with self.assertRaisesRegex(ValueError, "timestamps"):
            Recording(broken, "stereo", True)
        (broken / "cam0/data.csv").write_text("1,../../secret.png\n")
        with self.assertRaisesRegex(ValueError, "inside cam0/data"):
            Recording(broken, "stereo", False)
        with self.assertRaisesRegex(ValueError, "EuRoC"):
            Recording(self.root, "stereo", False)
        with self.assertRaisesRegex(ValueError, "Visual SLAM"):
            validate(dict(MODELS["loopmap"].options(), recording=True, input_is_images=True, camera_setup="stereo", use_imu=True))


class CuvslamRuntimeTests(unittest.TestCase):
    def test_source_limits(self):
        base = dict(MODELS["cuvslam"].options(), input_is_images=True, recording=True, camera_setup="stereo",
                    use_imu=True, fps=3.0)
        validate(base)
        for bad, message in ((dict(recording=False), "Sensor recording"), (dict(camera_setup="mono"), "Stereo or RGB-D"),
                             (dict(auto_mask=dict(model="sam")), "PyTorch"), (dict(tracking_fps=1), "tracking rate")):
            with self.assertRaisesRegex(ValueError, message):
                validate(dict(base, **bad))
        self.assertEqual(source_problem("loopmap", False, "sam"), "")
        self.assertIn("Visual SLAM", source_problem("loopmap", True))

    def test_wheel_choice(self):
        self.assertEqual(runtime.cuda_tag(dict(driver="581.29")), "cu13")
        self.assertEqual(runtime.cuda_tag(dict(driver="572.16")), "cu12")
        self.assertEqual(runtime.cuda_tag({}), "cu12")
        self.assertEqual(runtime.python_tag(dict(python=[3, 12], libc="2.39")), "cp312")
        self.assertEqual(runtime.python_tag(dict(python=[3, 10], libc="2.35")), "cp310")
        with self.assertRaisesRegex(RuntimeError, "Ubuntu 24.04"):
            runtime.python_tag(dict(python=[3, 11], libc="2.36"))
        self.assertEqual(runtime.wheel("cu13", "cp312")[0], "cuvslam-17.0.1+cu13-cp312-abi3-manylinux_2_39_x86_64.whl")

    def test_wsl_selection(self):
        def listing(text, code=0):
            return patch.object(runtime.subprocess, "run", return_value=unittest.mock.Mock(
                stdout=text.encode("utf-16"), returncode=code))
        with patch.object(runtime.os, "name", "nt"), patch.object(runtime.shutil, "which", return_value="wsl.exe"):
            with listing("docker-desktop\r\nDebian\r\nUbuntu-24.04\r\n"):
                self.assertEqual(runtime.find_distro(), "Ubuntu-24.04")
                with patch.dict(os.environ, {runtime.DISTRO_ENV: "Debian"}):
                    self.assertEqual(runtime.find_distro(), "Debian")
            for text, code in (("docker-desktop\r\n", 0), ("No distributions", 1)):
                with listing(text, code), self.assertRaisesRegex(RuntimeError, "wsl --install"):
                    runtime.find_distro()
        self.assertEqual(runtime.command("Ubuntu-24.04", "-V"), ["wsl.exe", "-d", "Ubuntu-24.04", "--exec", "python3", "-V"])

    def test_hardware_rules(self):
        small = dict(supported=False, detected=True, message="below the floor")
        self.assertEqual(installer.hardware_problem("cuvslam", small), "")
        self.assertEqual(installer.hardware_problem("omega", small), "below the floor")
        self.assertIn("NVIDIA GPU", installer.hardware_problem("cuvslam", dict(supported=False, detected=False)))
        self.assertEqual(installer.hardware_problem("loopmap", dict(supported=False)), "")


if __name__ == "__main__":
    unittest.main()
