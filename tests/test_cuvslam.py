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

SIZE, FOCAL, FPS, COUNT = (640, 360), 520.0, 30, 75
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
    def __init__(self, cameras): self.cameras = cameras
def pose(m):
    m = np.array(m); t = np.trace(m[:3, :3]); w = np.sqrt(1 + t) / 2
    q = [(m[2,1]-m[1,2])/(4*w), (m[0,2]-m[2,0])/(4*w), (m[1,0]-m[0,1])/(4*w), w]
    return N(rotation=q, translation=list(m[:3, 3]))
class Tracker:
    OdometryMode = N(Mono="mono")
    @staticmethod
    def OdometryConfig(*, odometry_mode, async_sba, enable_observations_export, enable_landmarks_export):
        assert odometry_mode == "mono"
    @staticmethod
    def SlamConfig(*, sync_mode, max_map_size, max_landmarks_distance):
        assert sync_mode and max_map_size == 0
        return True
    def __init__(self, rig, odometry, slam=None):
        self.cam, self.n, self.last, self.poses = rig.cameras[0], 0, -1, []
        self.odom = N(get_state=lambda: self.state)
        self.slam = N(get_loop_closure_poses=lambda: [N(timestamp_ns=5)]) if slam else None
    def track(self, stamp, images):
        assert stamp > self.last and images[0].dtype == np.uint8 and images[0].ndim == 2
        assert images[0].shape == (self.cam.size[1], self.cam.size[0])
        self.last = stamp; self.n += 1
        # Identify the true frame from its pixels, independently of the protocol.
        small = images[0][::12, ::12].astype(int)
        errors = [np.abs(small - np.array(s)).mean() for s in WORLD["thumbs"]]
        self.frame = int(np.argmin(errors))
        c2w = np.array(WORLD["poses"][self.frame]); w2c = np.linalg.inv(c2w)
        cold = self.n < 4 or (self.n > 20 and self.frame in WORLD["lost"])
        obs, lms = [], []
        for i, p in enumerate(WORLD["points"]):
            x = w2c[:3, :3] @ p + w2c[:3, 3]
            u, v = (self.cam.focal[k] * x[k] / x[2] + self.cam.principal[k] for k in (0, 1))
            if x[2] > 0 and 0 <= u < self.cam.size[0] - 1 and 0 <= v < self.cam.size[1] - 1:
                obs.append(N(id=i, u=u, v=v))
                lms.append(N(id=i, coords=list(x) if i % 50 else [x[0] + 5, x[1], x[2]]))
        self.state = N(warming_up=cold, observations=obs, landmarks=lms)
        self.poses.append(N(timestamp_ns=stamp, pose=pose(c2w)))
        drift = c2w.copy(); drift[0, 3] += 0.01 * ((self.n - 1) // 3)
        return N(world_from_rig=N(pose=pose(drift if self.slam else c2w))), None
    def get_all_slam_poses(self): return self.poses[::3]
'''


def true_pose(i):
    a = 0.12 * np.sin(i / 25)
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    pose[:3, 3] = 0.035 * i, 0.12 * np.sin(i / 12), 0.01 * i
    return pose


def render():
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
    images = []
    for i in range(COUNT):
        w2c, image = np.linalg.inv(true_pose(i)), np.zeros(SIZE[::-1], np.uint8)
        for origin, right, down, texture in planes:
            H = K @ np.column_stack([w2c[:3, :3] @ right, w2c[:3, :3] @ down, w2c[:3, :3] @ origin + w2c[:3, 3]])
            flags = cv2.INTER_LINEAR
            warped = cv2.warpPerspective(texture, H, SIZE, flags=flags)
            mask = cv2.warpPerspective(np.full_like(texture, 255), H, SIZE, flags=flags)
            image = np.where(mask > 127, warped, image)
        images.append(image)
    points = [o + r * rng.uniform(0, t.shape[1]) + d * rng.uniform(0, t.shape[0])
              for o, r, d, t in planes for _ in range(150)]
    return images, np.array(points)


@unittest.skipIf(os.name == "nt", "The stand-in runs with a Linux python3")
class CuvslamPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.points = render()

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.video = self.root / "walk.mp4"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
        for image in self.images:
            writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        writer.release()
        self.install([])

    def install(self, lost):
        site = self.root / "site"
        (site / "cuvslam").mkdir(parents=True, exist_ok=True)
        (site / "cuvslam/__init__.py").write_text(FAKE)
        (site / "cuvslam/world.json").write_text(json.dumps(dict(
            poses=[true_pose(i).tolist() for i in range(COUNT)], points=self.points.tolist(), lost=lost,
            thumbs=[i[::12, ::12].tolist() for i in self.images])))
        runtime.marker().parent.mkdir(parents=True, exist_ok=True)
        runtime.marker().write_text(json.dumps(dict(version=runtime.VERSION, distro="", root=str(site))))
        self.enterContext(patch.object(runtime, "command", lambda distro, *a: [sys.executable, *a]))

    def settings(self, **extra):
        fov = float(np.degrees(2 * np.arctan(SIZE[0] / (2 * FOCAL))))
        return dict(MODELS["cuvslam"].options(), input_path=str(self.video), input_is_images=False, fps=6.0, hfov=fov,
                    output_dir=str(self.root / "out"), point_budget=5000, auto_level=False, tracking_size=640) | extra

    def run_job(self, **extra):
        output = pipeline.run_pipeline(self.settings(**extra), Event(), lambda *_: None)
        report = json.loads((output / "feedforward.json").read_text())
        rows = [r.split() for r in (output / "sparse/0/images.txt").read_text().splitlines() if r]
        points = np.loadtxt(output / "sparse/0/points3D.txt")
        return output, report, rows, points

    def check_poses(self, report, rows):
        """Exported cameras must match the true pose of the exact source frame, up to one rigid transform."""
        first = None
        for row, frame in zip(rows, report["frames"], strict=True):
            self.assertEqual(row[9], frame["image"])
            true = true_pose(int(cuvslam.FRAME_ID.search(frame["source"])[1]))
            qw, qx, qy, qz, *t = map(float, row[1:8])
            from scipy.spatial.transform import Rotation
            w2c = np.eye(4)
            w2c[:3, :3], w2c[:3, 3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix(), t
            offset = true @ w2c
            first = offset if first is None else first
            np.testing.assert_allclose(offset, first, atol=2e-3)

    def test_video_to_colmap(self):
        output, report, rows, points = self.run_job()
        self.assertEqual(len(rows), 15)
        self.assertEqual(report["diagnostics"]["notes"], [])
        # Every source frame up to the last sample, plus the reversed lead-in.
        self.assertGreater(report["diagnostics"]["frames_tracked"], 100)
        self.assertEqual(report["diagnostics"]["loop_closures"], 1)
        self.assertNotIn("omitted_images", report)
        self.assertFalse((output / "depths").exists())
        self.assertIn("NVIDIA Community License", (output / "MODEL_USAGE_NOTICE.txt").read_text())
        self.check_poses(report, rows)
        # Seeds come from true landmarks. The deliberately wrong ones (every 50th) are rejected.
        self.assertGreater(len(points), 200)
        distance = np.linalg.norm(points[:, None, 1:4] - self.points[None], axis=2)
        self.assertLess(distance.min(1).max(), 0.05)
        self.assertFalse(set(distance.argmin(1)[distance.min(1) < 0.01]) & set(range(0, len(self.points), 50)))
        width, height, fx, fy, cx, cy = map(float, (output / "sparse/0/cameras.txt").read_text().split()[2:8])
        np.testing.assert_allclose([width, height, fx, fy, cx, cy], [640, 360, FOCAL, FOCAL, 320, 180], atol=1e-6)
        # An identical request opens the finished dataset without tracking again.
        with patch.object(pipeline, "infer") as again:
            self.assertEqual(self.run_job()[0], output)
            again.assert_not_called()

    def test_lost_tracking_keeps_one_segment_and_reopens(self):
        self.install(list(range(20, 24)))
        output, report, rows, _ = self.run_job()
        self.assertEqual(report["image_count"], len(rows))
        self.assertEqual(len(rows) + len(report["omitted_images"]), 15)
        self.assertEqual(len(list((output / "images").iterdir())), len(rows))
        self.assertIn("without a reliable pose", report["diagnostics"]["notes"][0])
        self.assertTrue(all(name > "frame_000005" for name in (r[9] for r in rows)))
        with patch.object(pipeline, "infer") as again:
            self.assertEqual(self.run_job()[0], output)
            again.assert_not_called()

    def test_total_loss_and_tracker_errors_are_reported(self):
        self.install(list(range(COUNT)))
        with self.assertRaisesRegex(RuntimeError, "tracked only"):
            self.run_job()
        (self.root / "site/cuvslam/__init__.py").write_text("raise RuntimeError('no CUDA device')")
        with self.assertRaisesRegex(RuntimeError, "no CUDA device"):
            self.run_job()
        with self.assertRaisesRegex(RuntimeError, "no CUDA device"):
            cuvslam.check_imports()
        self.assertFalse(any(p.name.startswith("walk") for p in (self.root / "out").iterdir()))

    def test_image_folder(self):
        folder = self.root / "photos"
        folder.mkdir()
        for i in range(0, COUNT, 5):
            cv2.imwrite(str(folder / f"{i:03d}.png"), self.images[i])
        _, report, rows, _ = self.run_job(input_path=str(folder), input_is_images=True, loop_closure=False)
        self.assertEqual(len(rows), 15)
        self.assertEqual(report["diagnostics"]["loop_closures"], 0)

    def test_lens_estimate_from_images(self):
        frames = []
        for i in range(0, COUNT, 3):
            frames.append(self.root / f"{i:03d}.png")
            cv2.imwrite(str(frames[-1]), self.images[i])
        focal, info = cuvslam.calibrate(frames, Event(), lambda *_: None)
        self.assertAlmostEqual(focal / FOCAL, 1, delta=0.03)
        self.assertGreater(info["images"], 12)
        flat = [self.root / f"flat{i}.png" for i in range(8)]
        for path in flat:
            cv2.imwrite(str(path), np.full(SIZE[::-1], 90, np.uint8))
        with self.assertRaisesRegex(RuntimeError, "horizontal field of view"):
            cuvslam.calibrate(flat, Event(), lambda *_: None)

    def test_cancel_stops_the_tracker(self):
        cancel = Event()

        def progress(_, message):
            if message.startswith("Tracking"):
                cancel.set()

        with self.assertRaises(InterruptedError):
            pipeline.run_pipeline(self.settings(), cancel, progress)


class CuvslamRuntimeTests(unittest.TestCase):
    def test_source_limits(self):
        base = dict(MODELS["cuvslam"].options(), input_is_images=False, input_path="a.mp4", fps=10)
        validate(base)
        for bad, message in ((dict(input_path=["a.mp4", "b.mp4"]), "one continuous"), (dict(panorama=True), "360"),
                             (dict(auto_mask=dict(model="sam")), "PyTorch"), (dict(hfov=4), "field of view"),
                             (dict(tracking_fps=1), "tracking rate")):
            with self.assertRaisesRegex(ValueError, message):
                validate(dict(base, **bad))
        self.assertEqual(source_problem("loopmap", 4, True, "sam"), "")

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
