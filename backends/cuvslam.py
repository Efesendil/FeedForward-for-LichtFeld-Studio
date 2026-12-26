# SPDX-FileCopyrightText: 2026 FeedForward contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Monocular NVIDIA cuVSLAM. Tracks the source video and exports poses for the training images.

The tracker needs small motions between frames, so it follows the video at
its own rate. Only the sampled training images reach the dataset. cuVSLAM
gives sparse landmarks, which are stored as sparse depth and become the seed cloud.
"""

from collections import Counter
import json
import math
from pathlib import Path
import queue
import re
import struct
import tempfile
import threading

import numpy as np

from . import MODELS, Result, View
from .geometry import image_size, resize

FRAME = struct.Struct("<qi")
SECOND = 1_000_000_000
LEAD_SECONDS = 2.0
LEAD_FRAMES = 60
GRID = 640
FRAME_ID = re.compile(r"#frame=(\d+)")
SAMPLE_ID = re.compile(r"#sample=(\d+)@([\d.eE+-]+)fps$")


def check_imports():
    """Load cuVSLAM and initialize CUDA in the Linux runtime, without tracking anything."""
    session = Session(dict(check=True), threading.Event())
    try:
        session.wait("ready")
    finally:
        session.close()


class Session:
    """Frames go in and JSON replies come out on separate threads, so neither pipe can stall."""

    def __init__(self, job, cancel):
        from ..cuvslam_runtime import launch

        self.cancel, self.replies, self.tracked = cancel, queue.Queue(), 0
        self.proc, root = launch()
        threading.Thread(target=self._read, daemon=True).start()
        self.write(json.dumps(dict(job, root=root)).encode("utf8") + b"\n", flush=True)

    def _read(self):
        try:
            for line in self.proc.stdout:
                try:
                    self.replies.put(json.loads(line))
                except ValueError:
                    continue
        finally:
            self.replies.put(None)

    def write(self, data, flush=False):
        try:
            self.proc.stdin.write(data)
            if flush:
                self.proc.stdin.flush()
        except OSError:
            self.wait("result")  # Report the tracker's own error where there is one.
            raise RuntimeError("cuVSLAM stopped accepting frames.") from None

    def poll(self, block=False):
        try:
            reply = self.replies.get(timeout=0.2) if block else self.replies.get_nowait()
        except queue.Empty:
            return {}
        if reply is None:
            raise RuntimeError("cuVSLAM stopped unexpectedly. Check the GPU driver and WSL, then repair dependencies.")
        if reply["event"] == "error":
            raise RuntimeError("cuVSLAM: " + reply["message"])
        if reply["event"] == "progress":
            self.tracked = reply["frames"]
        return reply

    def wait(self, event, report=None):
        while True:
            if self.cancel.is_set():
                raise InterruptedError()
            reply = self.poll(block=True)
            if reply.get("event") == event:
                return reply
            if report and reply:
                report()

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass


def tracking_size(size, limit):
    """Even dimensions keep the image pyramid aligned."""
    scale = min(1.0, limit / max(size))
    return tuple(max(2, 2 * round(v * scale / 2)) for v in size)


def focal_from_fov(width, degrees):
    return width / (2 * math.tan(math.radians(degrees) / 2))


def read_gray(path, size):
    import cv2

    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unreadable frame {Path(path).name}")
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA) if image.shape[::-1] != size else image


def calibrate(frames, cancel, progress):
    """Estimate one pinhole focal length in training pixels with a short COLMAP reconstruction."""
    import cv2
    import pycolmap as pc

    width, height = image_size(frames[0])
    span = min(30, len(frames))
    starts = sorted({0, (len(frames) - span) // 2, len(frames) - span})
    for attempt, start in enumerate(starts, 1):
        progress(0.22, f"Estimating the lens from {span} images (attempt {attempt}/{len(starts)})")
        with tempfile.TemporaryDirectory(prefix="feedforward-lens-") as folder:
            root = Path(folder)
            images, database = root / "images", root / "database.db"
            images.mkdir()
            size = tracking_size((width, height), 1000)
            for i, path in enumerate(frames[start:start + span]):
                if cancel.is_set():
                    raise InterruptedError()
                cv2.imwrite(str(images / f"{i:04d}.png"), read_gray(path, size))
            pc.set_random_seed(0)
            # The export is a pinhole camera, so fit that model instead of radial distortion.
            pc.extract_features(database, images, camera_mode=pc.CameraMode.SINGLE,
                                camera_model="SIMPLE_PINHOLE", device=pc.Device.cpu)
            if cancel.is_set():
                raise InterruptedError()
            pc.match_exhaustive(database, device=pc.Device.cpu)
            if cancel.is_set():
                raise InterruptedError()
            maps = pc.incremental_mapping(database, images, root).values()
            best = max(maps, key=lambda m: m.num_reg_images(), default=None)
            if best is None or best.num_reg_images() < max(6, span // 2):
                continue
            [camera] = best.cameras.values()
            if camera.model != pc.CameraModelId.SIMPLE_PINHOLE:
                raise RuntimeError("COLMAP returned an unexpected lens model.")
            focal = camera.focal_length * width / size[0]
            if 0.3 < focal / max(width, height) < 4:
                return float(focal), dict(method="COLMAP", images=best.num_reg_images(),
                                          reprojection_px=float(best.compute_mean_reprojection_error()))
    raise RuntimeError("Could not estimate the lens from this clip. Enter the camera's horizontal field of view "
                       "under Model quality, or start with a section that moves sideways past textured objects.")


def sampled_indices(ids, native):
    """Map training images to decoded source frames using the extractor's identifiers."""
    result = []
    for identifier in ids:
        if match := FRAME_ID.search(identifier):
            result.append(int(match[1]))
        elif (match := SAMPLE_ID.search(identifier)) and native:
            result.append(round(int(match[1]) * native / float(match[2])))
        else:
            return None
    # The FPS filter can repeat a source frame. Two images cannot share one timestamp.
    return result if all(a < b for a, b in zip(result, result[1:])) else None


def video_frames(video, frames, ids, size, rate, notes):
    """Yield (seconds, training index or -1, grayscale image) in capture order."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        native = capture.get(cv2.CAP_PROP_FPS)
        native = native if math.isfinite(native) and native > 0 else None
        indices = sampled_indices(ids, native)
        ok, image = capture.read() if capture.isOpened() and indices else (False, None)
        full = image_size(frames[0])
        if not ok or (image.shape[1] > image.shape[0]) != (full[0] > full[1]):
            notes.append("The source video could not be followed at full rate. Only the training images were tracked.")
            yield from image_frames(frames, size)
            return
        wanted = {n: i for i, n in enumerate(indices)}
        native = native or 30.0
        number, due = 0, 0.0
        last = indices[-1]
        while ok and number <= last:
            seconds = number / native
            index = wanted.pop(number, -1)
            if index >= 0:
                yield seconds, index, read_gray(frames[index], size)
            elif seconds >= due - 1e-6:
                ok, image = capture.retrieve() if number else (True, image)
                if ok:
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    yield seconds, -1, cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            if seconds >= due - 1e-6:
                due += 1 / rate
            ok = capture.grab()
            number += 1
        # Container frame counts can disagree near the end of a clip.
        for offset, index in enumerate(sorted(wanted.values())):
            yield (number + offset) / native, index, read_gray(frames[index], size)
    finally:
        capture.release()


def image_frames(frames, size):
    for i, path in enumerate(frames):
        yield i / 30, i, read_gray(path, size)


def with_lead_in(source):
    """Play the opening backwards first. Tracking then starts before the first training image."""
    head = []
    source = iter(source)
    rest = None
    for item in source:
        if len(head) >= LEAD_FRAMES or item[0] > LEAD_SECONDS:
            rest = item
            break
        head.append(item)
    origin = head[-1][0] + 1 / 30
    for seconds, _, image in reversed(head[1:]):
        yield origin - seconds, -1, image
    for item in head:
        yield origin + item[0], item[1], item[2]
    if rest is not None:
        yield origin + rest[0], rest[1], rest[2]
    for seconds, index, image in source:
        yield origin + seconds, index, image


def select_views(reply, count):
    """Keep one continuous stretch. Monocular scale can change after tracking is lost."""
    segments = Counter(v["segment"] for v in reply["views"] if v["segment"] >= 0)
    if not segments:
        return []
    best = max(segments, key=lambda s: (segments[s], -s))
    views = sorted((v for v in reply["views"] if v["segment"] == best), key=lambda v: v["index"])
    if [v["index"] for v in views] != sorted({v["index"] for v in views}) or views[-1]["index"] >= count:
        raise RuntimeError("cuVSLAM returned inconsistent frame indices.")
    return views


def make_views(selected, frames, size, focal):
    # Each landmark seeds one point, from its last and most refined training view.
    newest = {}
    for position, view in enumerate(selected):
        for point in view["points"]:
            newest[point[0]] = position
    views = []
    for position, view in enumerate(selected):
        path = frames[view["index"]]
        full = image_size(path)
        grid = tracking_size(full, GRID)
        to_grid = resize(grid[0] / full[0], grid[1] / full[1])
        from_track = to_grid @ np.linalg.inv(resize(size[0] / full[0], size[1] / full[1]))
        K = np.array([[focal, 0, (full[0] - 1) / 2], [0, focal, (full[1] - 1) / 2], [0, 0, 1.0]])
        depth = np.zeros(grid[::-1], np.float32)
        points = np.array([p[1:] for p in view["points"] if newest[p[0]] == position], float).reshape(-1, 3)
        if len(points):
            x = np.floor(points[:, 0] * from_track[0, 0] + from_track[0, 2] + 0.5).astype(int)
            y = np.floor(points[:, 1] * from_track[1, 1] + from_track[1, 2] + 0.5).astype(int)
            inside = (x >= 0) & (y >= 0) & (x < grid[0]) & (y < grid[1])
            # Write far to near so the closest landmark wins a shared pixel.
            order = np.flatnonzero(inside)[np.argsort(-points[inside, 2])]
            depth[y[order], x[order]] = points[order, 2]
        pose = np.array(view["pose"], float)
        u, _, vt = np.linalg.svd(pose[:3, :3])
        pose[:3, :3] = u @ vt  # Remove float32 roundoff from chained poses.
        views.append(View(path, path.name, full, to_grid, pose, to_grid @ K, depth))
    return views


def reconstruct(frames, settings, cancel, progress):
    spec = MODELS["cuvslam"]
    full = image_size(frames[0])
    if any(image_size(p) != full for p in frames):
        raise ValueError("cuVSLAM needs images from one camera at one resolution and orientation.")
    if settings["hfov"]:
        focal, lens = focal_from_fov(full[0], settings["hfov"]), dict(method="Field of view")
    else:
        focal, lens = calibrate(frames, cancel, progress)
    fov = math.degrees(2 * math.atan(full[0] / (2 * focal)))
    lens.update(focal_px=focal, hfov_degrees=fov)
    size = tracking_size(full, settings["tracking_size"])
    to_track = resize(size[0] / full[0], size[1] / full[1])
    center = to_track @ [(full[0] - 1) / 2, (full[1] - 1) / 2, 1]
    notes = []
    if settings["input_is_images"]:
        source = image_frames(frames, size)
    else:
        video = settings["input_path"]
        video = Path(video[0] if isinstance(video, list) else video).expanduser()
        source = video_frames(video, frames, settings["_source_ids"], size, settings["tracking_fps"], notes)
    progress(0.32, f"Starting cuVSLAM. Horizontal field of view {fov:.1f} degrees.")
    session = Session(dict(
        size=size, focal=[focal * to_track[0, 0], focal * to_track[1, 1]], principal=center[:2].tolist(),
        loop_closure=settings["loop_closure"],
    ), cancel)
    try:
        session.wait("ready")
        done = 0

        def report():
            progress(0.34 + 0.44 * done / len(frames),
                     f"Tracking. {done}/{len(frames)} training images, {session.tracked} frames processed")

        previous = -1
        for number, (seconds, index, image) in enumerate(with_lead_in(source)):
            if cancel.is_set():
                raise InterruptedError()
            stamp = max(previous + 1, round(seconds * SECOND))
            previous = stamp
            session.write(FRAME.pack(stamp, index) + np.ascontiguousarray(image).tobytes())
            done += index >= 0
            while session.poll():
                pass
            if number % 15 == 0:
                report()
        session.write(FRAME.pack(-1, -1), flush=True)
        reply = session.wait("result", report)
    finally:
        session.close()
    selected = select_views(reply, len(frames))
    if len(selected) < spec.minimum:
        raise RuntimeError(f"cuVSLAM tracked only {len(selected)} of {len(frames)} training images. Use steady footage "
                           "with sideways motion and texture, or check the horizontal field of view.")
    if len(selected) < len(frames):
        notes.append(f"Left out {len(frames) - len(selected)} of {len(frames)} images without a reliable pose.")
    progress(0.80, f"cuVSLAM placed {len(selected)} of {len(frames)} images")
    return Result(make_views(selected, frames, size, focal), dict(
        cuvslam=reply["version"], lens=lens, tracking_size=list(size), frames_tracked=reply["frames"],
        tracking_segments=reply["segments"], loop_closures=reply["loop_closures"], notes=notes,
    ))
