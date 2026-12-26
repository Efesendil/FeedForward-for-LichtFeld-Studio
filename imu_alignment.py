# SPDX-FileCopyrightText: 2026 FeedForward contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Metric scale and gravity for a monocular trajectory from raw IMU samples.

cuVSLAM cannot fuse an IMU with one camera without depth. This aligns its finished
trajectory to preintegrated IMU motion instead, like the initialization step of
visual-inertial odometry. It never changes the shape of the trajectory.
"""

import numpy as np

GRAVITY = 9.81
WINDOW = 0.4  # Seconds. Long enough for visible motion, short enough for bias errors to stay small.
MAX_GAP = 0.1


def rotation(vector):
    angle = np.linalg.norm(vector)
    x, y, z = vector
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    if angle < 1e-8:
        return np.eye(3) + skew
    return np.eye(3) + np.sin(angle) / angle * skew + (1 - np.cos(angle)) / angle**2 * skew @ skew


def rotation_vector(R):
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    sine = np.linalg.norm(axis)
    return axis if sine < 1e-9 else axis / sine * np.arctan2(sine, (np.trace(R) - 1) / 2)


def preintegrate(imu, start, end, gyro_bias):
    """Relative rotation, position and velocity in the first IMU frame, with accelerometer bias Jacobians."""
    times = imu[:, 0]
    inside = times[(times > start) & (times < end)]
    grid = np.concatenate(([start], inside, [end]))
    values = np.column_stack([np.interp(grid, times, imu[:, k]) for k in range(1, 7)])
    R, alpha, beta = np.eye(3), np.zeros(3), np.zeros(3)
    alpha_bias, beta_bias = np.zeros((3, 3)), np.zeros((3, 3))
    for i, dt in enumerate(np.diff(grid)):
        gyro = (values[i, :3] + values[i + 1, :3]) / 2 - gyro_bias
        middle = R @ rotation(gyro * dt / 2)
        acceleration = middle @ ((values[i, 3:] + values[i + 1, 3:]) / 2)
        alpha += beta * dt + acceleration * dt**2 / 2
        beta += acceleration * dt
        alpha_bias += beta_bias * dt - middle * dt**2 / 2
        beta_bias -= middle * dt
        R = R @ rotation(gyro * dt)
    return R, alpha, beta, alpha_bias, beta_bias


def windows(times, imu):
    """Indices of poses that start and end each window. Windows with missing IMU data are skipped."""
    pairs, first = [], 0
    for i in range(1, len(times)):
        if times[i] - times[first] < WINDOW:
            continue
        a, b = times[first], times[i]
        samples = imu[(imu[:, 0] >= a - MAX_GAP) & (imu[:, 0] <= b + MAX_GAP), 0]
        covered = len(samples) > 1 and samples[0] <= a and samples[-1] >= b and np.diff(samples).max() < MAX_GAP
        if covered and b - a < 4 * WINDOW:
            pairs.append((first, i))
        first = i
    return pairs


def solve(system, target, weights, columns):
    from scipy.sparse.linalg import splu

    weighted = system.multiply(weights[:, None]).tocsc()
    normal = (weighted.T @ weighted).tocsc()
    factor = splu(normal)
    x = factor.solve(weighted.T @ (weights * target))
    residual = system @ x - target
    variance = float((weights**2 * residual**2).sum() / max(1, len(target) - columns))
    unit = np.zeros(columns)
    unit[-1] = 1
    return x, residual, float(np.sqrt(max(0.0, variance * factor.solve(unit)[-1])))


def align(times, poses, imu, camera_from_imu):
    """Return scale, gravity in world axes and diagnostics.

    times: seconds. poses: camera-to-world, unit-free translation. imu: rows of
    seconds, gyro xyz (rad/s), accelerometer xyz (m/s^2). Raises ValueError when
    the motion cannot determine the scale.
    """
    from scipy.sparse import coo_matrix

    times, poses, imu = np.asarray(times, float), np.asarray(poses, float), np.asarray(imu, float)
    pairs = windows(times, imu)
    if len(pairs) < 8:
        raise ValueError("too little continuous motion with IMU data")
    R_ci, t_ci = camera_from_imu[:3, :3], camera_from_imu[:3, 3]
    R_wc, p_wc = poses[:, :3, :3], poses[:, :3, 3]
    R_wi = R_wc @ R_ci

    gyro_bias = np.zeros(3)
    for _ in range(5):
        errors = [rotation_vector(preintegrate(imu, times[a], times[b], gyro_bias)[0].T @ R_wi[a].T @ R_wi[b])
                  / (times[b] - times[a]) for a, b in pairs]
        gyro_bias -= np.median(errors, axis=0)
    leftover = float(np.median(np.linalg.norm(np.array(errors) - np.median(errors, axis=0), axis=1)))
    if leftover > 0.1:
        raise ValueError("camera and IMU rotations disagree. Check T_BS, units and timestamps")

    # Unknowns: one velocity per used pose, accelerometer bias, gravity (3, then 2), scale.
    nodes = {n: i for i, n in enumerate(sorted({i for pair in pairs for i in pair}))}
    parts = [preintegrate(imu, times[a], times[b], gyro_bias) for a, b in pairs]

    def build(direction=None):
        basis = np.eye(3) if direction is None else np.linalg.svd(direction[None])[2][1:].T
        fixed = np.zeros(3) if direction is None else GRAVITY * direction
        g_col, size = 3 * len(nodes) + 3, basis.shape[1]
        columns = g_col + size + 1
        rows, cols, data, target = [], [], [], []

        def add(row, col, block):
            block = np.asarray(block, float).reshape(3, -1)
            for (i, j), value in np.ndenumerate(block):
                rows.append(row + i)
                cols.append(col + j)
                data.append(value)

        for k, ((a, b), (_, alpha, beta, alpha_bias, beta_bias)) in enumerate(zip(pairs, parts)):
            dt = times[b] - times[a]
            # Both equations are divided down to acceleration units.
            w, row = 2 / dt**2, 6 * k
            add(row, 3 * nodes[a], -np.eye(3) * dt * w)
            add(row, g_col, -0.5 * dt**2 * w * basis)
            add(row, g_col - 3, -R_wi[a] @ alpha_bias * w)
            add(row, columns - 1, (p_wc[b] - p_wc[a]) * w)
            target.extend(w * (R_wi[a] @ alpha - (R_wc[b] - R_wc[a]) @ t_ci + 0.5 * dt**2 * fixed))
            w, row = 1 / dt, row + 3
            add(row, 3 * nodes[b], np.eye(3) * w)
            add(row, 3 * nodes[a], -np.eye(3) * w)
            add(row, g_col, -dt * w * basis)
            add(row, g_col - 3, -R_wi[a] @ beta_bias * w)
            target.extend(w * (R_wi[a] @ beta + dt * fixed))
        add(6 * len(pairs), g_col - 3, np.eye(3) * 0.3)  # Weak prior: accelerometer bias is small.
        target.extend([0, 0, 0])
        system = coo_matrix((data, (rows, cols)), shape=(len(target), columns)).tocsr()
        target, weights = np.array(target), np.ones(len(target))
        for _ in range(5):
            x, residual, sigma = solve(system, target, weights, columns)
            spread = max(1e-6, 1.4826 * np.median(np.abs(residual)))
            weights = np.sqrt(np.minimum(1, 2 * spread / np.maximum(np.abs(residual), 1e-12)))
        return x, fixed + basis @ x[g_col:g_col + size], sigma, spread

    x, gravity, sigma, _ = build()
    free = float(np.linalg.norm(gravity))
    if not 0.85 * GRAVITY < free < 1.15 * GRAVITY:
        raise ValueError("measured gravity is inconsistent. Check accelerometer units and T_BS")
    for _ in range(4):
        x, gravity, sigma, spread = build(gravity / np.linalg.norm(gravity))
    scale = float(x[-1])
    if not np.isfinite(scale) or scale <= 0 or sigma > 0.1 * scale:
        raise ValueError("not enough acceleration to measure scale. Vary speed and direction while recording")
    return scale, gravity / np.linalg.norm(gravity) * GRAVITY, dict(
        scale=scale, scale_uncertainty=sigma / scale, gravity_before_constraint=free, windows=len(pairs),
        gyro_bias=gyro_bias.tolist(), residual_acceleration=float(spread),
    )
