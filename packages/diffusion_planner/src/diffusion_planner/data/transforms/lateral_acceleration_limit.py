"""Slow the recorded ego motion where it exceeds a lateral acceleration limit, keeping
its path and the current pose."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..constant import (
    LATERAL_ACCELERATION_LIMIT_KEY,
)
from ..dimensions import EGO_VELOCITY_INDEX, EGO_YAW_RATE_INDEX
from .base import Frame, FrameLike

# A valid ego pose has a unit heading vector; a padded row is all zero.
_MIN_HEADING_NORM = 0.5


class PlannerLateralAccelerationLimit:
    """Retime the ego history and future along their recorded path so that
    v^2 |kappa| stays under the lateral acceleration limit.

    The history and the future are one recorded path through the current pose. The
    current pose stays where it is and only the speed changes, the current speed
    included: the ego moves along the same polyline more slowly. Each 0.1 s interval
    gets a new speed, at most its recorded speed:

    1. the speed limit sqrt(a_lat_max / |kappa|) from the path curvature, measured
       as the heading change over ``curvature_window_m`` of path;
    2. a backward pass so that the speed drops before a slow part no faster than
       the recorded deceleration at the same place, and a forward pass so that it
       comes back no faster than the recorded acceleration. The ego never brakes or
       accelerates harder than the driver did: the speed lost to the limit (in v^2)
       is carried along the path until the recorded speed itself comes down to the
       new one. Before a curve the ego may therefore be slower over a long stretch,
       the current speed included.

    An interval then lasts 0.1 s times recorded speed / new speed. The sequence is
    resampled every 0.1 s on this stretched time axis, which keeps t = 0 at the
    current pose. Stretching only shortens the distance covered, so the new history
    is the recorded path's last part and the new future its first part. A
    stationary interval keeps its 0.1 s, so a stop keeps its duration. Speed and yaw
    rate scale with the slowdown; the steering angle, a function of the path, is
    interpolated, so the current steering angle is unchanged.

    The limit is drawn per frame, uniformly from [min_lateral_acceleration,
    max_lateral_acceleration], and stored as the model input
    ``lateral_acceleration_limit`` `(1,)`: the model learns to drive under the limit it
    is given. A frame that cannot be retimed (padded history, missing future) gets
    max_lateral_acceleration, the loosest limit of the range: its labels stay as
    recorded.
    """

    def __init__(
        self,
        min_lateral_acceleration: float = 0.5,
        max_lateral_acceleration: float = 2.0,
        curvature_window_m: float = 2.0,
        time_step_s: float = 0.1,
        moving_speed_threshold: float = 0.05,
    ) -> None:
        if not 0.0 < min_lateral_acceleration <= max_lateral_acceleration:
            raise ValueError(
                "require 0 < min_lateral_acceleration <= max_lateral_acceleration"
            )
        if curvature_window_m <= 0.0:
            raise ValueError("curvature_window_m must be positive")
        if time_step_s <= 0.0:
            raise ValueError("time_step_s must be positive")
        self.min_lateral_acceleration = min_lateral_acceleration
        self.max_lateral_acceleration = max_lateral_acceleration
        self.curvature_window_m = curvature_window_m
        self.dt = time_step_s
        self.moving_speed_threshold = moving_speed_threshold

    def __call__(self, input_data: FrameLike) -> Frame:
        output = dict(input_data)
        output[LATERAL_ACCELERATION_LIMIT_KEY] = np.array(
            [self.max_lateral_acceleration], dtype=np.float32
        )
        past = input_data.get("ego_agent_past")
        future = input_data.get("ego_agent_future")
        if past is None or future is None or len(past) == 0 or len(future) < 2:
            return output
        if np.any(np.linalg.norm(past[:, 2:4], axis=-1) < _MIN_HEADING_NORM):
            return output
        limit = float(
            np.random.uniform(
                self.min_lateral_acceleration, self.max_lateral_acceleration
            )
        )
        output[LATERAL_ACCELERATION_LIMIT_KEY] = np.array([limit], dtype=np.float32)
        limited = self.limit_sequence(past, future, limit)
        if limited is not None:
            output["ego_agent_past"], output["ego_agent_future"] = limited
        return output

    def limit_sequence(
        self,
        past: NDArray[Any],
        future: NDArray[Any],
        max_lateral_acceleration: float,
    ) -> tuple[NDArray[Any], NDArray[Any]] | None:
        """The retimed history and future, or None when the recorded motion is
        within the limit or the history has padded rows."""
        if np.any(np.linalg.norm(past[:, 2:4], axis=-1) < _MIN_HEADING_NORM):
            return None
        points = np.concatenate((past, future), axis=0).astype(np.float64)
        changed, limited = _limit_sequence(
            points,
            len(past) - 1,
            self.dt,
            max_lateral_acceleration,
            self.curvature_window_m,
            self.moving_speed_threshold,
            EGO_VELOCITY_INDEX,
            EGO_YAW_RATE_INDEX,
        )
        if not changed:
            return None
        return (
            limited[: len(past)].astype(past.dtype),
            limited[len(past) :].astype(future.dtype),
        )


@njit(cache=True)
def _limit_sequence(
    points: NDArray[Any],
    current_index: int,
    dt: float,
    max_lateral_acceleration: float,
    curvature_window_m: float,
    moving_speed_threshold: float,
    velocity_index: int,
    yaw_rate_index: int,
) -> tuple[bool, NDArray[Any]]:
    """Retime ``points`` (history, then future) around ``points[current_index]``.

    Returns (changed, points); the points are meaningful only when changed.
    """
    num_points, dim = points.shape
    num_intervals = num_points - 1
    limited = np.empty((num_points, dim))

    # Path length, unwrapped heading and recorded speed of each interval.
    s = np.zeros(num_points)
    yaw = np.empty(num_points)
    ds = np.empty(num_intervals)
    speed = np.empty(num_intervals)
    moving = np.zeros(num_intervals, dtype=np.bool_)
    yaw[0] = math.atan2(points[0, 3], points[0, 2])
    for i in range(num_intervals):
        ds[i] = math.hypot(
            points[i + 1, 0] - points[i, 0], points[i + 1, 1] - points[i, 1]
        )
        s[i + 1] = s[i] + ds[i]
        speed[i] = ds[i] / dt
        moving[i] = speed[i] > moving_speed_threshold
        heading = math.atan2(points[i + 1, 3], points[i + 1, 2])
        delta = heading - yaw[i]
        delta -= 2.0 * math.pi * math.floor((delta + math.pi) / (2.0 * math.pi))
        yaw[i + 1] = yaw[i] + delta

    # Strictly increasing path coordinate for interpolation; a stop adds no length.
    s_key = np.empty(num_points)
    for i in range(num_points):
        s_key[i] = s[i] + 1e-9 * i
    half = 0.5 * curvature_window_m
    target = speed.copy()
    changed = False
    for i in range(num_intervals):
        if not moving[i]:
            continue
        mid = 0.5 * (s[i] + s[i + 1])
        lo = min(max(mid - half, 0.0), s[num_points - 1])
        hi = min(max(mid + half, 0.0), s[num_points - 1])
        span = max(hi - lo, 1e-3)
        curvature = abs(np.interp(hi, s_key, yaw) - np.interp(lo, s_key, yaw)) / span
        limit = math.sqrt(max_lateral_acceleration / max(curvature, 1e-6))
        if limit < speed[i] - 1e-6:
            target[i] = limit
            changed = True
    if not changed:
        return False, limited

    # Backward pass: slow down no faster than the recorded deceleration.
    for i in range(num_intervals - 2, -1, -1):
        if not moving[i]:
            continue
        loss = max(speed[i] ** 2 - speed[i + 1] ** 2, 0.0)
        target[i] = min(target[i], math.sqrt(target[i + 1] ** 2 + loss))
    # Forward pass: regain speed no faster than the recorded acceleration.
    for i in range(1, num_intervals):
        if not moving[i]:
            continue
        gain = max(speed[i] ** 2 - speed[i - 1] ** 2, 0.0)
        target[i] = min(target[i], math.sqrt(target[i - 1] ** 2 + gain))

    # Stretch each interval by its slowdown, with t = 0 at the current pose.
    ratio = np.ones(num_intervals)
    for i in range(num_intervals):
        if moving[i]:
            ratio[i] = min(max(target[i] / speed[i], 1e-3), 1.0)
    times = np.zeros(num_points)
    for i in range(current_index, num_intervals):
        times[i + 1] = times[i] + dt / ratio[i]
    for i in range(current_index - 1, -1, -1):
        times[i] = times[i + 1] - dt / ratio[i]

    # Resample every dt; a sample in (times[j], times[j + 1]] belongs to interval j.
    interval = 0
    for k in range(num_points):
        t = dt * (k - current_index)
        while interval < num_intervals - 1 and times[interval + 1] < t:
            interval += 1
        w = (t - times[interval]) / (times[interval + 1] - times[interval])
        w = min(max(w, 0.0), 1.0)
        for c in range(dim):
            limited[k, c] = (1.0 - w) * points[interval, c] + w * points[
                interval + 1, c
            ]
        sample_yaw = (1.0 - w) * yaw[interval] + w * yaw[interval + 1]
        limited[k, 2] = math.cos(sample_yaw)
        limited[k, 3] = math.sin(sample_yaw)
        limited[k, velocity_index] *= ratio[interval]
        limited[k, yaw_rate_index] *= ratio[interval]
    # The current pose stays exactly where it was.
    for c in range(4):
        limited[current_index, c] = points[current_index, c]
    return True, limited
