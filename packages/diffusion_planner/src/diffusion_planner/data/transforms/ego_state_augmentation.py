"""Random ego-state augmentation: ego pose offset and ego velocity and steering history noise."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any

import numpy as np

from ..dimensions import EGO_STEERING_INDEX, EGO_VELOCITY_INDEX, EGO_YAW_RATE_INDEX
from .base import Frame, FrameLike
from .pose_augmentation import (
    EGO_STATE_AUGMENTATION_APPLIED_KEY,
    apply_pose_augmentation,
    is_point_in_intersection,
    not_applied,
)


class PoseAugmentationCase(Enum):
    """Pose-noise profile selected for one planner frame."""

    NORMAL = "normal_case"
    STOPPED_IN_INTERSECTION = "stopped_in_intersection"


class PlannerEgoStateAugmentation:
    """Move the ego pose, recenter the scene, then perturb the ego velocity and
    steering histories.

    Each case (normal / stopped in an intersection) has its own pose, speed and
    steering settings. The case is selected once from the input frame.

    A pose offset range or the steering offset range is either a plain
    ``[low, high]`` or a pair ``{straight: [low, high], curve: [low, high]}``.
    A pair is interpolated linearly by the curve severity of the frame
    (0 straight, 1 sharp curve), computed once from the recorded current state with the
    case's ``curvature`` settings: see ``curve_severity``.

    The future is not refined here. Only a pose offset marks the frame for the
    refinement transform that runs afterwards, which reconnects the future from
    the moved pose with the recorded speed and steering. The speed and steering
    noise only perturbs the input history: the future stays the recorded one.
    """

    def __init__(
        self,
        normal_case: Mapping[str, Any],
        stopped_in_intersection: Mapping[str, Any],
    ) -> None:
        self.normal_case = dict(normal_case)
        self.stopped_in_intersection = dict(stopped_in_intersection)
        self._case_configs = {
            PoseAugmentationCase.NORMAL: self.normal_case,
            PoseAugmentationCase.STOPPED_IN_INTERSECTION: self.stopped_in_intersection,
        }
        for case_config in self._case_configs.values():
            ranges = [case_config["pose"][key] for key in _POSE_RANGE_KEYS]
            ranges.append(case_config["steering"]["offset_range"])
            uses_curve_ranges = any(isinstance(value, Mapping) for value in ranges)
            if uses_curve_ranges and "curvature" not in case_config:
                raise ValueError(
                    "offset ranges with straight/curve values need the case's curvature"
                )

    def __call__(self, input_data: FrameLike) -> Frame:
        case_config = self._case_configs[self._select_case(input_data)]
        # From the recorded current state, before the speed noise scales it.
        curvature_config = case_config.get("curvature")
        severity = (
            curve_severity(input_data, curvature_config)
            if curvature_config is not None
            else 0.0
        )
        output = self._augment_pose(input_data, case_config["pose"], severity)
        output = self._augment_speed(output, case_config["speed"])
        return self._augment_steering(output, case_config["steering"], severity)

    def _augment_pose(
        self, input_data: FrameLike, pose_config: Mapping[str, Any], severity: float
    ) -> Frame:
        """Apply a pose offset and record whether it was applied."""
        if np.random.random() >= float(pose_config["probability"]):
            return not_applied(input_data)
        longitudinal_offset, lateral_offset, yaw_offset = (
            self._sample(_interpolate_range(pose_config[key], severity))
            for key in _POSE_RANGE_KEYS
        )
        output, _ = apply_pose_augmentation(
            input_data, longitudinal_offset, lateral_offset, yaw_offset
        )
        output[EGO_STATE_AUGMENTATION_APPLIED_KEY] = np.asarray(True)
        return output

    def _augment_speed(
        self, input_data: FrameLike, speed_config: Mapping[str, Any]
    ) -> Frame:
        """Randomly scale only the ego velocity history; the future keeps the
        recorded speeds. A stopped ego that stays stopped (current speed 0 before
        and after) is left as it is."""
        output = dict(input_data)
        if np.random.random() >= float(speed_config["probability"]):
            return output
        past = input_data["ego_agent_past"].copy()
        scale = self._sample(tuple(speed_config["scale_range"]))
        past[..., EGO_VELOCITY_INDEX] = np.maximum(
            scale * past[..., EGO_VELOCITY_INDEX], 0.0
        )
        if (
            input_data["ego_agent_past"][-1, EGO_VELOCITY_INDEX] == 0.0
            and past[-1, EGO_VELOCITY_INDEX] == 0.0
        ):
            return output
        output["ego_agent_past"] = past
        return output

    def _augment_steering(
        self,
        input_data: FrameLike,
        steering_config: Mapping[str, Any],
        severity: float,
    ) -> Frame:
        """Offset only the ego steering history; the future keeps the recorded
        steering angles."""
        output = dict(input_data)
        if np.random.random() >= float(steering_config["probability"]):
            return output
        past = input_data["ego_agent_past"].copy()
        past[..., EGO_STEERING_INDEX] += self._sample(
            _interpolate_range(steering_config["offset_range"], severity)
        )
        output["ego_agent_past"] = past
        return output

    def _select_case(self, input_data: FrameLike) -> PoseAugmentationCase:
        current_state = input_data["ego_agent_past"][-1]
        is_stopped = current_state[EGO_VELOCITY_INDEX] <= float(
            self.stopped_in_intersection["stopped_speed_threshold"]
        )
        if is_stopped and is_point_in_intersection(input_data, current_state[:2]):
            return PoseAugmentationCase.STOPPED_IN_INTERSECTION
        return PoseAugmentationCase.NORMAL

    @staticmethod
    def _sample(value_range: tuple[float, float]) -> float:
        if value_range[0] == value_range[1]:
            return float(value_range[0])
        return float(np.random.uniform(*value_range))


_POSE_RANGE_KEYS = (
    "longitudinal_offset_range",
    "lateral_offset_range",
    "yaw_offset_range",
)


def _interpolate_range(value: Any, severity: float) -> tuple[float, float]:
    """A plain range as it is, or a straight/curve pair interpolated by severity."""
    if not isinstance(value, Mapping):
        return (float(value[0]), float(value[1]))
    straight = np.asarray(value["straight"], dtype=np.float64)
    curve = np.asarray(value["curve"], dtype=np.float64)
    low, high = straight + (curve - straight) * severity
    return (float(low), float(high))


def curve_severity(input_data: FrameLike, curvature_config: Mapping[str, Any]) -> float:
    """How strongly the ego is turning now, in [0, 1].

    The path curvature is the current yaw rate over the speed, taken as 0 at or
    below ``min_speed_mps``. It is divided by ``reference_curvature`` and
    clipped to [0, 1].
    """
    current_state = input_data["ego_agent_past"][-1]
    speed = float(current_state[EGO_VELOCITY_INDEX])
    if speed <= float(curvature_config["min_speed_mps"]):
        return 0.0
    curvature = abs(float(current_state[EGO_YAW_RATE_INDEX])) / speed
    return float(
        np.clip(curvature / float(curvature_config["reference_curvature"]), 0.0, 1.0)
    )
