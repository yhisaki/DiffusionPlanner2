"""Drop neighbor agents with a probability that depends on how close they come to the ego."""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .base import Frame, FrameLike

# Distances are checked every 1 s (10 steps of 0.1 s), from now to the end of the future.
SAMPLE_INTERVAL_STEPS = 10

NEIGHBOR_SLOT_KEYS = (
    "neighbor_agents_past",
    "agent_shape",
    "agent_label",
    "neighbor_agents_future",
)


class PlannerNeighborDropAugmentation:
    """Remove neighbors that do not interact with the ego, so the planner learns not to rely on them.

    With ``probability`` per frame, each valid neighbor is dropped independently. Its drop
    probability depends on the minimum distance between the ego and neighbor bounding boxes, taken
    at the same time every 1 s from now over the future horizon, where the neighbor is observed:
    ``min_drop_probability`` up to ``near_distance``, ``max_drop_probability`` from
    ``far_distance``, linear in between. A neighbor never observed together with the ego gets
    ``max_drop_probability``. Dropped slots are removed from every neighbor tensor and the
    remaining neighbors keep their order.

    Runs on the recorded labels, before any ego augmentation changes the ego future.
    """

    def __init__(
        self,
        probability: float = 0.5,
        near_distance: float = 5.0,
        far_distance: float = 30.0,
        min_drop_probability: float = 0.0,
        max_drop_probability: float = 0.5,
    ) -> None:
        if far_distance <= near_distance:
            raise ValueError("far_distance must be greater than near_distance")
        self.probability = probability
        self.near_distance = near_distance
        self.far_distance = far_distance
        self.min_drop_probability = min_drop_probability
        self.max_drop_probability = max_drop_probability

    def __call__(self, input_data: FrameLike) -> Frame:
        if np.random.random() >= self.probability:
            return dict(input_data)
        drop_probability = self.drop_probabilities(input_data)
        if drop_probability is None:
            return dict(input_data)
        drop = np.random.random(len(drop_probability)) < drop_probability
        if not drop.any():
            return dict(input_data)
        return remove_neighbors(input_data, ~drop)

    def drop_probabilities(self, frame: FrameLike) -> NDArray[np.float64] | None:
        """`(N,)` drop probability of each neighbor slot (0 for empty slots), or None when the frame lacks the tensors."""
        distances = neighbor_ego_distances(frame)
        if distances is None:
            return None
        min_distance = distances[0].min(axis=1)
        ratio = np.clip(
            (min_distance - self.near_distance)
            / (self.far_distance - self.near_distance),
            0.0,
            1.0,
        )
        drop_probability = self.min_drop_probability + ratio * (
            self.max_drop_probability - self.min_drop_probability
        )
        valid = np.any(frame["neighbor_agents_past"] != 0, axis=(1, 2))
        return np.where(valid, drop_probability, 0.0)


def neighbor_ego_distances(
    frame: FrameLike,
) -> tuple[NDArray[np.float64], NDArray[np.int64]] | None:
    """Ego-to-neighbor bounding-box distance every `SAMPLE_INTERVAL_STEPS` steps.

    Returns `(N, K)` distances and the `(K,)` sampled steps, indices into the current step
    followed by the future steps (0 is now, 10 is 1 s ahead). Boxes that overlap are 0 apart;
    steps where the neighbor is unobserved (all-zero pose) are infinity. None when the frame
    lacks the neighbor or ego tensors.
    """
    poses = _sampled_poses(frame)
    if poses is None:
        return None
    ego, neighbor, steps = poses
    distance = _sampled_distances(
        ego,
        neighbor,
        np.asarray(frame["ego_shape"][:3], np.float64),
        np.asarray(frame["agent_shape"][: len(neighbor)], np.float64),
    )
    return distance, steps


def sampled_boxes(
    frame: FrameLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]] | None:
    """Ego `(K, 4, 2)` and neighbor `(N, K, 4, 2)` box corners at the sampled steps, and the
    `(K,)` steps (see `neighbor_ego_distances`): the boxes it measures, for visualization."""
    poses = _sampled_poses(frame)
    if poses is None:
        return None
    ego, neighbor, steps = poses
    base_link_to_front, ego_length, ego_width = (
        float(v) for v in frame["ego_shape"][:3]
    )
    ego_heading = _unit(ego[:, 2:4])
    ego_center = ego[:, :2] + (base_link_to_front - ego_length / 2) * ego_heading
    shapes = np.asarray(frame["agent_shape"][: len(neighbor)], np.float64)
    return (
        box_corners(ego_center, ego_heading, ego_length, ego_width),
        box_corners(
            neighbor[..., :2],
            _unit(neighbor[..., 2:4]),
            shapes[:, None, 1],
            shapes[:, None, 0],
        ),
        steps,
    )


def _sampled_poses(
    frame: FrameLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]] | None:
    """Ego `(K, 4)` and neighbor `(N, K, 4)` poses at the sampled steps, and the `(K,)` steps."""
    keys = (
        "neighbor_agents_past",
        "neighbor_agents_future",
        "ego_agent_past",
        "ego_agent_future",
        "ego_shape",
        "agent_shape",
    )
    if any(key not in frame for key in keys):
        return None
    past = frame["neighbor_agents_past"]
    future = frame["neighbor_agents_future"][: len(past)]
    ego_future = frame["ego_agent_future"]
    steps = np.arange(0, len(ego_future) + 1, SAMPLE_INTERVAL_STEPS)
    ego = np.empty((len(steps), 4))
    ego[0] = frame["ego_agent_past"][-1, :4]
    ego[1:] = ego_future[steps[1:] - 1, :4]
    neighbor = np.empty((len(past), len(steps), 4))
    neighbor[:, 0] = past[:, -1, :4]
    neighbor[:, 1:] = future[:, steps[1:] - 1, :4]
    return ego, neighbor, steps


def box_corners(
    center: NDArray[np.float64],
    heading: NDArray[np.float64],
    length: NDArray[np.float64] | float,
    width: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """`(..., 4, 2)` corners of boxes with `(..., 2)` centers and unit headings, in the order
    `_fill_corners` uses."""
    half_length = np.asarray(length)[..., None] / 2 * heading
    half_width = (
        np.asarray(width)[..., None]
        / 2
        * np.stack((-heading[..., 1], heading[..., 0]), axis=-1)
    )
    return np.stack(
        (
            center + half_length + half_width,
            center - half_length + half_width,
            center - half_length - half_width,
            center + half_length - half_width,
        ),
        axis=-2,
    )


@njit(cache=True)
def _sampled_distances(
    ego: NDArray[np.float64],
    neighbor: NDArray[np.float64],
    ego_shape: NDArray[np.float64],
    agent_shape: NDArray[np.float64],
) -> NDArray[np.float64]:
    """`(N, K)` box distance between the `(K, 4)` ego poses (base_link; ego_shape is
    base_link_to_front, length, width) and the `(N, K, 4)` neighbor poses (box centers;
    agent_shape is width, length) at the same sample; infinity where a neighbor pose is all zero."""
    num_neighbors, num_samples = neighbor.shape[0], neighbor.shape[1]
    base_link_to_front, ego_length, ego_width = ego_shape[0], ego_shape[1], ego_shape[2]
    ego_box = np.empty((num_samples, 4, 2))
    for k in range(num_samples):
        cos, sin = _unit_heading(ego[k, 2], ego[k, 3])
        offset = base_link_to_front - ego_length / 2
        _fill_corners(
            ego[k, 0] + offset * cos,
            ego[k, 1] + offset * sin,
            cos,
            sin,
            ego_length,
            ego_width,
            ego_box[k],
        )
    neighbor_box = np.empty((4, 2))
    distance = np.full((num_neighbors, num_samples), np.inf)
    for i in range(num_neighbors):
        for k in range(num_samples):
            pose = neighbor[i, k]
            if pose[0] == 0 and pose[1] == 0 and pose[2] == 0 and pose[3] == 0:
                continue
            cos, sin = _unit_heading(pose[2], pose[3])
            _fill_corners(
                pose[0],
                pose[1],
                cos,
                sin,
                agent_shape[i, 1],
                agent_shape[i, 0],
                neighbor_box,
            )
            distance[i, k] = box_distance(ego_box[k], neighbor_box)
    return distance


@njit(cache=True)
def _unit_heading(cos: float, sin: float) -> tuple[float, float]:
    norm = max(np.sqrt(cos * cos + sin * sin), 1e-6)
    return cos / norm, sin / norm


@njit(cache=True)
def _fill_corners(
    x: float,
    y: float,
    cos: float,
    sin: float,
    length: float,
    width: float,
    out: NDArray[np.float64],
) -> None:
    """Write the `(4, 2)` corners of a box into `out`, in the order of `box_corners`."""
    length_x, length_y = length / 2 * cos, length / 2 * sin
    width_x, width_y = -width / 2 * sin, width / 2 * cos
    out[0, 0], out[0, 1] = x + length_x + width_x, y + length_y + width_y
    out[1, 0], out[1, 1] = x - length_x + width_x, y - length_y + width_y
    out[2, 0], out[2, 1] = x - length_x - width_x, y - length_y - width_y
    out[3, 0], out[3, 1] = x + length_x - width_x, y + length_y - width_y


@njit(cache=True)
def box_distance(box_a: NDArray[np.float64], box_b: NDArray[np.float64]) -> float:
    """Distance between two `(4, 2)` boxes, 0 when they overlap."""
    if not _separated(box_a, box_b):
        return 0.0
    return min(_vertex_edge_distance(box_a, box_b), _vertex_edge_distance(box_b, box_a))


@njit(cache=True)
def _separated(box_a: NDArray[np.float64], box_b: NDArray[np.float64]) -> bool:
    """Whether an edge direction of either box separates the two (separating axis test)."""
    return _separated_along_edges(box_a, box_a, box_b) or _separated_along_edges(
        box_b, box_a, box_b
    )


@njit(cache=True)
def _separated_along_edges(
    edge_box: NDArray[np.float64],
    box_a: NDArray[np.float64],
    box_b: NDArray[np.float64],
) -> bool:
    """Whether one of the two edge directions of `edge_box` separates `box_a` and `box_b`."""
    for e in range(2):
        axis_x = edge_box[e + 1, 0] - edge_box[e, 0]
        axis_y = edge_box[e + 1, 1] - edge_box[e, 1]
        min_a = min_b = np.inf
        max_a = max_b = -np.inf
        for c in range(4):
            projection_a = box_a[c, 0] * axis_x + box_a[c, 1] * axis_y
            projection_b = box_b[c, 0] * axis_x + box_b[c, 1] * axis_y
            min_a = min(min_a, projection_a)
            max_a = max(max_a, projection_a)
            min_b = min(min_b, projection_b)
            max_b = max(max_b, projection_b)
        if max_a < min_b or max_b < min_a:
            return True
    return False


@njit(cache=True)
def _vertex_edge_distance(
    points: NDArray[np.float64], box: NDArray[np.float64]
) -> float:
    """Minimum distance from the 4 points to the edges of the `(4, 2)` box."""
    best = np.inf
    for e in range(4):
        start_x, start_y = box[e, 0], box[e, 1]
        edge_x = box[(e + 1) % 4, 0] - start_x
        edge_y = box[(e + 1) % 4, 1] - start_y
        length_squared = max(edge_x * edge_x + edge_y * edge_y, 1e-12)
        for p in range(4):
            offset_x = points[p, 0] - start_x
            offset_y = points[p, 1] - start_y
            t = (offset_x * edge_x + offset_y * edge_y) / length_squared
            t = min(max(t, 0.0), 1.0)
            dx = offset_x - t * edge_x
            dy = offset_y - t * edge_y
            best = min(best, np.sqrt(dx * dx + dy * dy))
    return best


def _unit(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-6)


def remove_neighbors(frame: FrameLike, keep: NDArray[np.bool_]) -> Frame:
    """`frame` with only the neighbor slots in `keep`, in their order."""
    output = dict(frame)
    for key in NEIGHBOR_SLOT_KEYS:
        if key in frame:
            output[key] = np.ascontiguousarray(frame[key][: len(keep)][keep])
    return output
