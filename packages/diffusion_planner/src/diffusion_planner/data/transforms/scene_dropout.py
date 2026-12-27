"""Training-only dropout of the parts of a recorded scene that cannot matter to the ego."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..dimensions import MAX_NUM_NEIGHBORS
from .base import Frame, FrameLike

# Poses are sampled every 0.5 s (0.1 s steps).
SAMPLE_STEPS = 5
# Map polylines have points about every 2 m or closer, enough for distances to 1 m at this stride.
POINT_STRIDE = 3
WHITE_LIGHT_BITS = 1 << 4
# Moving less than this in 0.5 s is parked, waiting or tracking noise [m].
MIN_STEP = 0.5
# Behind the ego starts here, and its followers are within this much to the side [m].
BEHIND_DISTANCE = 3.0
FOLLOW_WIDTH = 8.0
# Half width of the ego lane [m]: a faster neighbor behind and beside it may overtake.
LANE_HALF_WIDTH = 2.0
NEIGHBOR_KEYS = ("neighbor_agents_past", "agent_shape", "agent_label")
LANE_KEYS = (
    "lanes",
    "lane_types",
    "lanes_speed_limit",
    "lane_traffic_light_past",
    "lane_traffic_light_future",
)
MAP_POLYLINE_KEYS = ("road_borders", "stop_lines", "intersection_area")
# A decoy is not placed closer than this to a kept neighbor, center to center [m].
DECOY_CLEARANCE = 5.0
Draw = Callable[[NDArray[np.float64]], NDArray[np.float64]]


@dataclass(frozen=True)
class RelevanceRange:
    """Elements up to `near_distance` from the corridor matter, those beyond `far_distance` do not, and in between the chance that an element counts as irrelevant grows linearly."""

    near_distance: float
    far_distance: float

    def __post_init__(self) -> None:
        if not 0 <= self.near_distance < self.far_distance:
            raise ValueError("near_distance must be in [0, far_distance)")

    def irrelevance(self, distance: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.interp(distance, [self.near_distance, self.far_distance], [0.0, 1.0])


class PlannerSceneDropout:
    """Take away what cannot matter to the ego, so that a scene cannot be recognized by it.

    Relevance is judged with the recorded futures against the corridor, the route ahead plus the
    recorded ego path: a neighbor whose recorded motion reaches the corridor is always kept, at
    any range (see `neighbor_corridor_distances`). Followers are neither: wherever a frame removes
    irrelevant neighbors, each follower goes with `follower_drop_probability`, at any distance.
    Each frame takes one mode:

    - clean (`clean_probability`): nothing changes, as at inference.
    - remove (`remove_probability`): every irrelevant neighbor is removed.
    - swap (`swap_probability`): they are removed and irrelevant neighbors of other recently
      loaded frames take their place. These say nothing about the label, so the planner has to
      learn to ignore such neighbors, and a neighbor being there does not mean that it matters.
    - thin (the rest): they are removed at a random rate, per neighbor or per region.

    Map elements away from the corridor are removed at a random rate per frame, all of them with
    `map_remove_probability`. Runs first, on the recorded labels. A frame without a route is left
    alone: there is no corridor that does not give away what the ego does.
    """

    def __init__(
        self,
        enabled: bool,
        neighbor_range: RelevanceRange,
        follower_drop_probability: float,
        clean_probability: float,
        remove_probability: float,
        swap_probability: float,
        donor_frames: int,
        extrapolation_seconds: float,
        map_range: RelevanceRange,
        map_clean_probability: float,
        map_remove_probability: float,
        region_probability: float,
        region_size: float,
        history_probability: float,
        history_neighbor_probability: float,
        min_history_steps: int,
    ) -> None:
        if clean_probability + remove_probability + swap_probability > 1:
            raise ValueError("the neighbor mode probabilities must sum to at most 1")
        if map_clean_probability + map_remove_probability > 1:
            raise ValueError("the map probabilities must sum to at most 1")
        self.enabled = enabled
        self.neighbor_range = neighbor_range
        self.follower_drop_probability = follower_drop_probability
        self.mode_edges = np.cumsum(
            [clean_probability, remove_probability, swap_probability]
        )
        self.extrapolation_seconds = extrapolation_seconds
        self.map_range = map_range
        self.map_clean_probability = map_clean_probability
        self.map_remove_probability = map_remove_probability
        self.region_probability = region_probability
        self.region_size = region_size
        self.history_probability = history_probability
        self.history_neighbor_probability = history_neighbor_probability
        self.min_history_steps = min_history_steps
        # Irrelevant neighbors of the frames this DataLoader worker loaded last.
        self._donors: deque[tuple[NDArray, ...]] = deque(maxlen=donor_frames)
        # Makes PlannerDataset read the recorded neighbor futures, which this transform removes.
        self.needs_neighbor_future = enabled

    def __call__(self, frame: FrameLike) -> Frame:
        output = dict(frame)
        if not self.enabled:
            return output
        future = output.pop("neighbor_agents_future")
        # The slots are read up to the last one with a future; those never seen so far are unused.
        used = len(future)
        while used and not output["neighbor_agents_past"][used - 1].any():
            used -= 1
        neighbors = (*(output[key][:used] for key in NEIGHBOR_KEYS), future[:used])
        route = output["route_waypoints"]
        route = route[(route[:, 2:4] != 0).any(axis=1), :2].astype(np.float64)
        if len(route):
            route = route[np.argmin((route**2).sum(axis=1)) :]
            ego = output["ego_agent_future"][SAMPLE_STEPS - 1 :: SAMPLE_STEPS, :2]
            path = np.concatenate((np.zeros((1, 2)), ego.astype(np.float64)))
            draw = self._region_draws()
            neighbors = self._replace_neighbors(neighbors, output, path, route, draw)
            self._drop_map(output, path, route, draw)
        output.update(zip(NEIGHBOR_KEYS, neighbors[:3], strict=True))
        self._shorten_histories(output)
        return output

    def _region_draws(self) -> Draw:
        """A function giving one uniform draw per `(N, 2)` position, shared within a cell or not."""
        if np.random.random() >= self.region_probability:
            return lambda position: np.random.random(len(position))
        # Cells of a randomly turned and shifted grid; the table wraps around far away.
        table = np.random.random((64, 64))
        angle = np.random.uniform(0, np.pi / 2)
        turn = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        shift = np.random.random(2)

        def draw(position: NDArray[np.float64]) -> NDArray[np.float64]:
            cell = np.floor(position @ turn / self.region_size + shift).astype(np.int64)
            return table[cell[:, 0] % 64, cell[:, 1] % 64]

        return draw

    def _irrelevance(
        self, neighbors, frame: Frame, path, route
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """The chance that each neighbor counts as irrelevant, and which are followers."""
        past, shape, _, future = neighbors
        ego_past = frame["ego_agent_past"]
        distance, follower = neighbor_corridor_distances(
            past,
            future,
            shape,
            path,
            route,
            float(np.hypot(*(ego_past[-1, :2] - ego_past[-1 - SAMPLE_STEPS, :2]))),
            float(frame["ego_shape"][2]) / 2,
            self.extrapolation_seconds,
            self.neighbor_range.far_distance,
        )
        irrelevance = self.neighbor_range.irrelevance(distance)
        return np.where(follower, self.follower_drop_probability, irrelevance), follower

    def _replace_neighbors(self, neighbors, frame: Frame, path, route, draw: Draw):
        """The neighbors `(past, shape, label, future)` after this frame's mode."""
        irrelevance, follower = self._irrelevance(neighbors, frame, path, route)
        donors = tuple(self._donors)
        clearly = (irrelevance == 1) & ~follower
        if clearly.any():
            self._donors.append(tuple(array[clearly] for array in neighbors))
        mode = np.searchsorted(self.mode_edges, np.random.random(), side="right")
        if mode == 0:
            return neighbors
        rate = np.random.random() if mode == 3 else 1.0
        draws = draw(neighbors[0][:, -1, :2].astype(np.float64))
        draws = np.where(follower, np.random.random(len(draws)), draws)
        kept = tuple(array[draws >= irrelevance * rate] for array in neighbors)
        if mode != 2 or not donors:
            return kept
        decoys = donors[np.random.randint(len(donors))]
        irrelevance, follower = self._irrelevance(decoys, frame, path, route)
        free = (irrelevance == 1) & ~follower
        if len(kept[0]):
            gap = decoys[0][:, None, -1, :2] - kept[0][None, :, -1, :2]
            free &= ((gap**2).sum(axis=-1) > DECOY_CLEARANCE**2).all(axis=1)
        room = MAX_NUM_NEIGHBORS - len(kept[0])
        chosen = np.flatnonzero(free)[: max(room, 0)]
        return tuple(
            np.concatenate((own, other[chosen]))
            for own, other in zip(kept, decoys, strict=True)
        )

    def _drop_map(self, output: Frame, path, route, draw: Draw) -> None:
        value = np.random.random()
        if value < self.map_clean_probability:
            return
        value -= self.map_clean_probability
        rate = 1.0 if value < self.map_remove_probability else np.random.random()
        corridor = np.concatenate((path, route)).astype(np.float32)

        def dropped(lines: NDArray[np.float32]) -> NDArray[np.bool_]:
            distance, center = _polyline_corridor_distances(lines, corridor)
            return draw(center) < self.map_range.irrelevance(distance) * rate

        lanes = output["lanes"]
        # Lanes with a traffic light tell what the crossing traffic does.
        white = np.ones(len(lanes), dtype=bool)
        for key in ("lane_traffic_light_past", "lane_traffic_light_future"):
            white &= (output[key] == WHITE_LIGHT_BITS).all(axis=1)
        keep = ~(dropped(lanes.reshape(len(lanes), 2 * lanes.shape[1], 2)) & white)
        for key in LANE_KEYS:
            output[key] = output[key][keep]
        for key in MAP_POLYLINE_KEYS:
            output[key] = output[key][~dropped(output[key])]

    def _shorten_histories(self, output: Frame) -> None:
        past = output["neighbor_agents_past"]
        if np.random.random() >= self.history_probability or not len(past):
            return
        steps = past.shape[1]
        length = np.random.randint(self.min_history_steps, steps + 1, len(past))
        length[np.random.random(len(past)) >= self.history_neighbor_probability] = steps
        hidden = np.arange(steps) < (steps - length)[:, None]
        shortened = np.where(hidden[..., None], np.zeros((), past.dtype), past)
        # Keep a neighbor whose only observations are older than its new length.
        seen = shortened.any(axis=(1, 2), keepdims=True)
        output["neighbor_agents_past"] = np.where(seen, shortened, past)


@njit(cache=True)
def _squared_distance(
    x: float, y: float, line: NDArray[np.float64], best: float
) -> float:
    """The smaller of `best` and the squared distance of a point to a polyline."""
    if len(line) == 1:
        return min(best, (x - line[0, 0]) ** 2 + (y - line[0, 1]) ** 2)
    for i in range(len(line) - 1):
        ax, ay = line[i]
        dx, dy = line[i + 1, 0] - ax, line[i + 1, 1] - ay
        length = dx * dx + dy * dy
        t = 0.0
        if length > 0:
            t = min(max(((x - ax) * dx + (y - ay) * dy) / length, 0.0), 1.0)
        best = min(best, (x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2)
    return best


@njit(cache=True)
def neighbor_corridor_distances(
    past: NDArray[np.float32],
    future: NDArray[np.float32],
    shape: NDArray[np.float32],
    path: NDArray[np.float64],
    route: NDArray[np.float64],
    ego_step: float,
    ego_half_width: float,
    extrapolation_seconds: float,
    follow_gap: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """`(N,)` gap between each neighbor, taken as a disc over its half length, and what the ego may sweep; infinite for a neighbor never observed.

    The gap is the smallest over the recorded future, a straight continuation after it, and a
    straight continuation from now on (what the neighbor would do if it did not react).

    The second array marks the followers: behind the ego now, and either heading its way in the
    strip along its lane or coming within `follow_gap` of the corridor later. A follower gets there just when the ego leaves, so its
    gap would tell what the ego does. Only one beside the ego lane that is faster than the ego
    (`ego_step`, metres per `SAMPLE_STEPS`) and about to catch up may overtake, and matters.
    """
    horizon = future.shape[1]
    distances = np.full(len(past), np.inf)
    followers = np.zeros(len(past), dtype=np.bool_)
    for i in range(len(past)):
        half = max(shape[i, 0], shape[i, 1]) / 2 + ego_half_width
        now, before = past[i, -1], past[i, -1 - SAMPLE_STEPS]
        seen = now.any()
        dx, dy = 0.0, 0.0  # metres per SAMPLE_STEPS
        if seen and before.any():
            dx, dy = now[0] - before[0], now[1] - before[1]
        moving = dx * dx + dy * dy > MIN_STEP * MIN_STEP
        behind = seen and now[0] < -BEHIND_DISTANCE
        if behind and now[2] > 0 and abs(now[1]) < FOLLOW_WIDTH:
            catches_up = now[0] + (dx - ego_step) * (horizon // SAMPLE_STEPS) > 0
            if moving and catches_up and abs(now[1]) > LANE_HALF_WIDTH:
                distances[i] = 0.0
            else:
                followers[i] = True
            continue
        best = np.inf
        if seen:
            best = _squared_distance(now[0], now[1], path, best)
            best = _squared_distance(now[0], now[1], route, best)
            if moving:
                for k in range(1, horizon // SAMPLE_STEPS + 1):
                    x, y = now[0] + k * dx, now[1] + k * dy
                    best = _squared_distance(x, y, route, best)
        last = 0
        for step in range(SAMPLE_STEPS, horizon + 1, SAMPLE_STEPS):
            pose = future[i, step - 1]
            if pose.any():
                last = step
                best = _squared_distance(pose[0], pose[1], path, best)
                best = _squared_distance(pose[0], pose[1], route, best)
        if last >= 2 * SAMPLE_STEPS and future[i, last - 1 - SAMPLE_STEPS].any():
            end, before = future[i, last - 1], future[i, last - 1 - SAMPLE_STEPS]
            dx, dy = end[0] - before[0], end[1] - before[1]
            if dx * dx + dy * dy > MIN_STEP * MIN_STEP:
                for k in range(1, int(extrapolation_seconds * 2) + 1):
                    x, y = end[0] + k * dx, end[1] + k * dy
                    best = _squared_distance(x, y, route, best)
        distances[i] = max(np.sqrt(best) - half, 0.0)
        followers[i] = behind and distances[i] < follow_gap
    return distances, followers


@njit(cache=True, fastmath=True)
def _polyline_corridor_distances(
    lines: NDArray[np.float32], corridor: NDArray[np.float32]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The `(N,)` distance to the `(C, 2)` corridor points and the `(N, 2)` mean point of `(N, P, 2)` polylines, taken at every `POINT_STRIDE`-th point and ignoring all-zero points; distance 0 for an empty polyline."""
    distances = np.zeros(len(lines))
    centers = np.zeros((len(lines), 2))
    for i in range(len(lines)):
        best, count = np.float32(np.inf), 0
        for j in range(0, lines.shape[1], POINT_STRIDE):
            x, y = lines[i, j]
            if x == 0 and y == 0:
                continue
            for k in range(len(corridor)):
                dx, dy = x - corridor[k, 0], y - corridor[k, 1]
                best = min(best, dx * dx + dy * dy)
            centers[i, 0] += x
            centers[i, 1] += y
            count += 1
        if count:
            distances[i] = np.sqrt(best)
            centers[i] /= count
    return distances, centers
