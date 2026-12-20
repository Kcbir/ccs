from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _frozen(values) -> np.ndarray:
    array = np.array(values, dtype=np.float64)
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class Problem:

    coords: np.ndarray = field(repr=False)
    dist: np.ndarray = field(repr=False)
    profits: np.ndarray = field(repr=False)
    weights: np.ndarray = field(repr=False)
    capacity: float
    v_max: float
    v_min: float
    v_drone: float
    rent: float
    endurance: float = math.inf
    drone_capacity: float | None = None
    node_ids: tuple[int, ...] | None = field(default=None, repr=False)

    def __post_init__(self):
        for name in ("coords", "dist", "profits", "weights"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))

    @property
    def n(self) -> int:
        return self.coords.shape[0] - 2

    @property
    def variant(self) -> str:
        items = bool(self.profits.any() or self.weights.any())
        return ("ttp" if items else "tsp") + ("_d" if self.v_drone > 0 else "")


def _closed(points, distances) -> tuple[np.ndarray, np.ndarray]:
    depot_first = np.asarray(points, dtype=np.float64)
    if depot_first.ndim != 2 or depot_first.shape[0] < 1 or depot_first.shape[1] != 2:
        raise ValueError("points must have shape (n + 1, 2) with the depot first")
    nodes = np.r_[np.arange(len(depot_first)), 0]
    coords = depot_first[nodes]
    if distances is None:
        return coords, np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
    matrix = np.asarray(distances, dtype=np.float64)
    if matrix.shape != (len(depot_first), len(depot_first)):
        raise ValueError("distances must have one row and column per point")
    return coords, matrix[np.ix_(nodes, nodes)]


def _per_node(values, n: int, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (n,):
        raise ValueError(f"{name} must have one entry per customer ({n})")
    return np.concatenate([[0.0], values, [0.0]])


def _positive_drone(speed: float) -> float:
    if speed <= 0:
        raise ValueError("a drone problem needs a positive drone speed")
    return speed


def tsp_problem(points, *, speed: float = 1.0, distances=None) -> Problem:
    coords, dist = _closed(points, distances)
    empty = np.zeros(len(coords))
    return Problem(coords, dist, empty, empty, 1.0, speed, speed, 0.0, 1.0, math.inf, 0.0)


def tspd_problem(
    points, *, truck_speed: float = 1.0, drone_speed: float = 2.0, endurance: float = math.inf, distances=None
) -> Problem:
    coords, dist = _closed(points, distances)
    empty = np.zeros(len(coords))
    return Problem(
        coords, dist, empty, empty, 1.0, truck_speed, truck_speed, _positive_drone(drone_speed), 1.0, endurance, 0.0
    )


def ttp_problem(
    points,
    *,
    profits,
    weights,
    capacity: float,
    max_speed: float = 1.0,
    min_speed: float = 0.1,
    rent: float = 1.0,
    distances=None,
) -> Problem:
    coords, dist = _closed(points, distances)
    n = len(coords) - 2
    return Problem(
        coords, dist, _per_node(profits, n, "profits"), _per_node(weights, n, "weights"),
        capacity, max_speed, min_speed, 0.0, rent,
    )


def ttpd_problem(
    points,
    *,
    profits,
    weights,
    capacity: float,
    max_speed: float = 1.0,
    min_speed: float = 0.1,
    drone_speed: float = 2.0,
    rent: float = 1.0,
    endurance: float = math.inf,
    drone_capacity: float | None = None,
    distances=None,
) -> Problem:
    coords, dist = _closed(points, distances)
    n = len(coords) - 2
    return Problem(
        coords, dist, _per_node(profits, n, "profits"), _per_node(weights, n, "weights"),
        capacity, max_speed, min_speed, _positive_drone(drone_speed), rent, endurance, drone_capacity,
    )


@dataclass(frozen=True)
class Solution:

    truck: tuple[int, ...]
    sorties: tuple[tuple[int, int, int], ...]
    packing: tuple[int, ...]

    def __post_init__(self):
        sorties = tuple(tuple(int(node) for node in sortie) for sortie in self.sorties)
        if any(len(sortie) != 3 for sortie in sorties):
            raise ValueError("Each sortie must have three nodes")
        object.__setattr__(self, "truck", tuple(int(node) for node in self.truck))
        object.__setattr__(self, "sorties", sorties)
        object.__setattr__(self, "packing", tuple(int(bit) for bit in self.packing))

    @property
    def route(self) -> tuple[int, ...]:
        return (0, *self.truck, len(self.packing) - 1)


@dataclass(frozen=True)
class Evaluation:

    objective: float
    makespan: float
    profit: float
    load: np.ndarray = field(repr=False)
    arrival: np.ndarray = field(repr=False)
    departure: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class Result:

    solution: Solution
    objective: float
    makespan: float
    profit: float
    initial_objective: float
    seconds: float
    compile_seconds: float
    time_to_best: float
    escapes: int
    descent_passes: int
    initializer: str
    seed: int
    trace: list[tuple[float, float]] = field(repr=False)
    stats: dict[str, Any] = field(repr=False)


@dataclass(frozen=True)
class Plan:

    kind: str
    route: list[int]
    flights: list[tuple[int, int, int]]
    items: list[int]
    objective: float
    time: float
    profit: float
    seconds: float
    result: Result = field(repr=False)
    problem: Problem = field(repr=False)

    def __str__(self) -> str:
        return (
            f"{self.kind} plan: time {self.time:.2f}, profit {self.profit:.2f}, {len(self.flights)} drone flights, "
            f"{len(self.items)} items, solved in {self.seconds:.1f}s"
        )
