from __future__ import annotations

import dataclasses
import math
import operator
import os
import shutil
import warnings

import numpy as np

from . import _julia
from ._model import Evaluation, Plan, Problem, Result, Solution, tsp_problem, tspd_problem, ttp_problem, ttpd_problem

__all__ = [
    "ccs", "tsp", "tspd", "ttp", "ttpd", "Plan", "Model", "solve", "evaluate", "operators", "Evaluation", "Problem", "Result",
    "Solution", "load_tsp", "load_tsp_d", "load_ttp", "load_ttp_d", "tsp_problem", "tspd_problem", "ttp_problem",
    "ttpd_problem",
]
__version__ = "0.1.0"


def _to_julia(problem: Problem):
    return _julia.call(
        _julia.bridge().problem,
        problem.coords,
        problem.dist,
        problem.profits,
        problem.weights,
        float(problem.capacity),
        float(problem.v_max),
        float(problem.v_min),
        float(problem.v_drone),
        float(problem.rent),
        float(problem.endurance),
        None if problem.drone_capacity is None else float(problem.drone_capacity),
    )


def _from_julia(fields) -> Problem:
    fields = _julia.plain(fields)
    ids = fields.pop("node_ids")
    return Problem(node_ids=None if ids is None else tuple(ids), **fields)


def load_tsp(path, speed: float = 1.0) -> Problem:
    return _from_julia(_julia.call(_julia.bridge().load_tsp_file, os.fspath(path), float(speed)))


def load_tsp_d(path, endurance: float | None = None) -> Problem:
    limit = None if endurance is None else float(endurance)
    return _from_julia(_julia.call(_julia.bridge().load_tsp_d_file, os.fspath(path), limit))


def load_ttp(path) -> Problem:
    return _from_julia(_julia.call(_julia.bridge().load_ttp_file, os.fspath(path)))


def load_ttp_d(
    path, drone_speed_factor: float = 2.0, drone_capacity: float | None = None, endurance: float | None = None
) -> Problem:
    capacity = None if drone_capacity is None else float(drone_capacity)
    limit = None if endurance is None else float(endurance)
    bridge = _julia.bridge()
    return _from_julia(_julia.call(bridge.load_ttp_d_file, os.fspath(path), float(drone_speed_factor), capacity, limit))


def operators(problem: Problem) -> dict[str, bool]:
    bridge = _julia.bridge()
    return _julia.plain(_julia.call(bridge.operator_fields, _to_julia(problem)))


def _find_lkh() -> str | None:
    return os.environ.get("CCS_LKH_BINARY") or shutil.which("LKH")


def _lkh_accepts(problem: Problem) -> bool:
    symmetric = np.allclose(problem.dist, problem.dist.T, rtol=1e-5, atol=1e-8)
    return symmetric and float(np.rint(problem.dist * 1000).max(initial=0.0)) * 200 <= 2**31 - 1


def _choose_initializer(problem, initializer, lkh_binary) -> tuple[str, str | None]:
    if initializer == "nn":
        return "nn", None
    binary = lkh_binary or _find_lkh()
    if initializer == "lkh":
        if binary is None:
            raise ValueError("LKH not found: pass lkh_binary=, set CCS_LKH_BINARY, or add LKH to PATH")
        return "lkh", os.fspath(binary)
    if initializer != "auto":
        raise ValueError("initializer must be 'auto', 'lkh' or 'nn'")
    if binary is None:
        warnings.warn(
            "LKH not found, starting from a nearest-neighbour tour. Results can differ from "
            "LKH-initialized runs. Pass initializer='nn' to silence this.",
            stacklevel=3,
        )
        return "nn", None
    if not _lkh_accepts(problem):
        warnings.warn(
            "LKH needs symmetric distances below about 10,700, so this run starts from a "
            "nearest-neighbour tour. Pass initializer='nn' to silence this.",
            stacklevel=3,
        )
        return "nn", None
    return "lkh", os.fspath(binary)


def _deliver_signals(_escape) -> None:
    pass


def _required(must_collect):
    if must_collect is None:
        return np.zeros(0, dtype=np.int64)
    return must_collect if isinstance(must_collect, str) else np.asarray(list(must_collect), dtype=np.int64)


def _integer(name: str, value) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return operator.index(value)


def solve(
    problem: Problem,
    *,
    B: int = 64,
    seed: int = 0,
    initializer: str = "auto",
    lkh_binary=None,
    chainlet_size: int = 8,
    packing_window: int = 12,
    time_limit: float = math.inf,
    log: bool = False,
    must_collect=None,
) -> Result:
    seed, B = _integer("seed", seed), _integer("B", B)
    chosen, binary = _choose_initializer(problem, initializer, lkh_binary)
    bridge = _julia.bridge()
    outcome = _julia.call(
        bridge.run, _to_julia(problem), seed, B, chosen, binary, _deliver_signals,
        chainlet_size=_integer("chainlet_size", chainlet_size),
        packing_window=_integer("packing_window", packing_window),
        time_limit=float(time_limit),
        log=bool(log),
        must_collect=_required(must_collect),
    )
    data = _julia.plain(outcome)
    data["solution"] = Solution(**data["solution"])
    return Result(**data)


def evaluate(problem: Problem, solution: Solution) -> Evaluation:
    bridge = _julia.bridge()
    sorties = np.array(solution.sorties, dtype=np.int64).reshape(-1, 3)
    truck = np.array(solution.truck, dtype=np.int64)
    packing = np.array(solution.packing, dtype=np.int64)
    candidate = _julia.call(bridge.solution, truck, sorties, packing)
    data = _julia.plain(_julia.call(bridge.evaluation, _to_julia(problem), candidate))
    return Evaluation(**{key: np.array(value) if isinstance(value, list) else value for key, value in data.items()})


_DEFAULTS = {
    "B": 64, "E": None, "Seed": 0, "TimeLimit": math.inf, "ChainletSize": 8, "PackingWindow": 12,
    "Initializer": "auto", "MustCollect": None, "OutputFlag": 1,
}


class Model:

    def __init__(self, problem: Problem):
        self._base = problem
        self._parameters = dict(_DEFAULTS)
        self.result: Result | None = None

    @staticmethod
    def _name(name: str) -> str:
        for known in _DEFAULTS:
            if known.lower() == name.lower():
                return known
        raise ValueError(f"Unknown parameter {name}; choose from {', '.join(_DEFAULTS)}")

    def setParam(self, name: str, value) -> None:
        self._parameters[self._name(name)] = value

    def getParam(self, name: str):
        return self._parameters[self._name(name)]

    @property
    def problem(self) -> Problem:
        endurance = self._parameters["E"]
        return self._base if endurance is None else dataclasses.replace(self._base, endurance=endurance)

    def optimize(self) -> Result:
        p = self._parameters
        self.result = solve(
            self.problem, B=p["B"], seed=p["Seed"], time_limit=p["TimeLimit"], chainlet_size=p["ChainletSize"],
            packing_window=p["PackingWindow"], initializer=p["Initializer"], must_collect=p["MustCollect"],
            log=bool(p["OutputFlag"]),
        )
        return self.result

    def _solved(self) -> Result:
        if self.result is None:
            raise ValueError("Call optimize() first")
        return self.result

    @property
    def ObjVal(self) -> float:
        return self._solved().objective

    @property
    def Runtime(self) -> float:
        return self._solved().seconds + self._solved().compile_seconds

    @property
    def Status(self) -> str:
        return "TIME_LIMIT" if self._solved().stats["termination_reason"] == "time_limit" else "BUDGET"

    @property
    def solution(self) -> Solution:
        return self._solved().solution


def _columns(nodes) -> tuple:
    if isinstance(nodes, (str, os.PathLike)):
        return os.fspath(nodes), ""
    if hasattr(nodes, "keys"):
        columns = {}
        for name in nodes.keys():
            try:
                columns[str(name)] = np.asarray(nodes[name], dtype=float)
            except (TypeError, ValueError):
                pass
        return np.column_stack(list(columns.values())), ",".join(columns)
    return np.asarray(nodes, dtype=float), ""


def _vector(values):
    return None if values is None else np.asarray(values, dtype=float)


def _number(value):
    return None if value is None else float(value)


def _plan(kind, nodes, profits=None, weights=None, capacity=None, *, E=None, drone_speed=None, rent=None, B=None, **search):
    bridge = _julia.bridge()
    table, names = _columns(nodes)
    fields = _julia.call(
        bridge.build, kind, table, names, _vector(profits), _vector(weights),
        _number(capacity), _number(E), _number(drone_speed), _number(rent),
    )
    problem = _from_julia(fields)
    budget = int(bridge.default_budget(problem.n)) if B is None else B
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = solve(problem, B=budget, **search)
    sink = problem.n + 1
    depot = lambda node: 0 if node == sink else node
    solution = result.solution
    return Plan(
        kind={"tsp": "TSP", "tsp_d": "TSP-D", "ttp": "TTP", "ttp_d": "TTP-D"}[problem.variant],
        route=[depot(node) for node in solution.route],
        flights=[(a, k, depot(b)) for a, k, b in solution.sorties],
        items=[node for node in range(1, problem.n + 1) if solution.packing[node]],
        objective=result.objective,
        time=result.makespan,
        profit=result.profit,
        seconds=result.seconds,
        result=result,
        problem=problem,
    )


def ccs(nodes, profits=None, weights=None, capacity=None, *, drone=None, **options) -> Plan:
    table, names = _columns(nodes)
    given_items = profits is not None or weights is not None
    given_drone = options.get("E") is not None or options.get("drone_speed") is not None
    kind = str(_julia.call(_julia.bridge().kind, table, names, given_items, drone, given_drone))
    return _plan(kind, nodes, profits, weights, capacity, **options)


def tsp(nodes, **options) -> Plan:
    return _plan("tsp", nodes, **options)


def tspd(nodes, **options) -> Plan:
    return _plan("tspd", nodes, **options)


def ttp(nodes, profits=None, weights=None, capacity=None, **options) -> Plan:
    return _plan("ttp", nodes, profits, weights, capacity, **options)


def ttpd(nodes, profits=None, weights=None, capacity=None, **options) -> Plan:
    return _plan("ttpd", nodes, profits, weights, capacity, **options)
