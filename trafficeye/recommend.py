"""Adaptive green-split *recommendation* (simulation output, never sent to a controller).

Each phase's demand is ``weight_queue * queued vehicles + weight_flow * flow (veh/min)`` summed over
its lanes. The effective green ``cycle_s - lost_time_s`` is shared in proportion to demand
(the proportional rule behind Webster's split), then clamped to ``[min_green_s, max_green_s]`` with
the remainder re-shared among unclamped phases. With no demand at all the split is equal.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import LaneConfig, RecommendConfig


@dataclass
class Recommendation:
    green_s: dict[str, float]
    demand: dict[str, float]
    cycle_s: float
    note: str = "simulation only: recommended split, not applied to any signal controller"


def phase_map(cfg: RecommendConfig, lanes: list[LaneConfig]) -> dict[str, list[str]]:
    if cfg.phases:
        return {k: list(v) for k, v in cfg.phases.items()}
    out: dict[str, list[str]] = {}
    for ln in lanes:
        out.setdefault(ln.phase or ln.signal_group or ln.name, []).append(ln.name)
    return out


def split_green(demand: dict[str, float], effective_s: float, min_g: float, max_g: float) -> dict[str, float]:
    phases = list(demand)
    n = len(phases)
    if n == 0:
        return {}
    if min_g * n > effective_s:  # infeasible minimums: fall back to equal split
        return {p: round(effective_s / n, 1) for p in phases}
    fixed: dict[str, float] = {}
    for _ in range(n + 1):
        free = [p for p in phases if p not in fixed]
        remaining = effective_s - sum(fixed.values())
        tot = sum(max(demand[p], 0.0) for p in free)
        alloc = {p: (remaining * max(demand[p], 0.0) / tot if tot > 0 else remaining / len(free)) for p in free}
        viol = {p: (min_g if a < min_g else max_g) for p, a in alloc.items() if a < min_g or a > max_g}
        if not viol:
            fixed.update(alloc)
            break
        fixed.update(viol)
        if len(fixed) == n:
            break
    return {p: round(fixed[p], 1) for p in phases}


def recommend(cfg: RecommendConfig, phases: dict[str, list[str]], queue_by_lane: dict[str, int],
              flow_by_lane: dict[str, float]) -> Recommendation:
    demand = {ph: round(sum(cfg.weight_queue * queue_by_lane.get(ln, 0) + cfg.weight_flow * flow_by_lane.get(ln, 0.0)
                            for ln in lanes), 2)
              for ph, lanes in phases.items()}
    green = split_green(demand, cfg.cycle_s - cfg.lost_time_s, cfg.min_green_s, cfg.max_green_s)
    return Recommendation(green, demand, cfg.cycle_s)
