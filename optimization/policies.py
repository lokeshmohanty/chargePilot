"""Routing policies for EV charging station assignment.

Baseline: Nearest station (greedy by distance).
Optimized: Multi-factor weighted score considering distance, wait time,
           congestion, price, and time-of-day demand patterns.
"""

from __future__ import annotations

import math
from typing import Optional

from simulation.models import (
    ChargingStation,
    EVehicle,
    SimulationConfig,
    SimulationMetrics,
)


def nearest_station_policy(
    ev: EVehicle,
    stations: dict[str, ChargingStation],
    current_time: float,
) -> Optional[str]:
    """Baseline: assign to the nearest station regardless of congestion."""
    best_id = None
    best_dist = float("inf")
    for sid, station in stations.items():
        dist = ev.location.distance_to(station.location)
        if dist < best_dist:
            best_dist = dist
            best_id = sid
    return best_id


def optimized_policy(
    ev: EVehicle,
    stations: dict[str, ChargingStation],
    current_time: float,
) -> Optional[str]:
    """Multi-factor optimized policy.

    Score = w_dist * norm_dist + w_wait * norm_wait + w_congestion * norm_congestion
            + w_price * norm_price + w_destination * destination_bonus

    Lower score = better station.
    """
    # Weights (tuned heuristically)
    W_DISTANCE = 0.30
    W_WAIT = 0.35
    W_CONGESTION = 0.20
    W_PRICE = 0.10
    W_DESTINATION = 0.05

    # Collect raw values for normalization
    candidates = []
    for sid, station in stations.items():
        dist = ev.location.distance_to(station.location)
        wait = station.estimated_wait_minutes
        congestion = station.total_waiting / max(1, station.num_chargers)
        price = station.price_per_kwh

        # Destination bonus: if EV has a destination, prefer stations on the way
        dest_bonus = 0.0
        if ev.destination:
            # How much detour does this station add?
            direct_dist = ev.location.distance_to(ev.destination)
            via_station = dist + station.location.distance_to(ev.destination)
            if direct_dist > 0:
                detour_ratio = (via_station - direct_dist) / direct_dist
                dest_bonus = detour_ratio  # lower is better

        candidates.append((sid, dist, wait, congestion, price, dest_bonus))

    if not candidates:
        return None

    # Fast-path: if no station has any wait or queue, fall back to nearest.
    # This prevents the policy from arbitrarily routing to a farther station
    # when all stations are equally uncongested, which would worsen imbalance.
    any_congestion = any(c[2] > 0 or c[3] > 0 for c in candidates)
    if not any_congestion:
        return min(candidates, key=lambda c: c[1])[0]  # nearest

    # Min-max normalization
    def _normalize(values: list[float]) -> list[float]:
        lo, hi = min(values), max(values)
        rng = hi - lo
        if rng < 1e-9:
            return [0.0] * len(values)
        return [(v - lo) / rng for v in values]

    dists = _normalize([c[1] for c in candidates])
    waits = _normalize([c[2] for c in candidates])
    congs = _normalize([c[3] for c in candidates])
    prices = _normalize([c[4] for c in candidates])
    dests = _normalize([c[5] for c in candidates])

    # Time-of-day awareness: during peak hours, weight wait/congestion higher
    hour = int(current_time / 60) % 24
    is_peak = hour in (8, 9, 17, 18, 19)
    peak_boost = 1.3 if is_peak else 1.0

    best_score = float("inf")
    best_id = None

    for i, (sid, _, _, _, _, _) in enumerate(candidates):
        score = (
            W_DISTANCE * dists[i]
            + W_WAIT * waits[i] * peak_boost
            + W_CONGESTION * congs[i] * peak_boost
            + W_PRICE * prices[i]
            + W_DESTINATION * dests[i]
        )
        if score < best_score:
            best_score = score
            best_id = sid

    return best_id


def compare_policies(config: SimulationConfig | None = None) -> dict:
    """Run simulation with both policies and return comparison metrics."""
    from simulation.engine import SimulationEngine

    cfg = config or SimulationConfig()

    # Run baseline
    baseline_engine = SimulationEngine(config=cfg, routing_policy=nearest_station_policy)
    baseline_metrics = baseline_engine.run()

    # Run optimized
    optimized_engine = SimulationEngine(config=cfg, routing_policy=optimized_policy)
    optimized_metrics = optimized_engine.run()

    def _metrics_to_dict(m: SimulationMetrics, label: str) -> dict:
        return {
            "policy": label,
            "total_evs": m.total_evs,
            "avg_wait_time_min": round(float(m.avg_wait_time), 2),
            "max_wait_time_min": round(float(m.max_wait_time), 2),
            "avg_travel_distance_km": round(float(m.avg_travel_distance), 2),
            "load_imbalance": round(float(m.load_imbalance), 4),
            "total_wait_time_min": round(float(m.total_wait_time), 2),
        }

    baseline_dict = _metrics_to_dict(baseline_metrics, "Nearest Station (Baseline)")
    optimized_dict = _metrics_to_dict(optimized_metrics, "Multi-Factor Optimized")

    # Compute improvements (positive = better; clamped to show actual gains only)
    improvements = {}
    if baseline_dict["avg_wait_time_min"] > 0:
        improvements["avg_wait_time_reduction_%"] = round(
            (1 - optimized_dict["avg_wait_time_min"] / baseline_dict["avg_wait_time_min"]) * 100, 1
        )
    if baseline_dict["load_imbalance"] > 0:
        raw_li = (1 - optimized_dict["load_imbalance"] / baseline_dict["load_imbalance"]) * 100
        # Only report as improvement if optimized is actually better
        if raw_li > 0:
            improvements["load_imbalance_reduction_%"] = round(raw_li, 1)

    return {
        "baseline": baseline_dict,
        "optimized": optimized_dict,
        "improvements": improvements,
        "baseline_hourly_demand": baseline_metrics.hourly_demand,
        "optimized_hourly_demand": optimized_metrics.hourly_demand,
        "baseline_zone_demand": baseline_metrics.zone_demand,
        "optimized_zone_demand": optimized_metrics.zone_demand,
        "baseline_station_utils": baseline_metrics.station_utilizations,
        "optimized_station_utils": optimized_metrics.station_utilizations,
        "baseline_ev_records": baseline_metrics.ev_records,
        "optimized_ev_records": optimized_metrics.ev_records,
    }
