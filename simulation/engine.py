"""Discrete-event simulation engine for EV charging."""

from __future__ import annotations

import math
import random
from typing import Callable, Optional

import numpy as np

from .models import (
    ChargingStation,
    EVehicle,
    Location,
    SimulationConfig,
    SimulationMetrics,
    SimulationState,
    generate_stations,
)


# Type alias for a routing policy function
RoutingPolicy = Callable[[EVehicle, dict[str, ChargingStation], float], Optional[str]]


class SimulationEngine:
    """Runs a discrete-time simulation of EV charging demand."""

    def __init__(
        self,
        config: SimulationConfig | None = None,
        routing_policy: RoutingPolicy | None = None,
    ):
        self.config = config or SimulationConfig()
        self.rng = random.Random(self.config.seed)
        self.np_rng = np.random.RandomState(self.config.seed)
        self.routing_policy = routing_policy
        self.state = SimulationState(config=self.config)
        self._ev_counter = 0

    def reset(self) -> None:
        """Reset simulation to initial state."""
        self.rng = random.Random(self.config.seed)
        self.np_rng = np.random.RandomState(self.config.seed)
        self._ev_counter = 0
        self.state = SimulationState(
            config=self.config,
            stations=generate_stations(self.config),
        )

    def _get_arrival_rate(self, hour: float) -> float:
        """Get EV arrival rate for a given hour (Poisson rate)."""
        hour_int = int(hour) % 24
        base = self.config.base_arrival_rate

        if hour_int in self.config.peak_hours:
            return base * self.config.peak_multiplier
        # Slight bump during lunch
        if hour_int in (12, 13):
            return base * 1.5
        # Low demand overnight
        if hour_int in (0, 1, 2, 3, 4, 5):
            return base * 0.3
        return base

    def _generate_ev(self, current_time: float) -> EVehicle:
        """Generate a random EV with realistic parameters."""
        self._ev_counter += 1
        gs = self.config.grid_size_km

        # Random location weighted toward zones
        x = self.rng.uniform(0, gs)
        y = self.rng.uniform(0, gs)

        # Battery level: biased toward low (they need charging)
        battery = max(0.05, min(0.6, self.rng.betavariate(2, 5)))

        # Battery capacity: typical EV range
        capacity = self.rng.choice([40, 60, 75, 82, 100])

        # Optional destination
        dest = None
        if self.rng.random() < 0.4:
            dest = Location(
                x=self.rng.uniform(0, gs),
                y=self.rng.uniform(0, gs),
            )

        return EVehicle(
            id=f"ev_{self._ev_counter:05d}",
            location=Location(x=round(x, 2), y=round(y, 2)),
            battery_level=round(battery, 3),
            battery_capacity_kwh=capacity,
            destination=dest,
            arrival_time=current_time,
        )

    def _assign_station(self, ev: EVehicle) -> Optional[str]:
        """Assign a station to an EV using the routing policy."""
        if self.routing_policy:
            return self.routing_policy(ev, self.state.stations, self.state.current_time)
        # Default: nearest station
        return _nearest_station_policy(ev, self.state.stations, self.state.current_time)

    def _process_charging(self, dt_minutes: float) -> None:
        """Advance charging for all active chargers at all stations."""
        for station in self.state.stations.values():
            finished_evs = []
            for ev_id, remaining in list(station.active_chargers.items()):
                new_remaining = remaining - dt_minutes
                if new_remaining <= 0:
                    finished_evs.append(ev_id)
                else:
                    station.active_chargers[ev_id] = new_remaining

            for ev_id in finished_evs:
                del station.active_chargers[ev_id]
                if ev_id in self.state.active_evs:
                    ev = self.state.active_evs.pop(ev_id)
                    ev.finished = True
                    ev.total_charge_time = (
                        self.state.current_time - (ev.charge_start_time or ev.arrival_time)
                    )
                    self.state.completed_evs.append(ev)

            # Move EVs from queue to charger if space available
            while station.available_chargers > 0 and station.queue:
                next_ev_id = station.queue.pop(0)
                if next_ev_id in self.state.active_evs:
                    ev = self.state.active_evs[next_ev_id]
                    ev.charging = True
                    ev.charge_start_time = self.state.current_time
                    ev.total_wait_time = self.state.current_time - (ev.wait_start_time or ev.arrival_time)

                    # Calculate charge time
                    energy_needed = ev.energy_needed_kwh
                    charge_time = (energy_needed / station.charge_rate_kw) * 60  # minutes
                    charge_time = max(5, charge_time)  # minimum 5 minutes
                    station.active_chargers[next_ev_id] = charge_time

    def step(self) -> None:
        """Execute one time step of the simulation."""
        dt = self.config.time_step_minutes
        current_hour = self.state.current_time / 60.0

        # 1. Generate new EV arrivals (Poisson process)
        rate = self._get_arrival_rate(current_hour)
        # Expected arrivals in this time step
        expected = rate * (dt / 60.0)
        num_arrivals = self.np_rng.poisson(expected)

        for _ in range(num_arrivals):
            ev = self._generate_ev(self.state.current_time)
            station_id = self._assign_station(ev)

            if station_id and station_id in self.state.stations:
                station = self.state.stations[station_id]
                ev.assigned_station = station_id
                ev.total_travel_distance = ev.location.distance_to(station.location)

                if station.available_chargers > 0:
                    # Start charging immediately
                    ev.charging = True
                    ev.charge_start_time = self.state.current_time
                    ev.total_wait_time = 0.0
                    energy_needed = ev.energy_needed_kwh
                    charge_time = (energy_needed / station.charge_rate_kw) * 60
                    charge_time = max(5, charge_time)
                    station.active_chargers[ev.id] = charge_time
                else:
                    # Join queue
                    ev.wait_start_time = self.state.current_time
                    station.queue.append(ev.id)

                self.state.active_evs[ev.id] = ev

                # Track demand by hour and zone
                hour_key = int(current_hour) % 24
                self.state.metrics.hourly_demand[hour_key] = (
                    self.state.metrics.hourly_demand.get(hour_key, 0) + 1
                )
                self.state.metrics.zone_demand[station.zone] = (
                    self.state.metrics.zone_demand.get(station.zone, 0) + 1
                )

        # 2. Process charging (advance time for all active chargers)
        self._process_charging(dt)

        # 3. Advance time
        self.state.current_time += dt

    def run(self) -> SimulationMetrics:
        """Run the full simulation and return metrics."""
        self.reset()
        total_steps = int(
            (self.config.simulation_duration_hours * 60) / self.config.time_step_minutes
        )

        for _ in range(total_steps):
            self.step()

        # Compute final metrics
        return self._compute_metrics()

    def _compute_metrics(self) -> SimulationMetrics:
        """Compute summary metrics from the simulation state."""
        metrics = self.state.metrics
        completed = self.state.completed_evs

        # Also count EVs still in system as partial data
        all_evs = completed + list(self.state.active_evs.values())

        metrics.total_evs = len(all_evs)

        if completed:
            wait_times = [ev.total_wait_time for ev in completed]
            travel_dists = [ev.total_travel_distance for ev in completed]

            metrics.total_wait_time = sum(wait_times)
            metrics.total_travel_distance = sum(travel_dists)
            metrics.max_wait_time = max(wait_times) if wait_times else 0
            metrics.avg_wait_time = np.mean(wait_times) if wait_times else 0
            metrics.avg_travel_distance = np.mean(travel_dists) if travel_dists else 0

            # Per-EV records for analysis
            for ev in completed:
                metrics.ev_records.append({
                    "id": ev.id,
                    "battery_level": ev.battery_level,
                    "wait_time": ev.total_wait_time,
                    "charge_time": ev.total_charge_time,
                    "travel_distance": ev.total_travel_distance,
                    "station": ev.assigned_station,
                    "arrival_hour": int(ev.arrival_time / 60) % 24,
                })

        # Station utilization
        utils = []
        for sid, station in self.state.stations.items():
            # Historical utilization approximation
            u = station.utilization
            metrics.station_utilizations[sid] = u
            utils.append(u)

        if utils:
            metrics.load_imbalance = float(np.std(utils))

        return metrics


def _nearest_station_policy(
    ev: EVehicle,
    stations: dict[str, ChargingStation],
    current_time: float,
) -> Optional[str]:
    """Baseline policy: assign EV to nearest station."""
    best_id = None
    best_dist = float("inf")

    for sid, station in stations.items():
        dist = ev.location.distance_to(station.location)
        if dist < best_dist:
            best_dist = dist
            best_id = sid

    return best_id
