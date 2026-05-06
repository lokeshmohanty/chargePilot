"""Data models for the EV charging simulation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class StationType(str, Enum):
    LEVEL2 = "Level2"       # ~7 kW, ~4-8 hrs full charge
    DCFAST = "DC_Fast"      # ~50 kW, ~30-60 min to 80%
    SUPERCHARGER = "Supercharger"  # ~150 kW, ~15-30 min to 80%


@dataclass
class Location:
    """A 2D location in the simulation grid (km-based coordinates)."""
    x: float
    y: float

    def distance_to(self, other: Location) -> float:
        return math.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)


@dataclass
class ChargingStation:
    """A charging station with capacity and queue."""
    id: str
    name: str
    location: Location
    station_type: StationType
    num_chargers: int            # total charger slots
    charge_rate_kw: float        # kW per charger
    price_per_kwh: float         # $/kWh
    queue: list[str] = field(default_factory=list)          # EV IDs waiting
    active_chargers: dict[str, float] = field(default_factory=dict)  # EV ID -> remaining minutes
    zone: str = "default"

    @property
    def available_chargers(self) -> int:
        return max(0, self.num_chargers - len(self.active_chargers))

    @property
    def queue_length(self) -> int:
        return len(self.queue)

    @property
    def total_waiting(self) -> int:
        return self.queue_length + len(self.active_chargers)

    @property
    def utilization(self) -> float:
        if self.num_chargers == 0:
            return 0.0
        return len(self.active_chargers) / self.num_chargers

    @property
    def estimated_wait_minutes(self) -> float:
        if self.available_chargers > 0:
            return 0.0
        if self.num_chargers == 0:
            return float("inf")
        # Average remaining time for active chargers + queue ahead
        if self.active_chargers:
            avg_remaining = sum(self.active_chargers.values()) / len(self.active_chargers)
        else:
            avg_remaining = 30.0  # default estimate
        queue_cycles = math.ceil(self.queue_length / self.num_chargers)
        return avg_remaining * (queue_cycles + 1)


@dataclass
class EVehicle:
    """An electric vehicle seeking a charge."""
    id: str
    location: Location
    battery_level: float         # 0.0 - 1.0 (percentage as fraction)
    battery_capacity_kwh: float  # total battery size
    destination: Optional[Location] = None
    arrival_time: float = 0.0    # simulation time when EV appeared
    assigned_station: Optional[str] = None
    charging: bool = False
    charge_start_time: Optional[float] = None
    wait_start_time: Optional[float] = None
    finished: bool = False
    total_wait_time: float = 0.0
    total_charge_time: float = 0.0
    total_travel_distance: float = 0.0

    @property
    def energy_needed_kwh(self) -> float:
        return self.battery_capacity_kwh * (0.8 - self.battery_level)  # charge to 80%


@dataclass
class SimulationConfig:
    """Configuration for the simulation."""
    grid_size_km: float = 50.0
    num_stations: int = 15
    num_zones: int = 4
    simulation_duration_hours: float = 24.0
    time_step_minutes: float = 5.0
    base_arrival_rate: float = 10.0      # EVs per hour (base) — realistic busy network
    peak_multiplier: float = 4.0         # peak hour multiplier
    peak_hours: tuple[int, ...] = (8, 9, 17, 18, 19)
    seed: int = 42


@dataclass
class SimulationMetrics:
    """Collected metrics from a simulation run."""
    total_evs: int = 0
    total_wait_time: float = 0.0
    total_charge_time: float = 0.0
    total_travel_distance: float = 0.0
    max_wait_time: float = 0.0
    avg_wait_time: float = 0.0
    avg_travel_distance: float = 0.0
    station_utilizations: dict[str, float] = field(default_factory=dict)
    load_imbalance: float = 0.0      # std dev of utilizations
    hourly_demand: dict[int, int] = field(default_factory=dict)
    zone_demand: dict[str, int] = field(default_factory=dict)
    ev_records: list[dict] = field(default_factory=list)


@dataclass
class SimulationState:
    """Complete state of the simulation at a point in time."""
    current_time: float = 0.0          # minutes from start
    stations: dict[str, ChargingStation] = field(default_factory=dict)
    active_evs: dict[str, EVehicle] = field(default_factory=dict)
    completed_evs: list[EVehicle] = field(default_factory=list)
    metrics: SimulationMetrics = field(default_factory=SimulationMetrics)
    config: SimulationConfig = field(default_factory=SimulationConfig)


def generate_stations(config: SimulationConfig) -> dict[str, ChargingStation]:
    """Generate a realistic set of charging stations across the grid."""
    rng = random.Random(config.seed)
    stations = {}
    zone_names = [f"zone_{i}" for i in range(config.num_zones)]

    # Pre-defined station archetypes for variety
    archetypes = [
        (StationType.DCFAST, 4, 50.0, 0.35),
        (StationType.DCFAST, 6, 50.0, 0.32),
        (StationType.SUPERCHARGER, 8, 150.0, 0.40),
        (StationType.SUPERCHARGER, 12, 150.0, 0.38),
        (StationType.LEVEL2, 10, 7.0, 0.15),
        (StationType.LEVEL2, 8, 7.0, 0.18),
        (StationType.DCFAST, 3, 50.0, 0.30),
        (StationType.SUPERCHARGER, 6, 150.0, 0.42),
    ]

    for i in range(config.num_stations):
        archetype = archetypes[i % len(archetypes)]
        zone = zone_names[i % config.num_zones]

        # Cluster stations somewhat within zones
        zone_idx = zone_names.index(zone)
        zone_center_x = (zone_idx % 2) * config.grid_size_km * 0.5 + config.grid_size_km * 0.25
        zone_center_y = (zone_idx // 2) * config.grid_size_km * 0.5 + config.grid_size_km * 0.25

        x = zone_center_x + rng.gauss(0, config.grid_size_km * 0.1)
        y = zone_center_y + rng.gauss(0, config.grid_size_km * 0.1)
        x = max(0, min(config.grid_size_km, x))
        y = max(0, min(config.grid_size_km, y))

        station = ChargingStation(
            id=f"station_{i:03d}",
            name=f"ChargePoint {zone.replace('_', ' ').title()} #{i}",
            location=Location(x=round(x, 2), y=round(y, 2)),
            station_type=archetype[0],
            num_chargers=archetype[1],
            charge_rate_kw=archetype[2],
            price_per_kwh=archetype[3],
            zone=zone,
        )
        stations[station.id] = station

    return stations
