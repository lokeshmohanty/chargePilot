"""FastAPI backend for EV Charging Optimization system.

Provides endpoints for:
- Station recommendations
- Simulation execution
- Policy comparison
- Demand prediction
- Infrastructure planning
"""

from __future__ import annotations

import sys
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.schemas import (
    ComparisonResponse,
    LocationInput,
    PlanningResponse,
    PredictionRequest,
    RecommendRequest,
    RecommendResponse,
    SimulationRequest,
    StationResponse,
)
from dashboard.planner import InfrastructurePlanner
from models.predictor import DemandPredictor
from optimization.policies import compare_policies, nearest_station_policy, optimized_policy
from simulation.engine import SimulationEngine
from simulation.models import (
    ChargingStation,
    EVehicle,
    Location,
    SimulationConfig,
    generate_stations,
)


# ── Global State ──────────────────────────────────────────────────────────────

class AppState:
    """Global application state (acts as in-memory context/cache)."""

    def __init__(self):
        self.config = SimulationConfig()
        self.stations: dict[str, ChargingStation] = {}
        self.predictor = DemandPredictor()
        self.last_comparison: Optional[dict] = None
        self.last_simulation_metrics = None
        self.initialized = False

    def initialize(self):
        """Initialize with default stations."""
        self.stations = generate_stations(self.config)
        self.initialized = True

    def run_comparison(self) -> dict:
        """Run both policies and cache results."""
        result = compare_policies(self.config)
        self.last_comparison = result

        # Train predictor on the optimized run's data
        if result["optimized_hourly_demand"]:
            self.predictor.train(
                result["optimized_hourly_demand"],
                result["optimized_zone_demand"],
            )

        return result


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize state on startup."""
    state.initialize()
    # Run an initial simulation comparison
    state.run_comparison()
    yield


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="EV Charging Optimizer API",
    description="Grid-Aware EV Charging Optimization and Infrastructure Planning",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "EV Charging Optimizer API",
        "version": "1.0.0",
        "endpoints": [
            "/recommend",
            "/stations",
            "/simulate",
            "/compare",
            "/predict",
            "/predict/heatmap",
            "/plan",
            "/plan/report",
        ],
    }


@app.get("/stations", response_model=list[StationResponse])
def list_stations():
    """List all charging stations with current status."""
    results = []
    for station in state.stations.values():
        results.append(
            StationResponse(
                id=station.id,
                name=station.name,
                location=LocationInput(x=station.location.x, y=station.location.y),
                station_type=station.station_type.value,
                available_chargers=station.available_chargers,
                total_chargers=station.num_chargers,
                queue_length=station.queue_length,
                estimated_wait_min=round(station.estimated_wait_minutes, 1),
                price_per_kwh=station.price_per_kwh,
                distance_km=0.0,
                zone=station.zone,
            )
        )
    return results


@app.post("/recommend", response_model=RecommendResponse)
def recommend_station(req: RecommendRequest):
    """Recommend top 3 charging stations for a user."""
    ev = EVehicle(
        id="user_query",
        location=Location(x=req.location.x, y=req.location.y),
        battery_level=req.battery_level,
        battery_capacity_kwh=req.battery_capacity_kwh,
        destination=(
            Location(x=req.destination.x, y=req.destination.y) if req.destination else None
        ),
    )

    # Score all stations using the optimized policy scoring
    scored = []
    for sid, station in state.stations.items():
        dist = ev.location.distance_to(station.location)
        wait = station.estimated_wait_minutes
        congestion = station.total_waiting / max(1, station.num_chargers)

        # Multi-factor score (lower = better)
        score = (
            0.30 * (dist / 50.0)  # normalize by grid size
            + 0.35 * (wait / 60.0)  # normalize by 1 hour
            + 0.20 * (congestion / 3.0)  # normalize
            + 0.10 * (station.price_per_kwh / 0.5)
        )

        # Destination bonus
        if ev.destination:
            direct = ev.location.distance_to(ev.destination)
            via = dist + station.location.distance_to(ev.destination)
            if direct > 0:
                detour = (via - direct) / direct
                score += 0.05 * detour

        # Generate explanation
        reasons = []
        if dist < 10:
            reasons.append(f"Close by ({dist:.1f} km)")
        if wait == 0:
            reasons.append("No wait time")
        elif wait < 10:
            reasons.append(f"Short wait ({wait:.0f} min)")
        if station.available_chargers > 0:
            reasons.append(f"{station.available_chargers} chargers available")
        if station.price_per_kwh < 0.30:
            reasons.append(f"Low price (${station.price_per_kwh}/kWh)")
        if station.station_type.value == "Supercharger":
            reasons.append("Fast charging (150 kW)")
        elif station.station_type.value == "DC_Fast":
            reasons.append("DC Fast charging (50 kW)")

        explanation = "; ".join(reasons) if reasons else "Available station"

        scored.append((
            score,
            StationResponse(
                id=station.id,
                name=station.name,
                location=LocationInput(x=station.location.x, y=station.location.y),
                station_type=station.station_type.value,
                available_chargers=station.available_chargers,
                total_chargers=station.num_chargers,
                queue_length=station.queue_length,
                estimated_wait_min=round(wait, 1),
                price_per_kwh=station.price_per_kwh,
                distance_km=round(dist, 2),
                zone=station.zone,
                score=round(score, 4),
                explanation=explanation,
            ),
        ))

    scored.sort(key=lambda x: x[0])
    top_3 = [s for _, s in scored[:3]]

    energy_needed = ev.energy_needed_kwh

    return RecommendResponse(
        top_stations=top_3,
        battery_level=req.battery_level,
        energy_needed_kwh=round(energy_needed, 2),
        explanation=(
            f"Found {len(top_3)} optimal stations. Recommendations consider "
            f"distance, wait time, congestion, and pricing. "
            f"Your battery needs ~{energy_needed:.1f} kWh to reach 80%."
        ),
    )


@app.post("/simulate")
def run_simulation(req: SimulationRequest):
    """Run a simulation with custom parameters."""
    config = SimulationConfig(
        simulation_duration_hours=req.duration_hours,
        num_stations=req.num_stations,
        base_arrival_rate=req.base_arrival_rate,
        peak_multiplier=req.peak_multiplier,
        seed=req.seed,
    )

    engine = SimulationEngine(config=config, routing_policy=optimized_policy)
    metrics = engine.run()

    return {
        "total_evs": metrics.total_evs,
        "avg_wait_time_min": round(float(metrics.avg_wait_time), 2),
        "max_wait_time_min": round(float(metrics.max_wait_time), 2),
        "avg_travel_distance_km": round(float(metrics.avg_travel_distance), 2),
        "load_imbalance": round(float(metrics.load_imbalance), 4),
        "hourly_demand": metrics.hourly_demand,
        "zone_demand": metrics.zone_demand,
        "station_utilizations": metrics.station_utilizations,
    }


@app.post("/compare")
def compare():
    """Compare baseline vs optimized policies."""
    result = state.run_comparison()
    return {
        "baseline":                    result["baseline"],
        "optimized":                   result["optimized"],
        "improvements":                result["improvements"],
        # Extra data needed by the Streamlit dashboard
        "optimized_hourly_demand":     result["optimized_hourly_demand"],
        "optimized_zone_demand":       result["optimized_zone_demand"],
        "baseline_hourly_demand":      result["baseline_hourly_demand"],
        "baseline_zone_demand":        result["baseline_zone_demand"],
        "optimized_station_utils":     result["optimized_station_utils"],
    }


@app.post("/predict")
def predict_demand(req: PredictionRequest):
    """Predict demand for given hours and zones."""
    if not state.predictor._trained:
        raise HTTPException(status_code=400, detail="Predictor not trained. Run /compare first.")

    predictions = state.predictor.predict(req.hours, req.zones)
    return {
        "predictions": [
            {"hour": h, "zone": z, "predicted_demand": p}
            for h, z, p in zip(req.hours, req.zones, predictions)
        ],
    }


@app.get("/predict/heatmap")
def demand_heatmap():
    """Generate a 24h x zones demand heatmap."""
    if not state.predictor._trained:
        raise HTTPException(status_code=400, detail="Predictor not trained. Run /compare first.")

    zone_names = list(state.last_comparison["optimized_zone_demand"].keys()) if state.last_comparison else ["zone_0"]
    heatmap = state.predictor.predict_heatmap(zone_names)
    return heatmap


@app.get("/predict/explain")
def explain_model():
    """Explain the demand prediction model."""
    return state.predictor.explain()


@app.get("/plan/report")
def planning_report():
    """Generate a full infrastructure planning report."""
    if not state.last_comparison:
        raise HTTPException(status_code=400, detail="Run /compare first.")

    planner = InfrastructurePlanner(
        stations=state.stations,
        zone_demand=state.last_comparison["optimized_zone_demand"],
        hourly_demand=state.last_comparison["optimized_hourly_demand"],
        ev_records=state.last_comparison["optimized_ev_records"],
        grid_size=state.config.grid_size_km,
    )

    return planner.full_report()


@app.get("/plan/recommendations")
def planning_recommendations():
    """Get new station recommendations."""
    if not state.last_comparison:
        raise HTTPException(status_code=400, detail="Run /compare first.")

    planner = InfrastructurePlanner(
        stations=state.stations,
        zone_demand=state.last_comparison["optimized_zone_demand"],
        hourly_demand=state.last_comparison["optimized_hourly_demand"],
        ev_records=state.last_comparison["optimized_ev_records"],
        grid_size=state.config.grid_size_km,
    )

    return planner.recommend_new_stations()


@app.get("/health")
def health():
    return {"status": "healthy", "initialized": state.initialized}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
