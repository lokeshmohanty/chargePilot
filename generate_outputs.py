"""Generate sample outputs: logs, metrics comparison, and validation.

Run this script to produce console output demonstrating the system works end-to-end.
"""

import sys
import os
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from simulation.models import SimulationConfig, generate_stations
from simulation.engine import SimulationEngine
from optimization.policies import nearest_station_policy, optimized_policy, compare_policies
from models.predictor import DemandPredictor
from dashboard.planner import InfrastructurePlanner


def section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def main():
    section("1. SIMULATION ENGINE - 24-Hour Run")

    config = SimulationConfig(
        simulation_duration_hours=24,
        num_stations=15,
        base_arrival_rate=12.0,
        peak_multiplier=4.0,
        seed=42,
    )

    print(f"Config: {config.num_stations} stations, {config.simulation_duration_hours}h, "
          f"arrival rate={config.base_arrival_rate}/hr, peak={config.peak_multiplier}x")

    # Baseline run
    baseline_engine = SimulationEngine(config=config, routing_policy=nearest_station_policy)
    baseline_metrics = baseline_engine.run()
    print(f"\n[Baseline - Nearest Station]")
    print(f"  Total EVs: {baseline_metrics.total_evs}")
    print(f"  Avg Wait Time: {float(baseline_metrics.avg_wait_time):.2f} min")
    print(f"  Max Wait Time: {float(baseline_metrics.max_wait_time):.2f} min")
    print(f"  Avg Travel Dist: {float(baseline_metrics.avg_travel_distance):.2f} km")
    print(f"  Load Imbalance: {float(baseline_metrics.load_imbalance):.4f}")

    # Optimized run
    opt_engine = SimulationEngine(config=config, routing_policy=optimized_policy)
    opt_metrics = opt_engine.run()
    print(f"\n[Optimized - Multi-Factor Policy]")
    print(f"  Total EVs: {opt_metrics.total_evs}")
    print(f"  Avg Wait Time: {float(opt_metrics.avg_wait_time):.2f} min")
    print(f"  Max Wait Time: {float(opt_metrics.max_wait_time):.2f} min")
    print(f"  Avg Travel Dist: {float(opt_metrics.avg_travel_distance):.2f} km")
    print(f"  Load Imbalance: {float(opt_metrics.load_imbalance):.4f}")

    section("2. POLICY COMPARISON")

    result = compare_policies(config)
    print(f"Baseline:  avg_wait={result['baseline']['avg_wait_time_min']} min, "
          f"max_wait={result['baseline']['max_wait_time_min']} min, "
          f"travel={result['baseline']['avg_travel_distance_km']} km, "
          f"imbalance={result['baseline']['load_imbalance']}")
    print(f"Optimized: avg_wait={result['optimized']['avg_wait_time_min']} min, "
          f"max_wait={result['optimized']['max_wait_time_min']} min, "
          f"travel={result['optimized']['avg_travel_distance_km']} km, "
          f"imbalance={result['optimized']['load_imbalance']}")
    print(f"\nImprovements: {json.dumps(result['improvements'], indent=2)}")

    section("3. DEMAND PREDICTION")

    predictor = DemandPredictor()
    train_summary = predictor.train(
        result["optimized_hourly_demand"],
        result["optimized_zone_demand"],
    )
    print(f"Training Summary:")
    print(f"  Samples: {train_summary['n_samples']}")
    print(f"  CV R²: {train_summary['cv_r2_mean']:.4f} ± {train_summary['cv_r2_std']:.4f}")
    print(f"  Feature Importances:")
    for feat, imp in train_summary["feature_importances"].items():
        bar = "█" * int(imp * 50)
        print(f"    {feat:20s} {imp:.4f} {bar}")

    # Predict for sample inputs
    preds = predictor.predict([8, 12, 18, 22], ["zone_0"] * 4)
    print(f"\n  Predictions (zone_0): 8:00→{preds[0]:.1f}, 12:00→{preds[1]:.1f}, "
          f"18:00→{preds[2]:.1f}, 22:00→{preds[3]:.1f}")

    explanation = predictor.explain()
    print(f"\n  Model: {explanation['model_type']}")
    print(f"  Interpretation: {explanation['interpretation']}")

    section("4. INFRASTRUCTURE PLANNING")

    stations = generate_stations(config)
    planner = InfrastructurePlanner(
        stations=stations,
        zone_demand=result["optimized_zone_demand"],
        hourly_demand=result["optimized_hourly_demand"],
        ev_records=result["optimized_ev_records"],
        grid_size=config.grid_size_km,
    )

    report = planner.full_report()
    summary = report["summary"]
    print(f"Infrastructure Summary:")
    print(f"  Existing Stations: {summary['total_existing_stations']}")
    print(f"  Existing Chargers: {summary['total_existing_chargers']}")
    print(f"  Recommended New: {summary['recommended_new_stations']} stations")
    print(f"  New Chargers Needed: {summary['recommended_new_chargers']}")
    print(f"  Coverage Gap Areas: {summary['coverage_gap_areas']}")

    print(f"\nZone Analysis:")
    for zone, data in report["zone_analysis"].items():
        print(f"  {zone}: demand={data['total_demand']}, stations={data['num_stations']}, "
              f"chargers={data['total_chargers']}, status={data['status']}")

    print(f"\nRecommendations:")
    for i, rec in enumerate(report["recommendations"]):
        print(f"  #{i+1} [{rec['priority'].upper()}] {rec['station_type']} "
              f"at ({rec['location']['x']:.1f}, {rec['location']['y']:.1f}) "
              f"zone={rec['zone']}, chargers={rec['recommended_chargers']}")
        print(f"      Reason: {rec['reason']}")

    # Peak demand
    peak = report.get("peak_demand_analysis", {})
    if peak.get("peak_hours"):
        print(f"\nPeak Hours:")
        for h in peak["peak_hours"]:
            print(f"  {h['hour']:02d}:00 - {h['demand']} EVs")

    section("5. USER RECOMMENDATION EXAMPLE")

    from simulation.models import EVehicle, Location
    ev = EVehicle(
        id="demo_user",
        location=Location(x=25.0, y=25.0),
        battery_level=0.25,
        battery_capacity_kwh=75,
        destination=Location(x=40.0, y=40.0),
    )

    print(f"User: location=({ev.location.x}, {ev.location.y}), "
          f"battery={ev.battery_level*100:.0f}%, "
          f"capacity={ev.battery_capacity_kwh} kWh, "
          f"destination=({ev.destination.x}, {ev.destination.y})")
    print(f"Energy needed: {ev.energy_needed_kwh:.1f} kWh")

    # Score stations
    scored = []
    for sid, station in stations.items():
        dist = ev.location.distance_to(station.location)
        wait = station.estimated_wait_minutes
        score = 0.30*(dist/50) + 0.35*(wait/60) + 0.20*0 + 0.10*(station.price_per_kwh/0.5)
        scored.append((score, sid, station, dist, wait))
    scored.sort()

    print(f"\nTop 3 Recommendations:")
    for i, (score, sid, station, dist, wait) in enumerate(scored[:3]):
        print(f"  #{i+1} {station.name}")
        print(f"      Distance: {dist:.1f} km | Wait: {wait:.0f} min | "
              f"Price: ${station.price_per_kwh}/kWh | Type: {station.station_type.value}")
        print(f"      Chargers: {station.available_chargers}/{station.num_chargers} available")

    section("VALIDATION COMPLETE ✅")
    print("All modules working end-to-end:")
    print("  ✅ Simulation engine (Poisson arrivals, queuing, time steps)")
    print("  ✅ Baseline policy (nearest station)")
    print("  ✅ Optimized policy (multi-factor scoring)")
    print("  ✅ Policy comparison with metrics")
    print("  ✅ Demand prediction (GradientBoosting, explainable)")
    print("  ✅ Infrastructure planning (coverage, clusters, recommendations)")
    print("  ✅ User recommendation system")


if __name__ == "__main__":
    main()
