"""Tests for the EV Charging Optimization system."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import numpy as np

from simulation.models import (
    ChargingStation,
    EVehicle,
    Location,
    SimulationConfig,
    StationType,
    generate_stations,
)
from simulation.engine import SimulationEngine
from optimization.policies import nearest_station_policy, optimized_policy, compare_policies
from models.predictor import DemandPredictor
from dashboard.planner import InfrastructurePlanner


# ── Simulation Model Tests ────────────────────────────────────────────────────

class TestLocation:
    def test_distance_same_point(self):
        a = Location(10, 10)
        assert a.distance_to(a) == 0.0

    def test_distance_known(self):
        a = Location(0, 0)
        b = Location(3, 4)
        assert abs(a.distance_to(b) - 5.0) < 1e-6

    def test_distance_symmetric(self):
        a = Location(1, 2)
        b = Location(5, 8)
        assert abs(a.distance_to(b) - b.distance_to(a)) < 1e-9


class TestChargingStation:
    def _make_station(self, chargers=4, active=0, queue=0):
        s = ChargingStation(
            id="s1", name="Test", location=Location(0, 0),
            station_type=StationType.DCFAST,
            num_chargers=chargers, charge_rate_kw=50.0, price_per_kwh=0.30,
        )
        for i in range(active):
            s.active_chargers[f"ev_{i}"] = 30.0
        for i in range(queue):
            s.queue.append(f"q_ev_{i}")
        return s

    def test_available_chargers(self):
        s = self._make_station(chargers=4, active=2)
        assert s.available_chargers == 2

    def test_no_wait_when_available(self):
        s = self._make_station(chargers=4, active=0)
        assert s.estimated_wait_minutes == 0.0

    def test_wait_when_full(self):
        s = self._make_station(chargers=2, active=2, queue=2)
        assert s.estimated_wait_minutes > 0

    def test_utilization(self):
        s = self._make_station(chargers=4, active=2)
        assert s.utilization == 0.5


class TestGenerateStations:
    def test_correct_count(self):
        cfg = SimulationConfig(num_stations=10)
        stations = generate_stations(cfg)
        assert len(stations) == 10

    def test_stations_within_grid(self):
        cfg = SimulationConfig(grid_size_km=50, num_stations=20)
        stations = generate_stations(cfg)
        for s in stations.values():
            assert 0 <= s.location.x <= 50
            assert 0 <= s.location.y <= 50

    def test_deterministic(self):
        cfg = SimulationConfig(seed=42)
        s1 = generate_stations(cfg)
        s2 = generate_stations(cfg)
        for sid in s1:
            assert s1[sid].location.x == s2[sid].location.x


# ── Simulation Engine Tests ───────────────────────────────────────────────────

class TestSimulationEngine:
    def test_runs_without_error(self):
        cfg = SimulationConfig(simulation_duration_hours=2, seed=42)
        engine = SimulationEngine(config=cfg)
        metrics = engine.run()
        assert metrics.total_evs > 0

    def test_deterministic(self):
        cfg = SimulationConfig(simulation_duration_hours=2, seed=42)
        m1 = SimulationEngine(config=cfg).run()
        m2 = SimulationEngine(config=cfg).run()
        assert m1.total_evs == m2.total_evs
        assert abs(m1.avg_wait_time - m2.avg_wait_time) < 1e-6

    def test_peak_demand_higher(self):
        cfg = SimulationConfig(simulation_duration_hours=24, seed=42)
        metrics = SimulationEngine(config=cfg).run()
        # Peak hours (8,9,17,18,19) should have higher demand than overnight
        peak_demand = sum(metrics.hourly_demand.get(h, 0) for h in [8, 9, 17, 18, 19])
        night_demand = sum(metrics.hourly_demand.get(h, 0) for h in [0, 1, 2, 3, 4])
        assert peak_demand > night_demand

    def test_longer_sim_more_evs(self):
        m_short = SimulationEngine(config=SimulationConfig(simulation_duration_hours=4, seed=42)).run()
        m_long = SimulationEngine(config=SimulationConfig(simulation_duration_hours=24, seed=42)).run()
        assert m_long.total_evs > m_short.total_evs


# ── Policy Tests ──────────────────────────────────────────────────────────────

class TestPolicies:
    def _setup(self):
        stations = {
            "near": ChargingStation(
                id="near", name="Near", location=Location(1, 1),
                station_type=StationType.DCFAST, num_chargers=2,
                charge_rate_kw=50, price_per_kwh=0.30,
            ),
            "far": ChargingStation(
                id="far", name="Far", location=Location(40, 40),
                station_type=StationType.SUPERCHARGER, num_chargers=10,
                charge_rate_kw=150, price_per_kwh=0.35,
            ),
        }
        ev = EVehicle(
            id="test", location=Location(0, 0),
            battery_level=0.2, battery_capacity_kwh=60,
        )
        return ev, stations

    def test_nearest_picks_closest(self):
        ev, stations = self._setup()
        result = nearest_station_policy(ev, stations, 0)
        assert result == "near"

    def test_optimized_considers_congestion(self):
        ev, stations = self._setup()
        # Make the near station very congested
        for i in range(10):
            stations["near"].queue.append(f"ev_{i}")
        stations["near"].active_chargers = {"a": 60, "b": 60}

        result = optimized_policy(ev, stations, 0)
        # Should prefer the far but uncongested station
        assert result == "far"


class TestComparePolicies:
    def test_comparison_returns_valid(self):
        cfg = SimulationConfig(simulation_duration_hours=4, seed=42)
        result = compare_policies(cfg)

        assert "baseline" in result
        assert "optimized" in result
        assert "improvements" in result
        assert result["baseline"]["total_evs"] > 0
        assert result["optimized"]["total_evs"] > 0

    def test_optimized_not_worse(self):
        cfg = SimulationConfig(simulation_duration_hours=12, seed=42)
        result = compare_policies(cfg)
        # Optimized should generally not be significantly worse
        # (may be marginally worse on some metrics due to different tradeoffs)
        opt_wait = result["optimized"]["avg_wait_time_min"]
        base_wait = result["baseline"]["avg_wait_time_min"]
        # Allow 50% tolerance since it's heuristic
        # If both are zero (no congestion), that's fine
        if base_wait == 0:
            assert opt_wait == 0
        else:
            assert opt_wait < base_wait * 1.5


# ── Demand Predictor Tests ────────────────────────────────────────────────────

class TestDemandPredictor:
    def _train_predictor(self):
        predictor = DemandPredictor()
        hourly = {h: max(1, int(10 * (1 + np.sin(np.pi * h / 12)))) for h in range(24)}
        zones = {"zone_0": 30, "zone_1": 25, "zone_2": 20, "zone_3": 15}
        summary = predictor.train(hourly, zones)
        return predictor, summary

    def test_train_returns_summary(self):
        _, summary = self._train_predictor()
        assert "feature_importances" in summary
        assert "cv_r2_mean" in summary
        assert summary["n_samples"] > 0

    def test_predict_after_train(self):
        predictor, _ = self._train_predictor()
        preds = predictor.predict([8, 12, 22], ["zone_0", "zone_1", "zone_2"])
        assert len(preds) == 3
        assert all(p >= 0 for p in preds)

    def test_heatmap_shape(self):
        predictor, _ = self._train_predictor()
        heatmap = predictor.predict_heatmap(["zone_0", "zone_1"])
        assert len(heatmap["hours"]) == 24
        assert len(heatmap["zones"]) == 2
        for zone in heatmap["zones"]:
            assert len(heatmap["demand_matrix"][zone]) == 24

    def test_explain(self):
        predictor, _ = self._train_predictor()
        exp = predictor.explain()
        assert "top_features" in exp
        assert "interpretation" in exp

    def test_predict_before_train_raises(self):
        predictor = DemandPredictor()
        with pytest.raises(RuntimeError):
            predictor.predict([8], ["zone_0"])


# ── Infrastructure Planner Tests ──────────────────────────────────────────────

class TestInfrastructurePlanner:
    def _setup_planner(self):
        cfg = SimulationConfig(simulation_duration_hours=12, seed=42)
        result = compare_policies(cfg)
        stations = generate_stations(cfg)
        planner = InfrastructurePlanner(
            stations=stations,
            zone_demand=result["optimized_zone_demand"],
            hourly_demand=result["optimized_hourly_demand"],
            ev_records=result["optimized_ev_records"],
            grid_size=cfg.grid_size_km,
        )
        return planner

    def test_coverage_analysis(self):
        planner = self._setup_planner()
        coverage = planner.analyze_coverage()
        assert "coverage_grid" in coverage
        assert "avg_coverage_distance_km" in coverage

    def test_zone_analysis(self):
        planner = self._setup_planner()
        zones = planner.analyze_demand_zones()
        assert len(zones) > 0

    def test_clusters(self):
        planner = self._setup_planner()
        clusters = planner.identify_clusters()
        assert "clusters" in clusters

    def test_recommendations(self):
        planner = self._setup_planner()
        recs = planner.recommend_new_stations()
        assert isinstance(recs, list)

    def test_full_report(self):
        planner = self._setup_planner()
        report = planner.full_report()
        assert "coverage_analysis" in report
        assert "zone_analysis" in report
        assert "recommendations" in report
        assert "summary" in report


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
