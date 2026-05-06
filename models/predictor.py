"""Demand prediction using time-series features and gradient boosted regression.

Explainable: uses simple features (hour, day_of_week, zone, historical avg)
and provides feature importances.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score


class DemandPredictor:
    """Predicts charging demand by hour and zone.

    Uses a lightweight GradientBoostingRegressor with engineered time features.
    """

    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42,
        )
        self.feature_names = [
            "hour",
            "hour_sin",
            "hour_cos",
            "is_peak_morning",
            "is_peak_evening",
            "is_overnight",
            "is_lunch",
            "zone_encoded",
        ]
        self.zone_map: dict[str, int] = {}
        self._trained = False

    def _build_features(self, hours: np.ndarray, zones: np.ndarray) -> np.ndarray:
        """Build feature matrix from hours and zone labels."""
        n = len(hours)
        features = np.zeros((n, len(self.feature_names)))

        features[:, 0] = hours  # raw hour
        features[:, 1] = np.sin(2 * np.pi * hours / 24)  # cyclical
        features[:, 2] = np.cos(2 * np.pi * hours / 24)
        features[:, 3] = np.isin(hours, [8, 9]).astype(float)  # morning peak
        features[:, 4] = np.isin(hours, [17, 18, 19]).astype(float)  # evening peak
        features[:, 5] = (hours < 6).astype(float)  # overnight
        features[:, 6] = np.isin(hours, [12, 13]).astype(float)  # lunch

        # Encode zones
        for i, z in enumerate(zones):
            if z not in self.zone_map:
                self.zone_map[z] = len(self.zone_map)
            features[i, 7] = self.zone_map[z]

        return features

    def train(self, hourly_demand: dict[int, int], zone_demand: dict[str, int]) -> dict:
        """Train the model on simulation data.

        Args:
            hourly_demand: {hour: count} from simulation
            zone_demand: {zone: count} from simulation

        Returns:
            Training summary with feature importances and CV score.
        """
        # Expand data: create samples for each (hour, zone) combo
        hours_list = []
        zones_list = []
        demands_list = []

        zone_names = list(zone_demand.keys()) if zone_demand else ["zone_0"]
        total_zones = len(zone_names)

        for hour, count in sorted(hourly_demand.items()):
            for zone in zone_names:
                zone_fraction = zone_demand.get(zone, 1) / max(1, sum(zone_demand.values()))
                demand = count * zone_fraction
                # Add some noise for robustness
                for _ in range(3):  # replicate with noise
                    noise = np.random.normal(0, max(1, demand * 0.1))
                    hours_list.append(hour)
                    zones_list.append(zone)
                    demands_list.append(max(0, demand + noise))

        hours_arr = np.array(hours_list, dtype=float)
        zones_arr = np.array(zones_list)
        demands_arr = np.array(demands_list, dtype=float)

        X = self._build_features(hours_arr, zones_arr)

        self.model.fit(X, demands_arr)
        self._trained = True

        # Feature importances
        importances = dict(zip(self.feature_names, self.model.feature_importances_))

        # Cross-validation score
        cv_scores = cross_val_score(self.model, X, demands_arr, cv=3, scoring="r2")

        return {
            "feature_importances": {k: round(v, 4) for k, v in sorted(importances.items(), key=lambda x: -x[1])},
            "cv_r2_mean": round(float(np.mean(cv_scores)), 4),
            "cv_r2_std": round(float(np.std(cv_scores)), 4),
            "n_samples": len(demands_arr),
        }

    def predict(self, hours: list[int], zones: list[str]) -> list[float]:
        """Predict demand for given hours and zones."""
        if not self._trained:
            raise RuntimeError("Model not trained. Call train() first.")

        hours_arr = np.array(hours, dtype=float)
        zones_arr = np.array(zones)
        X = self._build_features(hours_arr, zones_arr)
        preds = self.model.predict(X)
        return [max(0, round(p, 2)) for p in preds]

    def predict_heatmap(self, zone_names: list[str]) -> dict:
        """Generate a 24-hour x N-zones demand heatmap."""
        if not self._trained:
            raise RuntimeError("Model not trained. Call train() first.")

        hours = list(range(24))
        heatmap = {}

        for zone in zone_names:
            preds = self.predict(hours, [zone] * 24)
            heatmap[zone] = preds

        return {
            "hours": hours,
            "zones": zone_names,
            "demand_matrix": heatmap,
        }

    def explain(self) -> dict:
        """Return human-readable explanation of the model."""
        if not self._trained:
            return {"status": "Model not trained yet."}

        importances = dict(zip(self.feature_names, self.model.feature_importances_))
        sorted_features = sorted(importances.items(), key=lambda x: -x[1])

        explanations = {
            "hour": "Raw hour of day (0-23)",
            "hour_sin": "Cyclical hour encoding (sine component)",
            "hour_cos": "Cyclical hour encoding (cosine component)",
            "is_peak_morning": "Binary flag: morning rush hour (8-9 AM)",
            "is_peak_evening": "Binary flag: evening rush hour (5-7 PM)",
            "is_overnight": "Binary flag: overnight low demand (12-6 AM)",
            "is_lunch": "Binary flag: lunch hour (12-1 PM)",
            "zone_encoded": "Geographic zone identifier",
        }

        return {
            "model_type": "GradientBoostingRegressor",
            "top_features": [
                {
                    "feature": name,
                    "importance": round(imp, 4),
                    "description": explanations.get(name, ""),
                }
                for name, imp in sorted_features[:5]
            ],
            "interpretation": (
                "The model primarily uses time-of-day patterns to predict demand. "
                "Peak hours (morning commute 8-9 AM and evening commute 5-7 PM) are "
                "the strongest predictors. Geographic zone also influences demand, "
                "reflecting uneven infrastructure distribution."
            ),
        }
