"""Infrastructure planning: identifies high-demand zones, underserved regions,
and recommends new station locations with required capacity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans

from simulation.models import ChargingStation, Location


@dataclass
class StationRecommendation:
    """A recommended new station location."""
    location: Location
    zone: str
    recommended_chargers: int
    station_type: str
    estimated_daily_demand: float
    reason: str


class InfrastructurePlanner:
    """Analyzes demand patterns and existing infrastructure to recommend improvements."""

    def __init__(
        self,
        stations: dict[str, ChargingStation],
        zone_demand: dict[str, int],
        hourly_demand: dict[int, int],
        ev_records: list[dict],
        grid_size: float = 50.0,
    ):
        self.stations = stations
        self.zone_demand = zone_demand
        self.hourly_demand = hourly_demand
        self.ev_records = ev_records
        self.grid_size = grid_size

    def analyze_coverage(self) -> dict:
        """Analyze geographic coverage gaps."""
        # Create a grid of points and find the nearest station to each
        resolution = 10  # 10x10 grid
        coverage_map = np.zeros((resolution, resolution))
        gap_locations = []

        for i in range(resolution):
            for j in range(resolution):
                x = (i + 0.5) * self.grid_size / resolution
                y = (j + 0.5) * self.grid_size / resolution
                point = Location(x, y)

                min_dist = float("inf")
                for station in self.stations.values():
                    d = point.distance_to(station.location)
                    if d < min_dist:
                        min_dist = d

                coverage_map[j, i] = min_dist

                # If nearest station is > 15km, it's a gap
                if min_dist > 15:
                    gap_locations.append({"x": x, "y": y, "nearest_station_km": round(min_dist, 2)})

        return {
            "coverage_grid": coverage_map.tolist(),
            "gap_locations": gap_locations,
            "avg_coverage_distance_km": round(float(np.mean(coverage_map)), 2),
            "max_coverage_distance_km": round(float(np.max(coverage_map)), 2),
        }

    def analyze_demand_zones(self) -> dict:
        """Identify high-demand vs underserved zones."""
        zone_analysis = {}
        total_demand = sum(self.zone_demand.values()) or 1

        for zone, demand in self.zone_demand.items():
            # Count stations in this zone
            zone_stations = [s for s in self.stations.values() if s.zone == zone]
            total_chargers = sum(s.num_chargers for s in zone_stations)
            demand_fraction = demand / total_demand

            zone_analysis[zone] = {
                "total_demand": demand,
                "demand_fraction": round(demand_fraction, 3),
                "num_stations": len(zone_stations),
                "total_chargers": total_chargers,
                "demand_per_charger": round(demand / max(1, total_chargers), 2),
                "status": (
                    "overloaded" if demand / max(1, total_chargers) > 5
                    else "balanced" if demand / max(1, total_chargers) > 2
                    else "underutilized"
                ),
            }

        return zone_analysis

    def identify_clusters(self, n_clusters: int = 5) -> dict:
        """Use KMeans to find demand hotspots from EV arrival locations."""
        if not self.ev_records:
            return {"clusters": [], "message": "No EV records available."}

        # We don't have EV locations in records, so use station locations
        # weighted by their assigned demand
        points = []
        for record in self.ev_records:
            station_id = record.get("station")
            if station_id and station_id in self.stations:
                s = self.stations[station_id]
                points.append([s.location.x, s.location.y])

        if len(points) < n_clusters:
            n_clusters = max(1, len(points))

        X = np.array(points)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans.fit(X)

        clusters = []
        for i, center in enumerate(kmeans.cluster_centers_):
            count = int(np.sum(kmeans.labels_ == i))
            clusters.append({
                "cluster_id": i,
                "center_x": round(float(center[0]), 2),
                "center_y": round(float(center[1]), 2),
                "ev_count": count,
                "demand_intensity": round(count / len(points) * 100, 1),
            })

        # Sort by demand
        clusters.sort(key=lambda c: -c["ev_count"])

        return {
            "clusters": clusters,
            "n_clusters": n_clusters,
            "total_points": len(points),
        }

    def recommend_new_stations(self, max_recommendations: int = 5) -> list[dict]:
        """Recommend new station locations based on analysis."""
        coverage = self.analyze_coverage()
        zone_analysis = self.analyze_demand_zones()
        clusters = self.identify_clusters()

        recommendations = []

        # 1. Coverage gaps: recommend stations in areas far from existing ones
        for gap in coverage["gap_locations"][:3]:
            # Find which zone this belongs to
            gx, gy = gap["x"], gap["y"]
            zone_idx = int(gx / (self.grid_size / 2)) + int(gy / (self.grid_size / 2)) * 2
            zone = f"zone_{min(zone_idx, 3)}"

            recommendations.append({
                "location": {"x": gx, "y": gy},
                "zone": zone,
                "recommended_chargers": 6,
                "station_type": "DC_Fast",
                "estimated_daily_demand": 15,
                "reason": f"Coverage gap: nearest existing station is {gap['nearest_station_km']}km away",
                "priority": "high",
            })

        # 2. Overloaded zones: recommend additional capacity
        for zone, analysis in zone_analysis.items():
            if analysis["status"] == "overloaded":
                # Place new station near the zone center
                zone_stations = [s for s in self.stations.values() if s.zone == zone]
                if zone_stations:
                    avg_x = np.mean([s.location.x for s in zone_stations])
                    avg_y = np.mean([s.location.y for s in zone_stations])
                    # Offset slightly to avoid overlap
                    offset = self.grid_size * 0.05
                    recommendations.append({
                        "location": {"x": round(avg_x + offset, 2), "y": round(avg_y + offset, 2)},
                        "zone": zone,
                        "recommended_chargers": 10,
                        "station_type": "Supercharger",
                        "estimated_daily_demand": analysis["demand_per_charger"] * 10,
                        "reason": f"Zone '{zone}' is overloaded ({analysis['demand_per_charger']:.1f} demand/charger)",
                        "priority": "high",
                    })

        # 3. High-demand clusters without nearby stations
        for cluster in clusters.get("clusters", [])[:3]:
            cx, cy = cluster["center_x"], cluster["center_y"]
            # Check if there's already a station nearby
            min_dist = min(
                (Location(cx, cy).distance_to(s.location) for s in self.stations.values()),
                default=float("inf"),
            )
            if min_dist > 8:  # No station within 8km of cluster center
                recommendations.append({
                    "location": {"x": cx, "y": cy},
                    "zone": f"zone_{int(cx / (self.grid_size / 2)) + int(cy / (self.grid_size / 2)) * 2}",
                    "recommended_chargers": 8,
                    "station_type": "DC_Fast",
                    "estimated_daily_demand": cluster["ev_count"],
                    "reason": f"Demand hotspot with {cluster['ev_count']} EVs, nearest station {min_dist:.1f}km away",
                    "priority": "medium",
                })

        # Deduplicate by proximity (merge recommendations < 5km apart)
        merged = []
        for rec in recommendations:
            too_close = False
            for existing in merged:
                dx = rec["location"]["x"] - existing["location"]["x"]
                dy = rec["location"]["y"] - existing["location"]["y"]
                if math.sqrt(dx**2 + dy**2) < 5:
                    too_close = True
                    # Upgrade capacity
                    existing["recommended_chargers"] = max(
                        existing["recommended_chargers"],
                        rec["recommended_chargers"],
                    )
                    break
            if not too_close:
                merged.append(rec)

        return merged[:max_recommendations]

    def full_report(self) -> dict:
        """Generate a comprehensive infrastructure planning report."""
        coverage = self.analyze_coverage()
        zone_analysis = self.analyze_demand_zones()
        clusters = self.identify_clusters()
        recommendations = self.recommend_new_stations()

        # Peak hours analysis
        peak_demand = {}
        if self.hourly_demand:
            sorted_hours = sorted(self.hourly_demand.items(), key=lambda x: -x[1])
            peak_demand = {
                "peak_hours": [{"hour": h, "demand": d} for h, d in sorted_hours[:5]],
                "off_peak_hours": [{"hour": h, "demand": d} for h, d in sorted_hours[-5:]],
                "total_daily_demand": sum(self.hourly_demand.values()),
            }

        return {
            "coverage_analysis": coverage,
            "zone_analysis": zone_analysis,
            "demand_clusters": clusters,
            "peak_demand_analysis": peak_demand,
            "recommendations": recommendations,
            "summary": {
                "total_existing_stations": len(self.stations),
                "total_existing_chargers": sum(s.num_chargers for s in self.stations.values()),
                "recommended_new_stations": len(recommendations),
                "recommended_new_chargers": sum(r["recommended_chargers"] for r in recommendations),
                "coverage_gap_areas": len(coverage.get("gap_locations", [])),
            },
        }
