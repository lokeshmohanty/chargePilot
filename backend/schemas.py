"""Pydantic schemas for API request/response models."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class LocationInput(BaseModel):
    x: float = Field(..., ge=0, le=100, description="X coordinate in km")
    y: float = Field(..., ge=0, le=100, description="Y coordinate in km")


class RecommendRequest(BaseModel):
    location: LocationInput
    battery_level: float = Field(..., ge=0.0, le=1.0, description="Battery level (0-1)")
    battery_capacity_kwh: float = Field(default=60.0, ge=20, le=200)
    destination: Optional[LocationInput] = None


class StationResponse(BaseModel):
    id: str
    name: str
    location: LocationInput
    station_type: str
    available_chargers: int
    total_chargers: int
    queue_length: int
    estimated_wait_min: float
    price_per_kwh: float
    distance_km: float
    zone: str
    score: float = 0.0
    explanation: str = ""


class RecommendResponse(BaseModel):
    top_stations: list[StationResponse]
    battery_level: float
    energy_needed_kwh: float
    explanation: str


class SimulationRequest(BaseModel):
    duration_hours: float = Field(default=24.0, ge=1, le=168)
    num_stations: int = Field(default=15, ge=5, le=50)
    base_arrival_rate: float = Field(default=3.0, ge=0.5, le=20)
    peak_multiplier: float = Field(default=3.0, ge=1.0, le=10.0)
    seed: int = Field(default=42)


class ComparisonResponse(BaseModel):
    baseline: dict
    optimized: dict
    improvements: dict


class PredictionRequest(BaseModel):
    hours: list[int]
    zones: list[str]


class PlanningResponse(BaseModel):
    coverage_analysis: dict
    zone_analysis: dict
    demand_clusters: dict
    peak_demand_analysis: dict
    recommendations: list[dict]
    summary: dict
