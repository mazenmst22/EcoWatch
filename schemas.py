from typing import List, Optional, Tuple
from pydantic import BaseModel, Field


class DetectedRegion(BaseModel):
    region_id: str
    category: str = "new_illegal_dumping_site"
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_px: Tuple[int, int, int, int]
    polygon_px: List[Tuple[int, int]]
    area_px: float
    area_m2: float
    centroid_px: Tuple[float, float]
    centroid_latlon: Optional[Tuple[float, float]] = None
    polygon_latlon: Optional[List[Tuple[float, float]]] = None


class GeoMetadata(BaseModel):
    center_lat: float
    center_lon: float
    gsd_meters_per_px: float
    bbox_latlon: Tuple[float, float, float, float]
    crs: str = "EPSG:4326"
    source: str = "aerial_drone_or_satellite"


class InvestigationFinding(BaseModel):
    likely_cause: str
    environmental_risk_type: str
    evidence_summary: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_used: str


class PriorityAssessment(BaseModel):
    urgency_score: int = Field(..., ge=1, le=100)
    priority_level: str
    factors: List[str]
    recommended_sla_hours: int
