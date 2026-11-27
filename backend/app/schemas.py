"""Pydantic request/response schemas."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from .knowledge import CROPS, IRRIGATION_TYPES

CropName = Literal[tuple(CROPS)]  # type: ignore[valid-type]
IrrigationName = Literal[tuple(IRRIGATION_TYPES)]  # type: ignore[valid-type]


class FarmInput(BaseModel):
    """Structured farm record (paper Table I). No name / address fields on purpose."""

    crop: CropName
    soil_ph: float = Field(ge=3.5, le=10.0)
    nitrogen: float = Field(ge=0, le=1000, description="Available N, kg/ha")
    phosphorus: float = Field(ge=0, le=300, description="Available P, kg/ha")
    potassium: float = Field(ge=0, le=1500, description="Available K, kg/ha")
    rainfall_mm: float = Field(ge=0, le=6000, description="Season rainfall, mm")
    temperature_c: float = Field(ge=0, le=50, description="Mean season temperature, deg C")
    humidity_pct: float = Field(ge=0, le=100)
    irrigation: IrrigationName = "rainfed"
    area_acres: float = Field(gt=0, le=5000)
    sowing_month: int = Field(ge=1, le=12)
    prev_yield_1: Optional[float] = Field(default=None, ge=0, description="Last season yield, t/ha")
    prev_yield_2: Optional[float] = Field(default=None, ge=0, description="Yield 2 seasons ago, t/ha")


class PredictRequest(BaseModel):
    farm: FarmInput
    lang: Literal["en", "te"] = "en"
    explain: bool = True


class ShapItem(BaseModel):
    feature: str
    label: str
    value: Optional[str] = None
    shap_t_ha: float


class TopK(BaseModel):
    key: str
    name: str
    probability: float
