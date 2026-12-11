"""Контракт S03: обязательное расстояние может быть явно неизвестным (null)."""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    # Нет default=None: отсутствие ключа остаётся нарушением контракта.
    distance_km: float | None = Field(strict=True, ge=0, le=200,
                                     description="Расстояние, км; null — запасной ответ; ноль допустим")
    hour: int = Field(strict=True, ge=0, le=23)
    pickup_area: Literal["north", "center", "south"]
    aggregator: Literal["A", "B", "C"]
    request_id: str | None = Field(default=None, min_length=1, max_length=64,
                                   pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


class PredictionResponse(BaseModel):
    request_id: str
    eta_min: float
    model_version: str
    code_version: str
    data_version: str
    fallback_used: bool = False
