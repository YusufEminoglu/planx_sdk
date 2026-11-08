# -*- coding: utf-8 -*-
"""Small, dependency-free EPW climate reader for microclimate tools."""

from __future__ import annotations

import csv
import math
from typing import Any, Sequence


def read_epw(path: str) -> dict[str, Any]:
    """Read hourly EPW weather and return monthly screening summaries."""
    ghi_sum = [0.0] * 12
    temperatures: list[list[float]] = [[] for _ in range(12)]
    winds: list[list[float]] = [[] for _ in range(12)]
    rows = 0
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        for _ in range(8):
            next(reader, None)
        for row in reader:
            if len(row) < 23:
                continue
            try:
                month = int(row[1])
                temperature = float(row[6])
                ghi = float(row[13])
                wind = float(row[21])
            except (TypeError, ValueError):
                continue
            if not 1 <= month <= 12:
                continue
            m = month - 1
            if math.isfinite(ghi) and 0.0 <= ghi < 9999.0:
                ghi_sum[m] += ghi / 1000.0
            if math.isfinite(temperature) and temperature < 99.0:
                temperatures[m].append(temperature)
            if math.isfinite(wind) and wind < 99.0:
                winds[m].append(wind)
            rows += 1
    if rows < 24:
        raise ValueError("EPW contains fewer than 24 usable hourly records.")
    return {
        "hours": rows,
        "monthly_ghi": ghi_sum,
        "monthly_temperature": [sum(t) / len(t) if t else float("nan") for t in temperatures],
        "monthly_wind": [sum(w) / len(w) if w else float("nan") for w in winds],
    }


def monthly_solar_factors(
    epw_summary: dict[str, Any], clear_sky_monthly: Sequence[float]
) -> list[float]:
    """Measured GHI / clear-sky horizontal irradiation per month."""
    observed = epw_summary["monthly_ghi"]
    if len(observed) != len(clear_sky_monthly):
        raise ValueError("EPW and modeled monthly series must have equal length.")
    return [
        max(0.0, float(obs)) / max(float(clear), 1e-9)
        for obs, clear in zip(observed, clear_sky_monthly)
    ]
