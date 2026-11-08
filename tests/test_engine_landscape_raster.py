# -*- coding: utf-8 -*-
"""Hand-checked tests for the raster, areal and diagnostics engines of 2.29.0.

Covers ``planx.engine.landscape`` (FRAGSTATS metrics), ``costdistance``
(least-cost paths and corridors), ``interpolation`` (areal / dasymetric),
``uncertainty`` (Monte Carlo and calibration diagnostics) and ``weather``
(EPW climate summaries).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from planx.engine import costdistance, interpolation, landscape, uncertainty, weather

# --------------------------------------------------------------------------- #
# Landscape metrics
# --------------------------------------------------------------------------- #


def test_landscape_two_by_two_by_hand() -> None:
    classes = np.array([[1, 1], [2, 2]])
    valid = np.ones((2, 2), dtype=bool)
    rows, land, patches = landscape.metrics(classes, valid, cell_m=10.0)
    one = rows[0]
    assert one["class"] == 1
    assert math.isclose(one["CA"], 0.02)  # 2 cells x 100 m2 = 0.02 ha
    assert one["PLAND"] == 50.0 and one["NP"] == 1
    assert math.isclose(one["TE"], 20.0)  # two class-boundary cell edges x 10 m
    assert math.isclose(one["ED"], 20.0 / 0.04)
    assert math.isclose(one["SHAPE_MN"], 0.25 * 6 / math.sqrt(2))
    assert one["AI"] == 100.0
    assert land["NP"] == 2 and land["PR"] == 2
    assert math.isclose(land["SHDI"], math.log(2)) and math.isclose(land["SHEI"], 1.0)
    assert math.isclose(land["SIDI"], 0.5)
    # every class has equal like/unlike adjacency shares -> contagion 0
    assert math.isclose(land["CONTAG"], 0.0, abs_tol=1e-12)
    assert patches["cells"].tolist() == [2, 2]


def test_landscape_helpers() -> None:
    assert [landscape.max_like_adjacencies(a) for a in (0, 1, 4, 5, 6, 7)] == [0, 0, 4, 5, 7, 8]
    labels = np.zeros((3, 3), dtype=np.int64)
    assert landscape.core_cells(labels, 1).sum() == 1  # only the centre survives one erosion
    assert landscape.patch_perimeters(labels).tolist() == [12]
    rng = np.random.default_rng(5)
    grid = rng.integers(0, 3, size=(12, 12))
    valid = rng.random((12, 12)) > 0.1
    for rule in (4, 8):
        a = landscape.label_patches(grid, valid, rule, use_scipy=True)
        b = landscape.label_patches(grid, valid, rule, use_scipy=False)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[2], b[2])
    # 4-neighbour rule splits a diagonal pair, 8-neighbour joins it
    diag = np.array([[1, 0], [0, 1]])
    mask = diag == 1
    assert len(landscape.label_patches(diag, mask, 4)[2]) == 2
    assert len(landscape.label_patches(diag, mask, 8)[2]) == 1
    assert landscape.contagion(np.ones((2, 2)), np.ones((2, 2), bool)) is None
    with pytest.raises(ValueError):
        landscape.metrics(np.ones((2, 2)), np.zeros((2, 2), bool), 10.0)


# --------------------------------------------------------------------------- #
# Cost distance and corridors
# --------------------------------------------------------------------------- #


def test_cost_distance_rook_and_diagonal() -> None:
    cost, pred = costdistance.cost_distance(np.ones((1, 3)), np.array([[True, False, False]]), 10.0)
    assert np.allclose(cost, [[0.0, 10.0, 20.0]])
    assert costdistance.trace_path(pred, 2) == [0, 1, 2]
    # trapezoid rule: crossing from resistance 1 into 3 costs (1 + 3) / 2 per metre
    cost, _ = costdistance.cost_distance(np.array([[1.0, 3.0]]), np.array([0]), 1.0, rule=4)
    assert np.allclose(cost, [[0.0, 2.0]])
    cost, _ = costdistance.cost_distance(np.ones((2, 2)), np.array([0]), 10.0, rule=8)
    assert math.isclose(cost[1, 1], 10.0 * math.sqrt(2.0))
    cost4, _ = costdistance.cost_distance(np.ones((2, 2)), np.array([0]), 10.0, rule=4)
    assert math.isclose(cost4[1, 1], 20.0)


def test_cost_distance_barrier_and_backends() -> None:
    res = np.array([[1.0, np.nan, 1.0], [1.0, np.nan, 1.0], [1.0, 1.0, 1.0]])
    src = np.zeros((3, 3), dtype=bool)
    src[0, 0] = True
    fast, _ = costdistance.cost_distance(res, src, 1.0, use_scipy=True)
    slow, _ = costdistance.cost_distance(res, src, 1.0, use_scipy=False)
    assert np.allclose(fast, slow, equal_nan=True)
    assert np.isinf(fast[0, 1])  # nodata is a barrier
    # around the wall: down 2 (rook), diagonal, diagonal up
    assert math.isclose(fast[0, 2], 2.0 + 2.0 * math.sqrt(2.0))
    with pytest.raises(ValueError):
        costdistance.cost_distance(res, np.array([1]), 1.0)


def test_corridor() -> None:
    res = np.ones((1, 5))
    a, _ = costdistance.cost_distance(res, np.array([0]), 1.0)
    b, _ = costdistance.cost_distance(res, np.array([4]), 1.0)
    norm, best = costdistance.corridor(a, b)
    assert best == 4.0
    assert np.allclose(norm, 0.0)  # every cell lies on the only path
    with pytest.raises(ValueError):
        costdistance.corridor(np.full((1, 2), np.inf), np.full((1, 2), np.inf))


# --------------------------------------------------------------------------- #
# Areal interpolation
# --------------------------------------------------------------------------- #


def test_areal_interpolation_extensive_and_intensive() -> None:
    # one source of area 100 with 50 people split 30 / 70 between two targets
    vals, info = interpolation.interpolate([(0, 0, 30.0), (0, 1, 70.0)], [50.0], 2, [100.0])
    assert np.allclose(vals, [15.0, 35.0])
    assert np.allclose(info["covered_share"], [1.0])
    assert math.isclose(interpolation.expected_total([50.0], info["covered_share"]), 50.0)
    # two rate sources overlapping one target by 1 and 3 units -> area-weighted mean
    rates, _ = interpolation.interpolate(
        [(0, 0, 1.0), (1, 0, 3.0)], [10.0, 20.0], 1, [1.0, 3.0], kind="intensive"
    )
    assert np.allclose(rates, [17.5])
    with pytest.raises(ValueError):
        interpolation.interpolate([(0, 0, 1.0)], [1.0], 1, [1.0], kind="weird")


def test_dasymetric_interpolation() -> None:
    pairs = [(0, 0, 50.0), (0, 1, 50.0), (1, 1, 10.0)]
    # source 0: all of its residential land (8) is in target 1; source 1 has none
    vals, info = interpolation.interpolate(
        pairs,
        [100.0, 40.0],
        2,
        [100.0, 10.0],
        weight_area=np.array([0.0, 8.0, 0.0]),
        source_weight=np.array([8.0, 0.0]),
    )
    assert np.allclose(vals, [0.0, 140.0])
    assert info["fallback"] == [1]
    total = interpolation.expected_total(
        [100.0, 40.0],
        info["covered_share"],
        source_weight=np.array([8.0, 0.0]),
        pairs=pairs,
        weight_area=np.array([0.0, 8.0, 0.0]),
    )
    assert math.isclose(total, 140.0)
    with pytest.raises(ValueError):
        interpolation.interpolate(pairs, [1.0, 1.0], 2, [1.0, 1.0], weight_area=np.zeros(3))


# --------------------------------------------------------------------------- #
# Uncertainty diagnostics
# --------------------------------------------------------------------------- #


def test_validation_metrics_by_hand() -> None:
    out = uncertainty.validation_metrics([1.0, 2.0, 3.0, np.nan], [1.0, 2.0, 4.0, 9.0])
    assert out["n"] == 3
    assert math.isclose(out["mae"], 1 / 3) and math.isclose(out["bias"], 1 / 3)
    assert math.isclose(out["rmse"], math.sqrt(1 / 3))
    assert math.isclose(out["r2"], 0.5)  # 1 - SSE 1 / SST 2
    with pytest.raises(ValueError):
        uncertainty.validation_metrics([np.nan], [1.0])


def test_summaries_and_tornado() -> None:
    s = uncertainty.summarize_samples(np.arange(101.0))
    assert s["mean"] == 50.0 and s["p05"] == 5.0 and s["p50"] == 50.0 and s["p95"] == 95.0
    rows = uncertainty.tornado(10.0, [9.0, 5.0], [11.0, 20.0], ["a", "b"])
    assert [r["parameter"] for r in rows] == ["b", "a"] and rows[0]["swing"] == 15.0


def test_rank_stability_with_a_dominant_alternative() -> None:
    def rank(snapshots: dict, weights: dict) -> dict:
        score = {
            name: sum(weights[k] * v for k, v in vals.items()) for name, vals in snapshots.items()
        }
        order = sorted(score, key=lambda n: -score[n])
        return {
            "metrics": [{"key": k} for k in weights],
            "scenarios": [{"name": n, "rank": i + 1} for i, n in enumerate(order)],
        }

    snaps = {"A": {"x": 10.0, "y": 10.0}, "B": {"x": 1.0, "y": 1.0}}
    out = uncertainty.rank_stability(rank, snaps, {"x": 1.0, "y": 1.0}, simulations=50)
    assert out["scenarios"]["A"]["p_best"] == 1.0
    assert out["scenarios"]["B"]["mean_rank"] == 2.0 and out["scenarios"]["B"]["rank_std"] == 0.0


# --------------------------------------------------------------------------- #
# EPW weather
# --------------------------------------------------------------------------- #


def _epw_row(month: int, temp: float, ghi: float, wind: float) -> str:
    fields = ["0"] * 35
    fields[0], fields[1] = "2020", str(month)
    fields[6], fields[13], fields[21] = str(temp), str(ghi), str(wind)
    return ",".join(fields)


def test_read_epw_monthly_summaries(tmp_path: Path) -> None:
    lines = [f"HEADER{i}" for i in range(8)]
    lines += [_epw_row(1, 10.0, 500.0, 3.0) for _ in range(24)]
    lines += [_epw_row(2, 20.0, 1000.0, 99.9) for _ in range(24)]
    lines += ["2020,2,1"]  # short row ignored
    path = tmp_path / "site.epw"
    path.write_text("\n".join(lines), encoding="utf-8")
    out = weather.read_epw(str(path))
    assert out["hours"] == 48
    assert math.isclose(out["monthly_ghi"][0], 12.0) and math.isclose(out["monthly_ghi"][1], 24.0)
    assert out["monthly_temperature"][0] == 10.0 and out["monthly_temperature"][1] == 20.0
    assert out["monthly_wind"][0] == 3.0 and math.isnan(out["monthly_wind"][1])  # 99.9 = missing
    assert math.isnan(out["monthly_temperature"][5])
    factors = weather.monthly_solar_factors(out, [24.0, 24.0] + [1.0] * 10)
    assert factors[:3] == [0.5, 1.0, 0.0]
    with pytest.raises(ValueError):
        weather.monthly_solar_factors(out, [1.0])
    short = tmp_path / "short.epw"
    short.write_text("\n".join(lines[:20]), encoding="utf-8")
    with pytest.raises(ValueError):
        weather.read_epw(str(short))
