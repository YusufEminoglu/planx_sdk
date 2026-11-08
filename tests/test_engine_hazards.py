# -*- coding: utf-8 -*-
"""Tests for the seismic hazard chain added in 2.29.0.

Covers ``planx.engine.gmpe`` (ASB2014 ground motion), ``fragility`` (Hazus
equivalent-PGA damage states), ``impact`` (Hazus casualties and shelter),
``liquefaction`` (Zhu et al. 2015 and Hazus), ``landslide`` (Jibson 2007 and
Hazus) and the wetness-index functions added to ``hydro``.

``tests/data/asb14_pygmm_reference.json`` holds ASB2014 values computed by
pyGMM ((c) 2016 Albert Kottke, MIT licence), an independent implementation of
the same model; the file records its own source and licence.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

from planx.engine import fragility, gmpe, hydro, impact, landslide, liquefaction

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _one(value: float) -> np.ndarray:
    return np.array([float(value)])


def _gmpe_at(mag: float, dist: float, vs30: float, mech: str = "SS", metric: str = "RJB") -> dict:
    return gmpe.predict(metric, _one(mag), _one(dist), _one(vs30), np.array([mech]))


# --------------------------------------------------------------------------- #
# Ground motion: Akkar, Sandikkaya & Bommer (2014)
# --------------------------------------------------------------------------- #


def test_gmpe_reproduces_independent_pygmm_values() -> None:
    with open(os.path.join(DATA, "asb14_pygmm_reference.json"), encoding="utf-8") as handle:
        ref = json.load(handle)
    assert list(ref["periods"]) == list(gmpe.PERIODS)
    worst = 0.0
    cases = 0
    for case in ref["cases"]:
        for metric, expected in case["metrics"].items():
            out = _gmpe_at(
                case["magnitude"], case["distance_km"], case["vs30"], case["mechanism"], metric
            )
            cases += 1
            worst = max(worst, abs(float(out["pga_g"][0]) / expected["pga_g"] - 1.0))
            worst = max(worst, abs(float(out["pgv_cms"][0]) / expected["pgv_cms"] - 1.0))
            for period, value in zip(ref["periods"], expected["sa_g"]):
                mine = float(out["im"][0, gmpe.period_index(period)])
                worst = max(worst, abs(mine / value - 1.0))
    assert cases == 12
    assert worst < 1e-9


def test_gmpe_site_term_properties() -> None:
    at_ref = _gmpe_at(7.0, 20.0, gmpe.V_REF)
    assert float(at_ref["pga_g"][0]) == float(at_ref["rock_pga_g"][0])
    cap_a, cap_b = _gmpe_at(7.0, 20.0, 1000.0), _gmpe_at(7.0, 20.0, 1200.0)
    assert np.array_equal(cap_a["pga_g"], cap_b["pga_g"])
    assert not cap_a["vs30_capped"][0] and cap_b["vs30_capped"][0]
    mech = {m: float(_gmpe_at(7.0, 20.0, 750.0, m)["pga_g"][0]) for m in gmpe.MECHANISMS}
    assert mech["NS"] < mech["SS"] < mech["RS"]
    assert abs(mech["SS"] - 0.1461) < 5e-5
    # Short-period response peaks near 400 m/s (nonlinear site term); Sa(1 s) is monotone.
    sweep = [150.0, 200.0, 400.0, 750.0, 1000.0]
    pga = [float(_gmpe_at(7.0, 20.0, v)["pga_g"][0]) for v in sweep]
    assert pga[2] == max(pga)
    row = gmpe.period_index(1.0)
    sa1 = [float(_gmpe_at(7.0, 20.0, v)["im"][0, row]) for v in sweep]
    assert all(a > b for a, b in zip(sa1, sa1[1:]))
    # epsilon shifts by whole total sigmas
    up = gmpe.predict("RJB", _one(7.0), _one(20.0), _one(750.0), np.array(["SS"]), epsilon=1.0)
    sigma = gmpe.table("RJB")["sd_total"][gmpe.INDEX_PGA]
    assert math.isclose(float(up["pga_g"][0]), mech["SS"] * math.exp(sigma), rel_tol=1e-12)
    assert all(gmpe.sigma_invariant_worst(m) < 1e-4 for m in gmpe.DISTANCE_METRICS)


def test_gmpe_periods_metrics_and_distances() -> None:
    assert gmpe.parse_periods(" 1.0 , 0.3,1.0 ") == [0.3, 1.0]
    assert gmpe.parse_periods("") == []
    with pytest.raises(ValueError, match="0.32"):
        gmpe.parse_periods("0.33")
    with pytest.raises(ValueError):
        gmpe.parse_periods("soon")
    with pytest.raises(ValueError):
        gmpe.table("Rrup")
    assert gmpe.check_metric("RJB", "fault") is None
    assert "epicentre" in (gmpe.check_metric("Repi", "fault") or "")
    assert all(gmpe.check_metric(m, "point") is None for m in gmpe.DISTANCE_METRICS)

    site = np.array([[0.0, 0.0], [30_000.0, 0.0]])
    point = gmpe.distances("point", site, 1000.0, epicentre_xy=[30_000.0, 40_000.0], depth_km=10.0)
    assert np.allclose(point["Repi"], [50.0, 40.0])
    assert np.allclose(point["Rhypo"], [math.hypot(50, 10), math.hypot(40, 10)])
    assert np.array_equal(point["RJB"], point["Repi"])
    trace = gmpe.distances("fault", site, 1000.0, polylines=[np.array([[0.0, 0.0], [0.0, 1e5]])])
    assert np.allclose(trace["RJB"], [0.0, 30.0])
    with pytest.raises(ValueError):
        gmpe.distances("volcano", site, 1000.0)


def test_gmpe_envelope_flags() -> None:
    assert gmpe.envelope_flags(_one(9.0), _one(500.0), _one(50.0)) == [
        ["mag_above", "dist_above", "vs30_below"]
    ]
    assert gmpe.envelope_flags(_one(7.0), _one(20.0), _one(750.0)) == [[]]
    assert gmpe.envelope_flags(_one(7.0), _one(20.0), _one(750.0), depth_km=40.0) == [
        ["depth_above"]
    ]
    assert len(gmpe.envelope_report(_one(9.0), _one(500.0), _one(50.0))) == 3
    assert gmpe.envelope_report(_one(7.0), _one(20.0), _one(750.0)) == []


# --------------------------------------------------------------------------- #
# Hazus fragility
# --------------------------------------------------------------------------- #


def test_fragility_table_and_classes() -> None:
    table = fragility.HAZUS_EQUIVALENT_PGA_FRAGILITY
    assert set(table) == {"pre", "low", "moderate", "high"}
    assert {len(v) for v in table.values()} == {36}
    assert table["high"]["C1M"] == (0.15, 0.27, 0.73, 1.61)
    assert table["pre"]["C1M"] == (0.09, 0.13, 0.26, 0.43)
    assert math.isclose(
        math.hypot(fragility.HAZUS_PGA_BETA_THRESHOLD, fragility.HAZUS_PGA_BETA_DEMAND),
        0.64,
        abs_tol=0.005,
    )
    assert fragility.design_level([1980, 1990, 2010, 2020, np.nan]).tolist() == [
        "pre",
        "low",
        "moderate",
        "high",
        "high",
    ]
    assert fragility.height_class([2, 5, 9, np.nan]).tolist() == ["L", "M", "H", "M"]
    assert fragility.resolve_building_type("C1", [2, 5, 9]).tolist() == ["C1L", "C1M", "C1H"]
    assert fragility.resolve_building_type(np.array(["RM1", "W1"]), [9, 9]).tolist() == [
        "RM1M",
        "W1",
    ]
    assert fragility.resolve_building_type(np.array(["S1"])).tolist() == ["S1M"]
    with pytest.raises(ValueError):
        fragility.damage_medians("high", "C3L")


def test_fragility_damage_probabilities() -> None:
    z = np.array([-0.5, 0.0, 1.25])
    assert np.allclose(fragility.normal_cdf(z), [0.3085375387259869, 0.5, 0.8943502263331446])
    # At the Complete median the exceedance of Complete is exactly one half.
    probs = fragility.damage_probabilities(1.61, "high", "C1M")
    assert math.isclose(float(probs["complete"]), 0.5)
    total = sum(np.asarray(probs[s]) for s in fragility.DAMAGE_STATES)
    assert math.isclose(float(total), 1.0)
    im = np.array([0.05, 0.2, 0.5, 1.0])
    p = fragility.damage_probabilities(im, "pre", "C1M")
    assert np.all(np.diff(p["complete"]) > 0)
    assert float(fragility.damage_probabilities(0.4, "pre", "C1M")["complete"]) > float(
        fragility.damage_probabilities(0.4, "high", "C1M")["complete"]
    )
    zero = fragility.damage_probabilities(np.array([0.0, np.nan]), "high", "C1M")
    assert np.allclose(zero["none"], 1.0)
    assert math.isclose(fragility.effective_pga(7.0), fragility.DEFAULT_REFERENCE_PGA)
    assert math.isclose(fragility.magnitude_factor(8.0), math.exp(0.8))
    pc = fragility.collapse_probability(np.array([1980, 2020]), 7.0)
    assert pc[0] > pc[1]


def test_fragility_sampling_and_debris() -> None:
    certain = {s: np.zeros(5) for s in fragility.DAMAGE_STATES}
    certain["complete"] = np.ones(5)
    assert fragility.sample_damage_state(1, certain).tolist() == [4] * 5
    n = 4000
    probs = {s: np.full(n, 0.2) for s in fragility.DAMAGE_STATES}
    rng = np.random.default_rng(3)
    shares = {
        mode: np.mean(
            [
                (
                    fragility.sample_damage_states_correlated(rng, probs, 0.35, 0.62, mode) == 4
                ).mean()
                for _ in range(200)
            ]
        )
        for mode in fragility.CORRELATION_MODES
    }
    assert abs(shares["independent"] - 0.2) < 0.005
    assert abs(shares["between_event"] - 0.2) < 0.03
    with pytest.raises(ValueError):
        fragility.sample_damage_states_correlated(rng, probs, 0.35, 0.62, "spatial")
    with pytest.raises(ValueError):
        fragility.sample_damage_states_correlated(rng, probs, 0.0, 0.0)
    assert fragility.material_factor(np.arange(5)).tolist() == [0.0, 0.0, 0.10, 0.35, 1.0]
    radius, solid, pile, mass = fragility.debris_quantities(
        np.array([10.0, 10.0]), np.array([100.0, 100.0]), np.array([1.0, 0.0]), 0.5, 0.3, 0.35, 1.8
    )
    assert radius.tolist() == [5.0, 0.0]
    assert np.allclose(solid, [300.0, 0.0])
    assert np.allclose(pile, [300.0 / 0.65, 0.0])
    assert np.allclose(mass, [540.0, 0.0])


# --------------------------------------------------------------------------- #
# Hazus casualties and shelter
# --------------------------------------------------------------------------- #


def _complete(n: int = 1) -> dict:
    probs = {s: np.zeros(n) for s in fragility.DAMAGE_STATES}
    probs["complete"] = np.ones(n)
    return probs


def test_impact_casualties_by_hand() -> None:
    out = impact.casualties(_complete(), np.array(["C1L"]), 100.0, ["Residential"], "2am")
    indoor_people = 100.0 * 0.999 * 0.99
    # severity 4: (1 - 0.13) * 0.01 % intact + 0.13 * 10 % collapsed
    sev4 = (0.87 * 0.01 + 0.13 * 10.0) / 100.0
    assert math.isclose(float(out["indoor"][0, 3]), indoor_people * sev4)
    assert math.isclose(float(out["outdoor"][0, 3]), 100.0 * 0.001 * 0.99 * 0.1 / 100.0)
    assert np.allclose(out["total"], out["indoor"] + out["outdoor"])
    none = {s: np.zeros(1) for s in fragility.DAMAGE_STATES}
    none["none"] = np.ones(1)
    assert np.allclose(
        impact.casualties(none, ["C1L"], 100.0, ["Residential"], "2pm")["total"], 0.0
    )
    school = impact.casualties(_complete(), ["C1L"], 300.0, ["Educational"], "2am")
    assert np.allclose(school["total"], 0.0)
    with pytest.raises(KeyError):
        impact.population_distribution(["Castle"], "2am")
    with pytest.raises(KeyError):
        impact.indoor_rates(_complete(), ["XYZ"])


def test_impact_occupancy_and_fill() -> None:
    assert impact.occupancy_class("Primary school") == "Educational"
    assert impact.occupancy_class("") is None and impact.occupancy_class(None) is None
    filled = impact.fill_undamaged(
        {"slight": 0.1, "moderate": 0.2, "extensive": 0.3, "complete": np.array([0.3, 0.6])}
    )
    assert np.allclose(filled["none"], [0.1, 0.0])
    assert math.isclose(float(impact.occupants_from_floor_area(100.0, 3.0, 25.0)), 12.0)
    with pytest.raises(ValueError):
        impact.occupants_from_floor_area(100.0, 3.0, 0.0)


def test_impact_shelter_by_hand() -> None:
    assert impact.shelter_alpha() == 1.0
    assert math.isclose(impact.shelter_alpha(modifiers=(0.5, 1.0, 1.0, 1.0)), 0.73 * 0.5 + 0.27)
    single = impact.displaced_households(_complete(), 1.0)
    assert np.allclose(single, 1.0)
    extensive = {s: np.zeros(1) for s in fragility.DAMAGE_STATES}
    extensive["extensive"] = np.ones(1)
    assert np.allclose(impact.displaced_households(extensive, 1.0), 0.0)  # single family stays
    multi = impact.displaced_households(extensive, 10.0)
    assert np.allclose(multi, 9.0)
    need = impact.shelter_need(multi, 30.0, 10.0)
    assert np.allclose(need, 27.0)  # 9 households x 3 people
    both = impact.shelter(extensive, 30.0, 10.0, alpha=0.5)
    assert np.allclose(both["public_shelter"], 13.5)
    assert np.allclose(impact.shelter_need(np.zeros(1), 5.0, 0.0), 0.0)


# --------------------------------------------------------------------------- #
# Liquefaction
# --------------------------------------------------------------------------- #


def test_liquefaction_hazus_by_hand() -> None:
    assert math.isclose(liquefaction.hazus_conditional("Moderate", 0.2), 6.67 * 0.2 - 1.0)
    assert liquefaction.hazus_conditional("Moderate", 0.5) == 1.0
    assert liquefaction.hazus_conditional("None", 0.9) == 0.0
    k_m = 0.0027 * 7.5**3 - 0.0267 * 7.5**2 - 0.2055 * 7.5 + 2.9188
    assert math.isclose(liquefaction.hazus_magnitude_factor(7.5), k_m)
    assert math.isclose(k_m, 1.0147375)
    assert math.isclose(liquefaction.hazus_groundwater_factor(5 * 0.3048), 1.04)
    out = liquefaction.hazus_probability("High", 0.2, 7.5, 5 * 0.3048)
    expected = (7.67 * 0.2 - 0.92) / (k_m * 1.04) * 0.20
    assert math.isclose(out["probability"], expected)
    assert math.isclose(out["settlement_in"], expected * 6.0)
    assert out["pga_threshold"] == 0.12
    assert liquefaction.normalise_category(" very_high ") == "Very High"
    assert liquefaction.normalise_category("VH") is None


def test_liquefaction_zhu_by_hand() -> None:
    pga, mw, cti, vs30 = 0.3, 7.0, 8.0, 300.0
    logit = (
        24.10 + 2.067 * math.log(pga * mw**2.56 / 10**2.24) + 0.355 * cti - 4.784 * math.log(vs30)
    )
    assert math.isclose(liquefaction.zhu_logit(pga, mw, cti, vs30), logit)
    out = liquefaction.zhu_probability(pga, mw, cti, vs30)
    assert math.isclose(out["probability"], 1.0 / (1.0 + math.exp(-logit)))
    assert math.isclose(out["coverage"], out["probability"] * 0.81)
    assert out["notes"] == []
    clipped = liquefaction.zhu_probability(3.5, mw, 20.0, vs30)
    assert clipped["pga_clipped"] and clipped["cti_clipped"] and len(clipped["notes"]) == 2
    assert liquefaction.logistic(0.0) == 0.5 and liquefaction.logistic(-1e4) == 0.0
    with pytest.raises(ValueError):
        liquefaction.zhu_logit(0.0, mw, cti, vs30)
    assert liquefaction.cti_resolution_warning(1000.0) is None
    assert "CTI scale" in (liquefaction.cti_resolution_warning(30.0) or "")


def test_vs30_from_slope() -> None:
    assert liquefaction.vs30_from_slope(0.018, "active") == (360.0, False)
    vs, clamped = liquefaction.vs30_from_slope(0.075, "active")
    assert math.isclose(vs, 555.0) and not clamped
    assert liquefaction.vs30_from_slope(1e-6, "active") == (180.0, True)
    assert liquefaction.vs30_from_slope(0.5, "stable") == (760.0, True)
    with pytest.raises(ValueError):
        liquefaction.vs30_from_slope(0.01, "oceanic")


# --------------------------------------------------------------------------- #
# Coseismic landslides
# --------------------------------------------------------------------------- #


def test_jibson_displacement_by_hand() -> None:
    out = landslide.jibson_displacement(0.1, 0.4, 7.0)
    log_d = -2.71 + 2.335 * math.log10(0.75) - 1.478 * math.log10(0.25) + 0.424 * 7.0
    assert math.isclose(out["log10_disp"], log_d)
    assert math.isclose(out["disp_cm"], 10**log_d)
    assert math.isclose(out["p90_cm"], 10 ** (log_d + 1.2815515655446004 * 0.454))
    assert out["moving"] and out["notes"] == []
    still = landslide.jibson_displacement(0.5, 0.4, 7.0)
    assert still["disp_cm"] == 0.0 and not still["moving"]
    assert landslide.jibson_displacement(0.01, 0.4, 7.0)["notes"]  # ratio below 0.05
    for args in ((0.0, 0.4, 7.0), (0.1, 0.0, 7.0), (-0.1, 0.4, 7.0)):
        with pytest.raises(ValueError):
            landslide.jibson_displacement(*args)


def test_hazus_landslide_susceptibility() -> None:
    wet_c = landslide.hazus_susceptibility("C", "wet", 25.0)
    assert (wet_c["category"], wet_c["ac_g"], wet_c["band_label"]) == ("X", 0.05, "20-30")
    assert wet_c["area_fraction"] == 0.30 and not wet_c["floor_applied"]
    flat = landslide.hazus_susceptibility("A", "dry", 5.0)
    assert flat["category"] == "None" and flat["ac_g"] is None and flat["below_bound"]
    floored = landslide.hazus_susceptibility("B", "wet", 45.0)
    assert floored["category"] == "X" and floored["floor_applied"] and floored["ac_g"] == 0.10
    assert landslide.ac_table_floor_conflicts() == [("B", "wet", 5, 0.05, 0.10)]
    assert landslide.normalise_group("Argillaceous Rocks") == "C"
    assert landslide.normalise_moisture(" Wet ") == "wet"
    assert landslide.normalise_susceptibility("iii") == "III"
    assert landslide.normalise_susceptibility("3") is None
    assert landslide.hazard_rank("None") == 0 and landslide.hazard_rank("X") == 10
    assert landslide.slope_band(45.0) == 5
    with pytest.raises(KeyError):
        landslide.hazus_susceptibility("D", "dry", 10.0)


# --------------------------------------------------------------------------- #
# Wetness index (hydro additions)
# --------------------------------------------------------------------------- #


def test_cti_on_a_ramp() -> None:
    dem = np.array([[3.0, 2.0, 1.0]])
    dirs, grad = hydro.d8_steepest(dem, 10.0)
    assert dirs.tolist() == [[1, 1, 0]]
    assert np.allclose(grad, [[0.1, 0.1, 0.0]])
    assert np.array_equal(dirs, hydro.d8_flow(dem))
    index, _ = hydro.cti(dem, 10.0)
    # specific catchment area = accumulation x pixel: 10 and 20 m
    assert np.allclose(index[0, :2], [math.log(100.0), math.log(200.0)])
    assert np.isinf(index[0, 2])
    assert np.allclose(hydro.slope_radians(dem, 10.0)[0, :2], math.atan(0.1))
    with_nodata, _ = hydro.cti(np.array([[3.0, np.nan]]), 10.0)
    assert np.isnan(with_nodata[0, 1])
