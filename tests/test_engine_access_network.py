# -*- coding: utf-8 -*-
"""Hand-checked tests for the accessibility, transport and network engines.

Covers ``planx.engine.accessibility``, ``assignment``, ``ptal``, ``parking``,
``jobshousing``, ``robustness`` and the functions added to ``demand``,
``graphs``, ``optimize``, ``syntax`` and ``transit`` in 2.29.0.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from planx.engine import (
    accessibility,
    assignment,
    demand,
    graphs,
    jobshousing,
    optimize,
    parking,
    ptal,
    robustness,
    syntax,
    transit,
)

# --------------------------------------------------------------------------- #
# Accessibility: decay, Hansen, 2SFCA
# --------------------------------------------------------------------------- #


def test_decay_kinds_hand_values() -> None:
    cost = np.array([0.0, 5.0, 10.0, 15.0, np.inf])
    assert accessibility.decay(cost, "cumulative", 0.0, 10.0).tolist() == [1, 1, 1, 0, 0]
    assert np.allclose(accessibility.decay(cost, "linear", 0.0, 10.0), [1, 0.5, 0, 0, 0])
    assert math.isclose(accessibility.decay(5.0, "exponential", 0.1, 30.0), math.exp(-0.5))
    assert math.isclose(accessibility.decay(5.0, "gaussian", 5.0, 30.0), math.exp(-0.5))
    # power: costs below one minute read as one minute
    assert np.allclose(accessibility.decay([0.5, 2.0], "power", 2.0, 30.0), [1.0, 0.25])
    assert math.isclose(accessibility.decay(10.0, "logistic", 10.0, 30.0), 0.5)


def test_decay_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError):
        accessibility.decay(1.0, "gaussian", 0.0, 10.0)
    with pytest.raises(ValueError):
        accessibility.decay(1.0, "nonsense", 1.0, 10.0)


def test_half_weight_time() -> None:
    assert accessibility.half_weight_time("cumulative", 0.0, 30.0) is None
    assert accessibility.half_weight_time("linear", 0.0, 30.0) == 15.0
    assert math.isclose(accessibility.half_weight_time("exponential", 0.1, 30.0), math.log(2) / 0.1)
    assert math.isclose(
        accessibility.half_weight_time("gaussian", 5.0, 30.0), 5.0 * math.sqrt(2 * math.log(2))
    )
    assert math.isclose(accessibility.half_weight_time("power", 1.0, 30.0), 2.0)
    assert accessibility.half_weight_time("logistic", 10.0, 30.0) == 10.0
    # beyond the cutoff the decay never reaches one half
    assert accessibility.half_weight_time("exponential", 0.01, 30.0) is None


def test_two_step_fca_shares_supply_among_reachable_population() -> None:
    # One facility of 10 places reachable by 100 + 300 people -> 0.025 per head.
    access, ratio = accessibility.two_step_fca(
        [[5.0, 5.0]], [10.0], [100.0, 300.0], "cumulative", 0, 10
    )
    assert np.allclose(ratio, [0.025])
    assert np.allclose(access, [0.025, 0.025])
    # Conservation: population-weighted access equals the supply.
    assert math.isclose(float(np.dot([100.0, 300.0], access)), 10.0)
    # Second origin out of reach: the first gets all of it.
    access, ratio = accessibility.two_step_fca(
        [[5.0, 20.0]], [10.0], [100.0, 300.0], "cumulative", 0, 10
    )
    assert np.allclose(ratio, [0.1])
    assert np.allclose(access, [0.1, 0.0])


def test_hansen_and_blockwise_accumulator() -> None:
    cost = np.array([[5.0, 5.0], [5.0, 20.0]])
    supply = np.array([10.0, 20.0])
    assert np.allclose(accessibility.hansen(cost, supply, "cumulative", 0, 10), [30.0, 10.0])
    acc = accessibility.AccessAccumulator(2, [1.0, 1.0], "linear", 0.0, 30.0)
    for row, s in zip(cost, supply):
        acc.add_block(row[None, :], [s])
    whole = accessibility.hansen(cost, supply, "linear", 0.0, 30.0)
    assert np.allclose(acc.hansen, whole)
    assert acc.n_reached.tolist() == [2, 2]
    assert acc.nearest.tolist() == [5.0, 5.0]


# --------------------------------------------------------------------------- #
# Static traffic assignment
# --------------------------------------------------------------------------- #


def test_bpr_functions() -> None:
    assert math.isclose(float(assignment.bpr_time(10.0, 100.0, 100.0)), 11.5)
    # integral 0..c of t0 (1 + a (v/c)^4) = t0 (c + a c / 5)
    assert math.isclose(float(assignment.bpr_integral(10.0, 100.0, 100.0)), 1030.0)
    assert math.isclose(float(assignment.bpr_slope(10.0, 100.0, 100.0)), 10 * 0.15 * 4 / 100)
    assert [assignment.level_of_service(v) for v in (0.5, 0.95, 1.2)] == ["A", "E", "F"]


def _two_route_network() -> assignment.ArcNetwork:
    # Route A: 0 -> 1 (t0 10). Route B: 0 -> 2 -> 1 (t0 5 + 5). Same capacity.
    indptr = np.array([0, 2, 2, 3])
    adj_node = np.array([1, 2, 1])
    return assignment.ArcNetwork(indptr, adj_node, 3, np.array([10.0, 5.0, 5.0]))


def test_equilibrium_splits_symmetric_routes_evenly() -> None:
    net = _two_route_network()
    t0 = np.array([10.0, 5.0, 5.0])
    cap = np.array([100.0, 100.0, 100.0])
    for method in ("fw", "cfw"):
        out = assignment.equilibrium(net, t0, cap, [0], [1], [[200.0]], method=method, max_iter=200)
        assert out["converged"], method
        assert np.allclose(out["volume"], [100.0, 100.0, 100.0], atol=0.5)
        # Wardrop: both routes cost the same at equilibrium.
        assert math.isclose(out["time"][0], out["time"][1] + out["time"][2], rel_tol=1e-3)
    aon = assignment.all_or_nothing(net, t0, [0], [1], [[200.0]])
    assert math.isclose(aon["sptt"], 2000.0)
    assert math.isclose(float(aon["volume"].sum()), 200.0 * (1 if aon["volume"][0] else 2))


def test_assignment_backends_and_methods_agree() -> None:
    net = _two_route_network()
    t0 = np.array([10.0, 5.0, 5.0])
    cap = np.array([100.0, 100.0, 100.0])
    fast = assignment.equilibrium(net, t0, cap, [0], [1], [[200.0]], use_scipy=True)
    slow = assignment.equilibrium(net, t0, cap, [0], [1], [[200.0]], use_scipy=False)
    assert np.allclose(fast["volume"], slow["volume"], atol=1e-6)
    msa = assignment.equilibrium(net, t0, cap, [0], [1], [[200.0]], method="msa", max_iter=400)
    assert np.allclose(msa["volume"], [100.0, 100.0, 100.0], atol=2.0)
    aon = assignment.equilibrium(net, t0, cap, [0], [1], [[200.0]], method="aon")
    assert aon["iterations"] == 1 and not aon["converged"]
    assert aon["history"][0]["gap"] > 0.0  # all on one route is not an equilibrium
    # intrazonal and unreachable demand is reported, not assigned
    lost = assignment.all_or_nothing(net, t0, [1, 0], [0, 0], [[5.0, 0.0], [0.0, 7.0]])
    assert lost["unreachable"] == 5.0 and lost["intrazonal"] == 7.0
    assert float(lost["volume"].sum()) == 0.0
    # parallel arcs collapse to the cheapest one for routing
    par = assignment.ArcNetwork(np.array([0, 2, 2]), np.array([1, 1]), 2, np.array([3.0, 2.0]))
    assert par.parallel == 1 and par.route_arc.tolist() == [1]
    cancelled = assignment.equilibrium(net, t0, cap, [0], [1], [[200.0]], cancel=lambda: True)
    assert cancelled["iterations"] == 0


def test_equilibrium_validates_inputs() -> None:
    net = _two_route_network()
    with pytest.raises(ValueError):
        assignment.equilibrium(net, [10, 5, 5], [100, 0, 100], [0], [1], [[1.0]])
    with pytest.raises(ValueError):
        assignment.equilibrium(net, [10, 5, 5], [100, 100, 100], [0], [1], [[1.0]], method="x")


# --------------------------------------------------------------------------- #
# PTAL
# --------------------------------------------------------------------------- #


def test_ptal_bands_and_modes() -> None:
    assert [ptal.band(v) for v in (0, 2.5, 2.51, 30.0, 41.0)] == ["0", "1a", "1b", "6a", "6b"]
    assert ptal.band_rank("6b") == 8
    assert (ptal.mode_class(3), ptal.mode_class(1), ptal.mode_class(0)) == ("bus", "rail", "tram")


def test_ptal_accessibility_index_by_hand() -> None:
    stops = {"s1": 4.0, "s2": 10.0, "s3": 9.0}
    routes = {"s1": {"B1": 6.0, "B2": 12.0}, "s2": {"R1": 4.0}, "s3": {"B3": 30.0}}
    modes = {"B1": "bus", "B2": "bus", "B3": "bus", "R1": "rail"}
    out = ptal.accessibility_index(stops, routes, modes)
    edf_b1 = 30.0 / (4.0 + 0.5 * 60 / 6 + 2.0)  # 30 / 11
    edf_b2 = 30.0 / (4.0 + 0.5 * 60 / 12 + 2.0)  # 30 / 8.5
    edf_r1 = 30.0 / (10.0 + 0.5 * 60 / 4 + 0.75)  # 30 / 18.25
    assert math.isclose(out["ai_by_mode"]["bus"], edf_b2 + 0.5 * edf_b1)
    assert math.isclose(out["ai"], edf_b2 + 0.5 * edf_b1 + edf_r1)
    assert out["n_routes"] == 3  # B3 is beyond the 8-minute bus catchment
    assert out["best"] == "B2"
    assert ptal.band(out["ai"]) == "2"


def test_ptal_route_frequencies() -> None:
    gtfs = {
        "trips": {"t1": ("R", "S"), "t2": ("R", "S"), "t3": ("R", "X")},
        "stop_times": {
            "t1": [(3600, 3600, 0), (3700, 3700, 1)],
            "t2": [(5400, 5400, 0), (5500, 5500, 1)],
            "t3": [(4000, 4000, 0), (4100, 4100, 1)],
        },
    }
    freq = ptal.route_frequencies(gtfs, {"S"}, (3600, 7200))
    assert freq == {0: {"R": 2.0}}  # the last call of a trip is not a departure
    with pytest.raises(ValueError):
        ptal.route_frequencies(gtfs, {"S"}, (7200, 3600))


# --------------------------------------------------------------------------- #
# Parking
# --------------------------------------------------------------------------- #


def test_parking_demand_and_rates() -> None:
    rates = parking.parse_rates("residential=unit:1.5; office=sqm:2.5, hall=seat:0.2")
    assert rates == [("residential", "unit", 1.5), ("office", "sqm", 2.5), ("hall", "seat", 0.2)]
    cats = ["Residential block", "Office tower", "Concert hall", "park"]
    dem = parking.parking_demand(cats, [10, 2000, 500, 5], rates)
    assert np.allclose(dem, [15.0, 5.0, 100.0, 0.0])
    assert parking.unmatched_categories(cats, rates) == ["park"]
    assert parking.category_subtotals(["b", "a", "b"], [1.0, 2.0, 3.0]) == [("a", 2.0), ("b", 4.0)]
    for bad in ("office=2.5", "office=acre:1", "office=sqm:x", ""):
        with pytest.raises(ValueError):
            parking.parse_rates(bad)


def test_parking_supply_balance() -> None:
    costs = np.array([[100.0, 500.0], [700.0, 50.0], [900.0, 900.0]])
    found, features = parking.supply_within(costs, [20.0, 30.0], 400.0)
    assert found.tolist() == [20.0, 30.0, 0.0] and features.tolist() == [1, 1, 0]
    status = parking.classify_supply(features, [True, True, False])
    assert status == [parking.SUPPLY_COUNTED, parking.SUPPLY_COUNTED, parking.SUPPLY_ABSENT]
    assert parking.balance([10.0, 40.0, 7.0], found, status) == [10.0, -10.0, None]
    assert parking.nearest_supply_cost(costs).tolist() == [100.0, 50.0, 900.0]
    d = parking.straight_line_costs([[0.0, 0.0]], [[3.0, 4.0]])
    assert d.tolist() == [[5.0]]
    assert parking.straight_line_costs([[0.0, 0.0]], np.zeros((0, 2))).shape == (1, 0)
    summary = dict(parking.balance_summary([10.0, 40.0, 7.0], found, status))
    assert summary["surplus (+) or deficit (-), surveyed zones, spaces"] == 0.0
    assert summary["surveyed zones in deficit"] == 1.0


# --------------------------------------------------------------------------- #
# Jobs-housing balance and gravity calibration
# --------------------------------------------------------------------------- #


def test_jobs_housing_measures() -> None:
    jobs, workers = np.array([100.0, 0.0, 50.0]), np.array([100.0, 50.0, 0.0])
    assert np.allclose(jobshousing.balance_index(jobs, workers), [1.0, 0.0, 0.0])
    r = jobshousing.ratio(jobs, workers)
    assert r[0] == 1.0 and r[1] == 0.0 and np.isnan(r[2])
    assert math.isclose(jobshousing.dissimilarity(jobs, workers), 1.0 / 3.0)
    reach = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)
    j, w = jobshousing.commute_shed(reach, jobs, workers)
    assert j.tolist() == [100.0, 100.0, 50.0] and w.tolist() == [150.0, 150.0, 0.0]


def test_mean_trip_cost_and_beta_calibration() -> None:
    T = np.array([[5.0, 10.0], [20.0, 5.0]])
    cost = np.array([[1.0, 2.0], [3.0, 1.0]])
    assert math.isclose(demand.mean_trip_cost(T, cost), (20.0 + 60.0) / 30.0)
    assert math.isclose(demand.mean_trip_cost(T, cost, interzonal_only=False), 90.0 / 40.0)

    P = np.array([100.0, 100.0, 100.0])
    A = np.array([100.0, 100.0, 100.0])
    c = np.array([[1.0, 5.0, 10.0], [5.0, 1.0, 5.0], [10.0, 5.0, 1.0]])
    beta, achieved, evals, feasible = demand.calibrate_beta(P, A, c, target=5.5)
    assert feasible and evals > 2
    assert math.isclose(achieved, 5.5, rel_tol=1e-4)
    # A target beyond what any beta can produce is reported as infeasible.
    _, _, _, feasible_hi = demand.calibrate_beta(P, A, c, target=50.0)
    assert not feasible_hi


# --------------------------------------------------------------------------- #
# Network robustness and criticality
# --------------------------------------------------------------------------- #


def test_bridges_triangle_with_pendant_and_parallel_edges() -> None:
    assert robustness.bridges(4, [0, 1, 2, 2], [1, 2, 0, 3]).tolist() == [False, False, False, True]
    assert robustness.bridges(2, [0, 0], [1, 1]).tolist() == [False, False]
    assert robustness.bridges(2, [0], [1]).tolist() == [True]


def test_percolation_curve_index_and_critical_fraction() -> None:
    curve = robustness.giant_component_curve(3, [0, 1], [1, 2], [0, 1])
    assert np.allclose(curve, [1.0, 2.0 / 3.0, 1.0 / 3.0])
    assert math.isclose(robustness.robustness_index(curve), 0.5)
    assert robustness.critical_fraction(curve, 0.5) == 1.0
    assert robustness.critical_fraction(curve, 0.7) == 0.5
    assert robustness.critical_fraction([1.0, 1.0], 0.5) == 1.0


def test_global_efficiency_of_a_path() -> None:
    g = graphs.build_node_graph(
        [np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[1.0, 0.0], [2.0, 0.0]])]
    )
    eff = robustness.global_efficiency(g.indptr, g.adj_node, g.adj_cost, g.num_nodes)
    # ordered pairs: distances 1, 2, 1 each twice -> sum(1/d) = 5 over 3 * 2 pairs
    assert math.isclose(eff, 5.0 / 6.0)


def test_edge_criticality_detour() -> None:
    # A-B direct (length 1) or via C (2 + 2). Losing the direct link adds 3.
    lines = [
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        np.array([[0.0, 0.0], [0.5, 1.9364917]]),
        np.array([[0.5, 1.9364917], [1.0, 0.0]]),
    ]
    g = graphs.build_node_graph(lines)
    a, b = graphs.nearest_nodes(g, np.array([[0.0, 0.0], [1.0, 0.0]]))
    out = robustness.edge_criticality(
        g.indptr, g.adj_node, g.adj_edge, g.adj_cost, g.num_nodes, g.num_edges, [a], [b]
    )
    assert math.isclose(out["base_total"], 1.0)
    assert math.isclose(out["extra_cost"][0], 3.0, rel_tol=1e-6)
    assert math.isclose(out["criticality"][0], 3.0, rel_tol=1e-6)
    assert out["used_by"].tolist() == [1, 0, 0]
    assert out["extra_cost"][1] == 0.0 and out["n_disconnected"].sum() == 0


# --------------------------------------------------------------------------- #
# Graph additions: dead-end branches and weak components
# --------------------------------------------------------------------------- #


def test_dead_end_branches_tee() -> None:
    lines = [
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        np.array([[1.0, 0.0], [2.0, 0.0]]),
        np.array([[0.0, 0.0], [-1.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 1.0]]),
    ]
    g = graphs.build_node_graph(lines)
    out = graphs.dead_end_branches(g, min_length=1.5)
    assert len(out["branch_tip"]) == 3
    assert sorted(out["branch_length"].tolist()) == [1.0, 1.0, 2.0]
    assert sorted(out["branch_edges"].tolist()) == [1, 1, 2]
    assert int(out["branch_stub"].sum()) == 2
    junction = int(graphs.nearest_nodes(g, np.array([[0.0, 0.0]]))[0])
    assert set(out["branch_anchor"].tolist()) == {junction}
    assert (out["edge_branch"] >= 0).all()


def test_weak_components() -> None:
    lines = [np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[5.0, 5.0], [6.0, 5.0]])]
    g = graphs.build_node_graph(lines)
    labels, count = graphs.weak_components(g)
    assert count == 2 and len(set(labels.tolist())) == 2
    assert graphs.weak_component_count(g) == 2


# --------------------------------------------------------------------------- #
# Exact location audit, intelligibility, walking transfers
# --------------------------------------------------------------------------- #


def test_exact_location_audit() -> None:
    pos = np.arange(3.0)
    D = np.abs(pos[:, None] - pos[None, :])
    w = np.ones(3)
    best = optimize.exact_location_audit(D, w, 1)
    assert best["audited"] and best["selected"] == [1] and best["objective"] == 2.0
    cover = optimize.exact_location_audit(D, w, 2, method="coverage", radius=0.0)
    assert cover["objective"] == 2.0
    # with site 0 fixed, the heavy demand at position 2 pulls the free site there
    fixed = optimize.exact_location_audit(D, np.array([1.0, 1.0, 3.0]), 1, fixed=[0])
    assert fixed["selected"] == [2] and fixed["objective"] == 1.0
    budget = optimize.exact_location_audit(D, w, 1, candidate_costs=[1, 9, 1], budget=2)
    assert budget["selected"] in ([0], [2])
    assert optimize.exact_location_audit(D, w, 3, max_combinations=2)["audited"] is False
    with pytest.raises(ValueError):
        optimize.exact_location_audit(D, w, 1, method="coverage")


def test_intelligibility_synergy() -> None:
    conn = np.array([1.0, 2.0, 3.0, 4.0])
    nain = {None: np.array([2.0, 4.0, 6.0, 8.0]), 400.0: np.array([1.0, 2.0, 3.0, 4.0])}
    out = syntax.intelligibility_synergy(conn, nain)
    assert math.isclose(out["intelligibility"], 1.0)
    assert math.isclose(out["synergy"], 1.0)
    assert out["global_radius"] is None and out["local_radius"] == 400.0
    flat = syntax.intelligibility_synergy(conn, {None: np.ones(4)})
    assert flat["intelligibility"] is None and flat["synergy"] is None
    assert syntax.intelligibility_synergy(conn, {})["intelligibility"] is None


def test_walking_transfers() -> None:
    xy = np.array([[0.0, 0.0], [100.0, 0.0], [500.0, 0.0]])
    out = transit.walking_transfers(xy, 150.0, speed_m_s=1.0)
    assert out == {0: [(1, 100.0)], 1: [(0, 100.0)], 2: []}
    assert transit.walking_transfers(xy, 0.0) == {}
