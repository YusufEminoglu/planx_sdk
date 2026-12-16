# -*- coding: utf-8 -*-
"""Space syntax: the directed segment-end engine (the default since 2.31.0).

``syntax.segment_angular_analysis(..., engine="directed")`` (added in 2.30.0,
default since 2.31.0) routes over directed segment-end states and normalises
NAIN after Hillier, Yang & Turner (2012). The deprecated ``engine="legacy"``
must keep returning the 2.29.0 numbers, which are pinned here, and warns.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from planx.engine import graphs, syntax

KEYS = ("nc", "td", "md", "nain", "choice", "nach")

# The pinned legacy numbers are exercised on purpose; the warning has its own test.
pytestmark = pytest.mark.filterwarnings("ignore:.*legacy.*:FutureWarning")


def _seg(*pts: tuple[float, float]) -> np.ndarray:
    return np.array(pts, dtype=float)


def line() -> list[np.ndarray]:
    """Three collinear unit segments: 0 - 1 - 2."""
    return [_seg((0, 0), (1, 0)), _seg((1, 0), (2, 0)), _seg((2, 0), (3, 0))]


def cross() -> list[np.ndarray]:
    """Four arms (W, E, N, S) meeting at the origin."""
    return [
        _seg((0, 0), (-1, 0)),
        _seg((0, 0), (1, 0)),
        _seg((0, 0), (0, 1)),
        _seg((0, 0), (0, -1)),
    ]


def ring() -> list[np.ndarray]:
    """A unit square: four segments, four right-angle corners."""
    return [
        _seg((0, 0), (1, 0)),
        _seg((1, 0), (1, 1)),
        _seg((1, 1), (0, 1)),
        _seg((0, 1), (0, 0)),
    ]


def grid() -> list[np.ndarray]:
    """3 x 3 junction lattice: 6 horizontal then 6 vertical unit segments."""
    segs = [_seg((x, y), (x + 1, y)) for y in range(3) for x in range(2)]
    segs += [_seg((x, y), (x, y + 1)) for x in range(3) for y in range(2)]
    return segs


def fork() -> list[np.ndarray]:
    """A (west) runs straight into B (east); C leaves the junction at 170 deg,
    a 10-degree hairpin away from B and a 170-degree turn away from A."""
    a = math.radians(170.0)
    return [
        _seg((-1, 0), (0, 0)),
        _seg((0, 0), (1, 0)),
        _seg((0, 0), (math.cos(a), math.sin(a))),
    ]


def t_junction() -> list[np.ndarray]:
    """West, east, north stem and a segment continuing east: NC = 4, TD = [1, 1, 3, 1]."""
    return [
        _seg((-1, 0), (0, 0)),
        _seg((0, 0), (1, 0)),
        _seg((0, 0), (0, 1)),
        _seg((1, 0), (2, 0)),
    ]


def _run(segs: list[np.ndarray], **kw: object) -> dict:
    return syntax.segment_angular_analysis(graphs.build_segment_graph(segs), **kw)


# --------------------------------------------------------------------------- #
# Legacy engine: the 2.29.0 numbers, bit for bit (deprecated, explicit opt-in)
# --------------------------------------------------------------------------- #

LEGACY_GLOBAL = {
    "line": {"td": [0, 0, 0], "choice": [0, 1, 0], "nain": [5**1.2 / 2] * 3},
    "cross": {"td": [2] * 4, "choice": [1, 0.5, 1, 0.5], "nain": [6**1.2 / 4] * 4},
    "ring": {"td": [4] * 4, "choice": [0.5] * 4, "nain": [6**1.2 / 6] * 4},
    "grid": {
        "td": [14] * 12,
        "choice": [23 / 3, 67 / 12, 71 / 6, 28 / 3, 6, 49 / 12] * 2,
        "nain": [14**1.2 / 16] * 12,
    },
    "fork": {
        "td": [1 / 9, 1 / 9, 2 / 9],
        "choice": [0, 1, 0],
        "nain": [5**1.2 / (2 + 1 / 9)] * 2 + [5**1.2 / (2 + 2 / 9)],
    },
}
GRAPHS = {"line": line, "cross": cross, "ring": ring, "grid": grid, "fork": fork}


@pytest.mark.parametrize("name", sorted(LEGACY_GLOBAL))
def test_legacy_engine_results_unchanged(name: str) -> None:
    g = graphs.build_segment_graph(GRAPHS[name]())
    legacy = syntax.segment_angular_analysis(g, engine="legacy")
    assert set(legacy) == set(KEYS)  # no `cancelled` key on the legacy path
    for key, expected in LEGACY_GLOBAL[name].items():
        assert np.allclose(legacy[key], expected, rtol=0, atol=1e-12), key


def test_legacy_engine_radius_unchanged() -> None:
    res = _run(line(), radius=1.5, engine="legacy")
    assert res["nc"].tolist() == [2.0, 3.0, 2.0]
    assert np.allclose(res["nain"], [4**1.2 / 2, 5**1.2 / 2, 4**1.2 / 2])
    res = _run(fork(), radius=1.5, engine="legacy")
    # The metric radius cuts the back-tracking detour A -> B -> C (length 2).
    assert np.allclose(res["td"], [17 / 9, 1 / 9, 2.0])


def test_undirected_view_of_segment_graph_unchanged() -> None:
    g = graphs.build_segment_graph(cross())
    assert g.indptr.tolist() == [0, 3, 6, 9, 12]
    assert g.adj_seg.tolist() == [1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2]
    assert np.allclose(g.adj_ang, [0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0])
    assert g.connectivity.tolist() == [3, 3, 3, 3]


@pytest.mark.parametrize("name", sorted(LEGACY_GLOBAL))
def test_default_engine_is_directed(name: str) -> None:
    g = graphs.build_segment_graph(GRAPHS[name]())
    default = syntax.segment_angular_analysis(g)
    directed = syntax.segment_angular_analysis(g, engine="directed")
    assert set(default) == set(directed) == set(KEYS) | {"cancelled"}
    for key in KEYS:
        assert np.array_equal(default[key], directed[key])
    assert syntax.ENGINES[0] == "directed"


def test_default_engine_does_not_warn() -> None:
    import warnings

    g = graphs.build_segment_graph(line())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        syntax.segment_angular_analysis(g)
        syntax.segment_angular_analysis(g, engine="directed")


def test_legacy_engine_warns() -> None:
    g = graphs.build_segment_graph(line())
    with pytest.warns(FutureWarning, match=r"2\.30\.x.*3\.0|3\.0.*2\.30\.x"):
        syntax.segment_angular_analysis(g, engine="legacy")


def test_directed_nain_matches_hillier_yang_turner_on_t_junction() -> None:
    res = _run(t_junction())
    assert res["nc"].tolist() == [4.0, 4.0, 4.0, 4.0]
    assert np.allclose(res["td"], [1.0, 1.0, 3.0, 1.0])
    expected = res["nc"] ** 1.2 / (res["td"] + 2.0)
    assert np.allclose(res["nain"], expected, rtol=0, atol=1e-12)
    assert np.allclose(res["nain"], [1.7593, 1.7593, 1.0556, 1.7593], atol=5e-5)
    # The legacy (NC + 2) numerator gives a different, larger value.
    legacy = _run(t_junction(), engine="legacy")
    assert np.allclose(legacy["nain"], (legacy["nc"] + 2.0) ** 1.2 / (legacy["td"] + 2.0))
    assert not np.allclose(legacy["nain"], res["nain"])


def test_unknown_engine_rejected() -> None:
    g = graphs.build_segment_graph(line())
    with pytest.raises(ValueError, match="engine"):
        syntax.segment_angular_analysis(g, engine="depthmap")


# --------------------------------------------------------------------------- #
# Directed engine: hand-checked small graphs
# --------------------------------------------------------------------------- #


def test_directed_state_graph_of_a_line() -> None:
    g = graphs.build_segment_graph(line())
    assert g.has_directed
    # State 2*s + e = "on s heading to its end e". Leaving 0 by its end 1 enters
    # 1 at its end 0, so the walker is on 1 heading to end 1 (state 3).
    moves = {u: sorted(g.dir_adj[g.dir_indptr[u] : g.dir_indptr[u + 1]].tolist()) for u in range(6)}
    assert moves == {0: [], 1: [3], 2: [0], 3: [5], 4: [2], 5: []}


def test_directed_line() -> None:
    res = _run(line(), engine="directed")
    assert res["cancelled"] is False
    assert res["nc"].tolist() == [3.0, 3.0, 3.0]
    assert res["td"].tolist() == [0.0, 0.0, 0.0]
    assert np.allclose(res["choice"], [0, 1, 0])  # the middle carries the end pair
    assert np.allclose(res["nain"], 3**1.2 / 2)  # NC ** 1.2 / (TD + 2)
    assert np.allclose(res["nach"], [0, math.log10(2) / math.log10(3), 0])
    local = _run(line(), engine="directed", radius=1.5)
    assert local["nc"].tolist() == [2.0, 3.0, 2.0]
    assert np.allclose(local["nain"], [2**1.2 / 2, 3**1.2 / 2, 2**1.2 / 2])
    assert np.allclose(local["choice"], 0.0)


def test_directed_cross() -> None:
    # Every arm: opposite arm straight on (0) + two right angles (1 + 1) = TD 2.
    # All arms are dead ends: no route can pass *through* one, so choice is 0.
    # (The legacy engine lets W -> N "pass through" E and S, giving 1 / 0.5.)
    res = _run(cross(), engine="directed")
    assert np.allclose(res["td"], 2.0)
    assert np.allclose(res["md"], 2 / 3)
    assert np.allclose(res["choice"], 0.0)
    assert np.allclose(res["nain"], 4**1.2 / 4)
    assert np.allclose(res["nach"], 0.0)


def test_directed_ring() -> None:
    # Neighbours one right angle away, the opposite side two (two tied routes,
    # one round each side), so each side carries half of one pair.
    res = _run(ring(), engine="directed")
    assert np.allclose(res["td"], 1 + 1 + 2)
    assert np.allclose(res["choice"], 0.5)
    assert np.allclose(res["nain"], 4**1.2 / 6)
    assert np.allclose(res["nach"], math.log10(1.5) / math.log10(7))


def test_directed_grid() -> None:
    # From h(0,0): h(1,0) straight (0); v(0,0), v(1,0), v(2,0) and the three
    # verticals above them one turn (1 each); the four other horizontals two
    # turns (2 each): TD = 6 + 8 = 14. Every segment of the lattice is alike.
    res = _run(grid(), engine="directed")
    assert np.allclose(res["nc"], 12.0)
    assert np.allclose(res["td"], 14.0)
    assert np.allclose(res["nain"], 12**1.2 / 16)
    # The lattice is symmetric, so choice is too (legacy gives six values).
    assert np.allclose(res["choice"], 6.0)
    assert np.allclose(res["choice"], _oracle_choice(grid()))


def test_directed_fork_forbids_backtracking() -> None:
    # Legacy: A reaches C by "passing" B at the junction (0 + 10 deg), TD 1/9.
    # Directed: A must take the 170-degree turn, TD 17/9; B carries no route.
    res = _run(fork(), engine="directed")
    assert np.allclose(res["td"], [17 / 9, 1 / 9, 2.0])
    assert np.allclose(res["choice"], 0.0)
    assert np.allclose(res["nain"], [3**1.2 / (2 + 17 / 9), 3**1.2 / (2 + 1 / 9), 3**1.2 / 4])


def test_directed_function_equals_engine_switch() -> None:
    g = graphs.build_segment_graph(grid())
    a = syntax.directed_segment_angular_analysis(g, radius=2.0)
    b = syntax.segment_angular_analysis(g, radius=2.0, engine="directed")
    for key in KEYS:
        assert np.array_equal(a[key], b[key])


# --------------------------------------------------------------------------- #
# Directed engine: SciPy and pure-Python passes agree with a brute-force oracle
# --------------------------------------------------------------------------- #


def _perturbed_lattice(seed: int = 3) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    pts = {
        (i, j): np.array([i + 0.3 * rng.random(), j + 0.3 * rng.random()])
        for i in range(4)
        for j in range(4)
    }
    segs = []
    for (i, j), p in pts.items():
        if i < 3:
            segs.append(np.array([p, pts[(i + 1, j)]]))
        if j < 3 and rng.random() < 0.8:
            segs.append(np.array([p, pts[(i, j + 1)]]))
        if i < 3 and j < 3 and rng.random() < 0.3:
            segs.append(np.array([p, pts[(i + 1, j + 1)]]))
    return segs


def _oracle_choice(segs: list[np.ndarray]) -> np.ndarray:
    """Choice by enumerating every least-angle state route (global radius).

    Floyd-Warshall gives state depths; a depth-first walk then lists every
    route along tight moves, and each pair's unit is shared equally among the
    routes that reach the destination at its least depth.
    """
    g = graphs.build_segment_graph(segs)
    n, m = g.n, 2 * g.n
    w = np.full((m, m), np.inf)
    np.fill_diagonal(w, 0.0)
    for u in range(m):
        for k in range(g.dir_indptr[u], g.dir_indptr[u + 1]):
            v = int(g.dir_adj[k])
            w[u, v] = min(w[u, v], g.dir_ang[k])
    d = w.copy()
    for k in range(m):
        d = np.minimum(d, d[:, k : k + 1] + d[k : k + 1, :])
    choice = np.zeros(n)
    for s in range(n):
        dist = np.minimum(d[2 * s], d[2 * s + 1])  # start in either state
        dist[2 * s] = dist[2 * s + 1] = 0.0
        routes: dict[int, list[tuple[int, list[int]]]] = {}

        def walk(
            u: int,
            path: list[int],
            s: int,
            dist: np.ndarray,
            routes: dict[int, list[tuple[int, list[int]]]],
        ) -> None:
            if path:
                routes.setdefault(u >> 1, []).append((u, path))
            for k in range(g.dir_indptr[u], g.dir_indptr[u + 1]):
                v = int(g.dir_adj[k])
                if (v >> 1) == s:
                    continue
                if abs(dist[u] + g.dir_ang[k] - dist[v]) <= 1e-9:
                    walk(v, path + [v >> 1], s, dist, routes)

        walk(2 * s, [], s, dist, routes)
        walk(2 * s + 1, [], s, dist, routes)
        for t, rs in routes.items():
            best = min(dist[2 * t], dist[2 * t + 1])
            # only the routes that reach t in a state at its least depth
            tied = [path for state, path in rs if dist[state] <= best + 1e-9]
            for path in tied:
                for mid in path[:-1]:
                    choice[mid] += 1.0 / len(tied)
    return choice / 2.0


def test_directed_matches_bruteforce_oracle() -> None:
    segs = _perturbed_lattice()
    g = graphs.build_segment_graph(segs)
    res = syntax.directed_segment_angular_analysis(g)
    assert np.allclose(res["choice"], _oracle_choice(segs), atol=1e-9)
    assert res["choice"].sum() > 0


def test_directed_scipy_and_heap_passes_agree() -> None:
    g = graphs.build_segment_graph(_perturbed_lattice(7))
    nc_s, td_s, bc_s = syntax._directed_global_scipy(g, None, None)
    nc_h, td_h, bc_h = syntax._directed_heap(g, None, None, None)
    assert np.array_equal(nc_s, nc_h)
    assert np.allclose(td_s, td_h, atol=1e-9)
    assert np.allclose(bc_s, bc_h, atol=1e-9)


def test_directed_cancel_and_progress() -> None:
    g = graphs.build_segment_graph(grid())
    res = syntax.directed_segment_angular_analysis(g, radius=5.0, cancel=lambda: True)
    assert res["cancelled"] is True
    seen: list[float] = []
    res = syntax.directed_segment_angular_analysis(g, progress=seen.append)
    assert res["cancelled"] is False and seen[-1] == 1.0


def test_hand_built_graph_without_directed_arrays_falls_back() -> None:
    full = graphs.build_segment_graph(fork())
    bare = graphs.SegmentGraph(
        full.n,
        full.seg_len,
        full.seg_curve,
        full.indptr,
        full.adj_seg,
        full.adj_ang,
        full.adj_metric,
    )
    assert not bare.has_directed
    res = syntax.directed_segment_angular_analysis(bare)
    # undirected routing (legacy depths) with the 2012 normalisation
    assert np.allclose(res["td"], [1 / 9, 1 / 9, 2 / 9])
    assert np.allclose(res["nain"], 3**1.2 / (res["td"] + 2))
