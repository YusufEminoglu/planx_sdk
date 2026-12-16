# -*- coding: utf-8 -*-
"""Space syntax segment angular analysis.

Two engines compute the segment-map measures of Hillier & Iida (2005) and
Turner (2001, 2007) on the dual graph built by
:func:`engine.graphs.build_segment_graph`. Pick one with
``segment_angular_analysis(..., engine=...)``:

``engine="directed"`` (default since 2.31.1; ported from the PlanX QGIS plugin
4.23.0; also :func:`directed_segment_angular_analysis`)
    Routing over the **directed segment-end** states of the graph, as depthmapX
    does (Turner 2007; Varoudis 2012): a route that enters a segment by one end
    can leave it only by the other. It can therefore never U-turn out of a
    cul-de-sac or "back-track" through a side street at a junction to dodge a
    sharp turn, which in the undirected dual graph both shortens angular depths
    and hands choice to segments that a real route does not traverse.
    Normalisation follows Hillier, Yang & Turner (2012) exactly:
    ``NAIN = NC ** 1.2 / (TD + 2)`` with NC counting the origin segment.

``engine="legacy"`` (deprecated; opt-in; planned for removal in 3.0)
    Undirected segment-to-segment routing, one Brandes (2001) sweep per radius,
    and ``NAIN = (NC + 2) ** 1.2 / (TD + 2)``, which is not the Hillier, Yang &
    Turner (2012) definition. It reproduces the results of every release up to
    2.30.x bit for bit and emits a :class:`FutureWarning`.

Both engines report, per segment:

* **Angular total depth / mean depth / integration** - least angular cost from
  a segment to every other segment, optionally limited to a metric radius
  (midpoint-to-midpoint length along the least-angle route).
* **Angular choice** - how many least-angle routes between pairs of segments
  pass through a segment (pair based: each unordered pair shares one unit
  among its tied routes; route ends are not counted).
* **NACH / NAIN** - ``NACH = log10(CH + 1) / log10(TD + 3)`` (identical in
  both engines) and NAIN as above.

References
----------
* Brandes, U. (2001). A faster algorithm for betweenness centrality.
  *Journal of Mathematical Sociology*, 25(2), 163-177.
* Hillier, B., & Iida, S. (2005). Network and psychological effects in urban
  movement. In *Spatial Information Theory (COSIT 2005)*, LNCS 3693, 475-490.
* Hillier, B., Yang, T., & Turner, A. (2012). Normalising least angle choice
  in Depthmap and how it opens up new perspectives on the global and local
  analysis of city space. *Journal of Space Syntax*, 3(2), 155-193.
* Turner, A. (2001). Angular analysis. *Proceedings of the 3rd International
  Space Syntax Symposium*, Atlanta, 30.1-30.11.
* Turner, A. (2007). From axial to road-centre lines: a new representation for
  space syntax and a new model of route choice for transport network analysis.
  *Environment and Planning B*, 34(3), 539-555.
* Varoudis, T. (2012). depthmapX - multi-platform spatial network analysis
  software. https://github.com/SpaceGroupUCL/depthmapX
"""

from __future__ import annotations

import heapq
import warnings
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from . import HAS_SCIPY, centrality

if TYPE_CHECKING:
    from .graphs import SegmentGraph

RADIUS_GLOBAL = "n"


def parse_radii(text: str) -> list[float | None]:
    """Parse a radii string like ``"400, 800, n"`` -> [400.0, 800.0, None]."""
    radii: list[float | None] = []
    for token in str(text).replace(";", ",").split(","):
        token = token.strip().lower()
        if not token:
            continue
        if token in ("n", "rn", "global", "inf"):
            radii.append(None)
        else:
            value = float(token)
            if value <= 0:
                raise ValueError(f"Radius must be positive: {token}")
            radii.append(value)
    if not radii:
        radii = [None]
    return radii


def radius_label(radius: float | None) -> str:
    """Render a radius value as a label (global radii become ``"n"``)."""
    return RADIUS_GLOBAL if radius is None else f"{radius:g}"


ENGINES = ("directed", "legacy")


def segment_angular_analysis(
    seg_graph: SegmentGraph,
    radius: float | None = None,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[float], None] | None = None,
    *,
    engine: str = "directed",
) -> dict[str, Any]:
    """Run one radius. Returns dict of per-segment arrays:
    ``nc`` (node count, origin included), ``td`` (angular total depth),
    ``md`` (mean depth), ``nain``, ``choice`` (pair-based), ``nach``.

    ``engine="directed"`` (default since 2.31.1) delegates to
    :func:`directed_segment_angular_analysis` (directed segment-end routing,
    ``NAIN = NC ** 1.2 / (TD + 2)`` after Hillier, Yang & Turner 2012, as in
    depthmapX), whose result also carries a ``cancelled`` flag.

    ``engine="legacy"`` is **deprecated** (removal planned for 3.0). It keeps
    the undirected routing and the ``NAIN = (NC + 2) ** 1.2 / (TD + 2)``
    normalisation of releases up to 2.30.x, bit for bit, and emits a
    :class:`FutureWarning`. Pass it explicitly to reproduce old results.
    See the module docstring for what changes numerically and the references.
    """
    if engine == "directed":
        return directed_segment_angular_analysis(seg_graph, radius, cancel, progress)
    if engine != "legacy":
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")
    warnings.warn(
        'segment_angular_analysis(engine="legacy") is deprecated and will be removed in '
        "planx-sdk 3.0. It reproduces the results of releases up to 2.30.x, whose "
        "NAIN = (NC + 2) ** 1.2 / (TD + 2) differs from the Hillier, Yang & Turner (2012) "
        'definition NC ** 1.2 / (TD + 2). Use engine="directed" (the default since 2.31.1).',
        FutureWarning,
        stacklevel=2,
    )
    g = seg_graph
    node_bc, _, depth = centrality.brandes_betweenness(
        g.indptr,
        g.adj_seg,
        g.adj_ang,
        g.n,
        w_prune=g.adj_metric,
        radius=radius,
        cancel=cancel,
        progress=progress,
        collect_depth=True,
    )
    assert depth is not None  # collect_depth=True always yields depth stats
    nc = depth["node_count"]
    td = depth["total_depth"]
    md = np.where(nc > 1, td / np.maximum(nc - 1, 1), 0.0)
    # Undirected Brandes counts each unordered pair twice.
    choice = node_bc / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        nain = np.power(nc + 2.0, 1.2) / (td + 2.0)
        nach = np.log10(choice + 1.0) / np.log10(td + 3.0)
    nach = np.nan_to_num(nach, nan=0.0, posinf=0.0, neginf=0.0)
    nain = np.nan_to_num(nain, nan=0.0, posinf=0.0, neginf=0.0)
    return {"nc": nc, "td": td, "md": md, "nain": nain, "choice": choice, "nach": nach}


# --------------------------------------------------------------------------- #
# Directed segment-end engine (default since 2.31.1; PlanX QGIS plugin 4.23.0)
# --------------------------------------------------------------------------- #
_EPS = 1e-9
# Angular costs at or below this are straight-on (zero) moves when ordering
# equal-depth states.
_ZERO = 1e-9
# Origins solved per SciPy Dijkstra call on the global radius.
_BATCH = 4

_Triple = tuple[np.ndarray, np.ndarray, np.ndarray]


class _Cancelled(Exception):
    """Internal: a kernel's ``cancel()`` fired; ``partial`` holds (nc, td, bc)."""

    def __init__(self, partial: _Triple) -> None:
        super().__init__("cancelled")
        self.partial = partial


def directed_segment_angular_analysis(
    seg_graph: SegmentGraph,
    radius: float | None = None,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Segment angular analysis over directed segment-end states (the default engine).

    Same measures as the deprecated ``engine="legacy"`` of
    :func:`segment_angular_analysis`,
    computed the way depthmapX does (Turner 2007; Hillier, Yang & Turner 2012):

    * **Directed segment-end routing.** Each segment ``s`` has two states (one
      per direction of travel, see :class:`~planx.engine.graphs.SegmentGraph`).
      A route that enters a segment by one end must leave by the other, so it
      can never turn back out of a cul-de-sac or pass "through" a side street
      while only touching its junction end. Each origin starts in both of its
      states at depth 0; a destination's depth is the smaller of its two state
      depths, and only the least-angle routes into the state(s) attaining that
      depth count towards choice.
    * **Normalisation** (Hillier, Yang & Turner 2012, JOSS 3(2): 155-193):
      ``NAIN = NC ** 1.2 / (TD + 2)`` with NC counting the origin segment, and
      ``NACH = log10(CH + 1) / log10(TD + 3)``. The legacy engine uses
      ``(NC + 2) ** 1.2`` in the NAIN numerator.
    * **Tie order.** Equal-depth states are settled in the topological order of
      the zero-angle (straight-on) moves, so a straight continuation is never
      relaxed into a state that is already settled. Tied routes therefore share
      a pair exactly, and symmetric networks get symmetric choice.

    ``radius`` is a metric radius (midpoint-to-midpoint length along the route,
    ``None`` = global). The global radius uses SciPy (C Dijkstra plus one
    sparse triangular solve per batch of origins for the route counts); metric
    radii use an exact pure-Python Brandes (2001) pass. Both give the same
    numbers.

    Returns a dict of per-segment float arrays ``nc`` (node count, origin
    included), ``td`` (angular total depth), ``md`` (mean depth), ``nain``,
    ``choice`` (pair based), ``nach``; plus ``cancelled`` (bool). When
    ``cancelled`` is True the arrays cover only the origins processed before
    ``cancel()`` fired and are not a finished result.

    A hand-made ``SegmentGraph`` without the directed arrays (``has_directed``
    False) falls back to undirected routing with the 2012 normalisation.
    """
    g = seg_graph
    cancelled = False
    if not getattr(g, "has_directed", False):
        node_bc, _, depth = centrality.brandes_betweenness(
            g.indptr,
            g.adj_seg,
            g.adj_ang,
            g.n,
            w_prune=g.adj_metric,
            radius=radius,
            cancel=cancel,
            progress=progress,
            collect_depth=True,
        )
        assert depth is not None
        nc = depth["node_count"]
        td = depth["total_depth"]
        cancelled = bool(cancel is not None and cancel())
    else:
        try:
            if radius is None and HAS_SCIPY and g.n > 1:
                nc, td, node_bc = _directed_global_scipy(g, cancel, progress)
            else:
                nc, td, node_bc = _directed_heap(g, radius, cancel, progress)
        except _Cancelled as exc:
            nc, td, node_bc = exc.partial
            cancelled = True
    md = np.where(nc > 1, td / np.maximum(nc - 1, 1), 0.0)
    # Every origin is processed, so each unordered pair is counted twice.
    choice = node_bc / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        nain = np.power(nc, 1.2) / (td + 2.0)
        nach = np.log10(choice + 1.0) / np.log10(td + 3.0)
    nach = np.nan_to_num(nach, nan=0.0, posinf=0.0, neginf=0.0)
    nain = np.nan_to_num(nain, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "nc": nc,
        "td": td,
        "md": md,
        "nain": nain,
        "choice": choice,
        "nach": nach,
        "cancelled": cancelled,
    }


def _directed_arrays(g: SegmentGraph) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The four directed CSR arrays of ``g`` (checked present)."""
    if g.dir_indptr is None or g.dir_adj is None or g.dir_ang is None or g.dir_metric is None:
        raise ValueError("segment graph has no directed segment-end arrays")
    return g.dir_indptr, g.dir_adj, g.dir_ang, g.dir_metric


def _directed_heap(
    g: SegmentGraph,
    radius: float | None,
    cancel: Callable[[], bool] | None,
    progress: Callable[[float], None] | None,
) -> _Triple:
    """Exact Brandes pass over the directed segment-end states.

    Each origin segment starts in both of its states at depth 0. A destination
    segment's depth is the smaller of its two state depths, and the routes that
    reach it are the least-angle routes into whichever of its states attains
    that depth. Dict state, so a metric radius touches only the segments inside.
    """
    d_indptr, d_adj, d_ang, d_met = _directed_arrays(g)
    n = g.n
    indptr = d_indptr.tolist()
    adj = d_adj.tolist()
    ang = d_ang.tolist()
    met = d_met.tolist()
    limited = radius is not None
    rad = float(radius) if radius is not None else 0.0
    nc = np.zeros(n, dtype=np.float64)
    td = np.zeros(n, dtype=np.float64)
    bc = np.zeros(n, dtype=np.float64)
    # Equal-depth states pop in zero-move order, so a straight-on move is
    # never relaxed into a state that has already been settled.
    zr_arr = _zero_rank(g)
    zr: list[int] = [0] * (2 * n) if zr_arr is None else zr_arr.tolist()
    heappush, heappop = heapq.heappush, heapq.heappop
    for s in range(n):
        if cancel is not None and cancel():
            raise _Cancelled((nc, td, bc))
        if progress is not None and s % 64 == 0:
            progress(s / max(1, n))
        s0, s1 = 2 * s, 2 * s + 1
        dist: dict[int, float] = {s0: 0.0, s1: 0.0}
        sigma: dict[int, float] = {s0: 1.0, s1: 1.0}
        preds: dict[int, list[int]] = {s0: [], s1: []}
        done: set[int] = set()
        order: list[int] = []
        heap: list[tuple[float, int, float, int]] = [(0.0, zr[s0], 0.0, s0), (0.0, zr[s1], 0.0, s1)]
        while heap:
            d, _r, p, u = heappop(heap)
            if u in done:
                continue
            done.add(u)
            order.append(u)
            su = sigma[u]
            for k in range(indptr[u], indptr[u + 1]):
                v = adj[k]
                if v in done:
                    continue
                if limited:
                    np_ = p + met[k]
                    if np_ > rad:
                        continue
                else:
                    np_ = p
                nd = d + ang[k]
                old = dist.get(v)
                tol = _EPS * max(1.0, abs(nd))
                if old is None or nd < old - tol:
                    dist[v] = nd
                    sigma[v] = su
                    preds[v] = [u]
                    heappush(heap, (nd, zr[v], np_, v))
                elif abs(nd - old) <= tol:
                    sigma[v] += su
                    preds[v].append(u)
        best: dict[int, float] = {}
        for u in order:
            t = u >> 1
            du = dist[u]
            if t not in best or du < best[t]:
                best[t] = du
        nc[s] = len(best)
        td[s] = sum(best.values())
        # Share of the routes to segment t that end in state u.
        sig_t: dict[int, float] = {}
        terminal: list[int] = []
        for u in order:
            t = u >> 1
            if t == s:
                continue
            bt = best[t]
            if dist[u] <= bt + _EPS * max(1.0, abs(bt)):
                sig_t[t] = sig_t.get(t, 0.0) + sigma[u]
                terminal.append(u)
        own = {u: sigma[u] / sig_t[u >> 1] for u in terminal}
        delta = dict.fromkeys(order, 0.0)
        for v in reversed(order):
            sv = sigma[v]
            coeff = (own.get(v, 0.0) + delta[v]) / sv if sv > 0 else 0.0
            for u in preds[v]:
                delta[u] += sigma[u] * coeff
            t = v >> 1
            if t != s:
                bc[t] += delta[v]
    if progress is not None:
        progress(1.0)
    return nc, td, bc


def _zero_rank(g: SegmentGraph) -> np.ndarray | None:
    """Topological rank of every state in the sub-graph of straight-on (zero
    angular cost) moves, or None if that sub-graph has a cycle.

    Equal-depth states are ordered by it, so a zero-cost move always runs from
    an earlier to a later state in the per-origin ordering.
    """
    d_indptr, d_adj, d_ang, _ = _directed_arrays(g)
    m = 2 * g.n
    src_all = np.repeat(np.arange(m, dtype=np.int64), np.diff(d_indptr))
    zero = d_ang <= _ZERO
    zs = src_all[zero]
    zd = d_adj[zero].astype(np.int64)
    rank = np.zeros(m, dtype=np.int64)
    if len(zs) == 0:
        return rank
    indeg = np.bincount(zd, minlength=m).tolist()
    out_ptr = np.concatenate([[0], np.cumsum(np.bincount(zs, minlength=m))]).tolist()
    out_dst = zd[np.argsort(zs, kind="stable")].tolist()
    frontier = [u for u in range(m) if indeg[u] == 0]
    level = 0
    seen = 0
    while frontier:
        nxt: list[int] = []
        for u in frontier:
            rank[u] = level
            seen += 1
            for k in range(out_ptr[u], out_ptr[u + 1]):
                v = out_dst[k]
                indeg[v] -= 1
                if indeg[v] == 0:
                    nxt.append(v)
        frontier = nxt
        level += 1
    return rank if seen == m else None


_Solve = Callable[[np.ndarray], np.ndarray]


def _triangular_solver() -> Callable[[np.ndarray, np.ndarray, int], tuple[_Solve, _Solve]]:
    """Return ``make(rows, cols, m) -> (solve_transposed, solve)`` for the unit
    upper-triangular ``I - T`` with ``T[rows, cols] = 1``.

    ``spsolve_triangular`` is compiled from SciPy 1.13 on and is several times
    faster than a sparse LU there; before that it loops in Python, so older
    hosts factorize with SuperLU in natural order (no fill-in on a triangular
    matrix). Same numbers either way.
    """
    import scipy
    from scipy.sparse import csc_matrix, csr_matrix
    from scipy.sparse.linalg import splu, spsolve_triangular

    def _version(text: str) -> tuple[int, ...]:
        out = []
        for part in str(text).split(".")[:2]:
            digits = "".join(ch for ch in part if ch.isdigit())
            out.append(int(digits or 0))
        return tuple(out)

    compiled = _version(scipy.__version__) >= (1, 13)

    def make(rows: np.ndarray, cols: np.ndarray, m: int) -> tuple[_Solve, _Solve]:
        diag = np.arange(m, dtype=np.int64)
        vals = np.concatenate([np.ones(m), -np.ones(len(rows))])
        r = np.concatenate([diag, rows])
        c = np.concatenate([diag, cols])
        if compiled:
            upper = csr_matrix((vals, (r, c)), shape=(m, m))
            lower = csr_matrix((vals, (c, r)), shape=(m, m))

            def solve_t(b: np.ndarray) -> np.ndarray:
                return np.asarray(spsolve_triangular(lower, b, lower=True, unit_diagonal=True))

            def solve(b: np.ndarray) -> np.ndarray:
                return np.asarray(spsolve_triangular(upper, b, lower=False, unit_diagonal=True))

            return solve_t, solve
        lu = splu(
            csc_matrix((vals, (r, c)), shape=(m, m)),
            permc_spec="NATURAL",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )

        def lu_solve_t(b: np.ndarray) -> np.ndarray:
            return np.asarray(lu.solve(b, trans="T"))

        def lu_solve(b: np.ndarray) -> np.ndarray:
            return np.asarray(lu.solve(b))

        return lu_solve_t, lu_solve

    return make


def _directed_global_scipy(
    g: SegmentGraph,
    cancel: Callable[[], bool] | None,
    progress: Callable[[float], None] | None,
) -> _Triple:
    """Global radius with SciPy: the numbers of :func:`_directed_heap`.

    Per batch of origins, ``csgraph.dijkstra`` gives every state's least
    angular depth (min over the origin's two starting states). The tight moves
    ``d[u] + w == d[v]`` form the least-angle route DAG; ordering the states by
    (depth, zero-move rank) makes it strictly upper triangular, so the route
    counts solve ``(I - T)^T sigma = e`` and the Brandes dependencies
    ``(I - T) x = own / sigma``. The whole batch is one block-diagonal system:
    two sparse triangular solves, all in C.
    """
    from scipy.sparse import csgraph, csr_matrix

    rank = _zero_rank(g)
    if rank is None:  # a zero-angle cycle: leave it to the exact heap pass
        return _directed_heap(g, None, cancel, progress)
    d_indptr, d_adj, d_ang, _ = _directed_arrays(g)
    make_solver = _triangular_solver()
    n = g.n
    m = 2 * n
    e_src = np.repeat(np.arange(m, dtype=np.int64), np.diff(d_indptr))
    e_dst = d_adj.astype(np.int64)
    e_w = d_ang.astype(np.float64)
    # Sparse routines may drop explicit zeros; the smallest subnormal is a
    # real edge yet adds nothing to any depth.
    weights = csr_matrix((np.where(e_w > 0.0, e_w, 5e-324), d_adj, d_indptr), shape=(m, m))
    seg_of = np.arange(m, dtype=np.int64) >> 1
    by_rank = np.argsort(rank, kind="stable")
    seg_dst = seg_of[e_dst]
    batch_size = int(max(1, min(_BATCH, 2000000 // max(1, len(e_w), m))))
    nc = np.zeros(n, dtype=np.float64)
    td = np.zeros(n, dtype=np.float64)
    bc = np.zeros(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        if cancel is not None and cancel():
            raise _Cancelled((nc, td, bc))
        if progress is not None:
            progress(start / float(n))
        src = np.arange(start, min(n, start + batch_size), dtype=np.int64)
        b = len(src)
        rows = np.arange(b, dtype=np.int64)
        idx = np.empty(2 * b, dtype=np.int64)
        idx[0::2] = 2 * src
        idx[1::2] = 2 * src + 1
        d = np.asarray(csgraph.dijkstra(weights, directed=True, indices=idx))
        d = np.minimum(d[0::2], d[1::2])
        d[d < 1e-300] = 0.0  # subnormal stand-ins for straight moves
        d[rows, 2 * src] = 0.0
        d[rows, 2 * src + 1] = 0.0
        reached = np.isfinite(d)
        dseg = np.minimum(d[:, 0::2], d[:, 1::2])
        fin = np.isfinite(dseg)
        nc[src] = fin.sum(axis=1)
        td[src] = np.where(fin, dseg, 0.0).sum(axis=1)
        # Per-origin topological order: depth, then zero-move rank.
        order = by_rank[np.argsort(d[:, by_rank], axis=1, kind="stable")]
        pos = np.empty_like(order)
        np.put_along_axis(pos, order, np.broadcast_to(np.arange(m), (b, m)), axis=1)
        ds = d[:, e_src]
        nd = ds + e_w
        with np.errstate(invalid="ignore"):
            tight = np.abs(nd - d[:, e_dst]) <= _EPS * np.maximum(1.0, np.abs(nd))
        del ds, nd
        bi, ei = np.nonzero(tight)  # inf - inf is nan: unreached never tight
        del tight
        ps = pos[bi, e_src[ei]]
        pt = pos[bi, e_dst[ei]]
        keep = (ps < pt) & (seg_dst[ei] != src[bi])
        offset = bi[keep] * m
        solve_t, solve = make_solver(offset + ps[keep], offset + pt[keep], b * m)
        e = np.zeros((b, m))
        e[rows, pos[rows, 2 * src]] = 1.0
        e[rows, pos[rows, 2 * src + 1]] = 1.0
        sigma = np.empty((b, m))
        np.put_along_axis(sigma, order, solve_t(e.ravel()).reshape(b, m), axis=1)
        sigma[~reached] = 0.0
        # Terminal states: the ones attaining their segment's depth.
        dmin = dseg[:, seg_of]
        with np.errstate(invalid="ignore"):
            term = (
                reached
                & (seg_of[None, :] != src[:, None])
                & (d <= dmin + _EPS * np.maximum(1.0, np.abs(dmin)))
            )
        flat_seg = rows[:, None] * n + seg_of[None, :]
        sig_t = np.bincount(flat_seg[term], weights=sigma[term], minlength=b * n)
        own = np.zeros((b, m))
        own[term] = sigma[term] / sig_t[flat_seg[term]]
        rhs = np.zeros((b, m))
        ok = sigma > 0
        rhs[ok] = own[ok] / sigma[ok]
        x = np.empty((b, m))
        np.put_along_axis(
            x,
            order,
            solve(np.take_along_axis(rhs, order, axis=1).ravel()).reshape(b, m),
            axis=1,
        )
        delta = np.where(reached, sigma * x - own, 0.0)
        contrib = np.bincount(flat_seg.ravel(), weights=delta.ravel(), minlength=b * n).reshape(
            b, n
        )
        contrib[rows, src] = 0.0
        bc += contrib.sum(axis=0)
    if progress is not None:
        progress(1.0)
    return nc, td, bc


def _r_squared(x: np.ndarray, y: np.ndarray) -> float | None:
    """Squared Pearson correlation over the finite pairs, None when undefined."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    x, y = x[ok], y[ok]
    if x.std() == 0.0 or y.std() == 0.0:
        return None
    r = float(np.corrcoef(x, y)[0, 1])
    return r * r


def intelligibility_synergy(
    connectivity: np.ndarray, nain_by_radius: dict[float | None, np.ndarray]
) -> dict[str, Any]:
    """Hillier's two whole-map summaries of a segment analysis.

    ``nain_by_radius`` maps a radius (None = global) to that radius's NAIN.

    * **Intelligibility** (Hillier et al. 1987; Hillier 1996): r-squared of
      connectivity against integration at the widest radius - how well what a
      person sees from a segment predicts how it sits in the whole.
    * **Synergy**: r-squared of local integration (the smallest radius) against
      the widest - whether local and city-wide structure agree.

    Returns ``{"intelligibility", "synergy", "global_radius", "local_radius"}``;
    a value is None when it is undefined (fewer than three finite pairs, a
    constant input, or fewer than two radii for synergy). Computed on segments,
    so values are not comparable with axial-map figures from older literature.
    """
    if not nain_by_radius:
        return {
            "intelligibility": None,
            "synergy": None,
            "global_radius": None,
            "local_radius": None,
        }
    radii = list(nain_by_radius)
    finite = sorted(r for r in radii if r is not None)
    widest = None if None in radii else finite[-1]
    smallest = finite[0] if finite else None
    out: dict[str, Any] = {
        "global_radius": widest,
        "local_radius": smallest,
        "intelligibility": _r_squared(connectivity, nain_by_radius[widest]),
        "synergy": None,
    }
    if len(radii) >= 2 and smallest is not None and smallest != widest:
        out["synergy"] = _r_squared(nain_by_radius[smallest], nain_by_radius[widest])
    return out
