"""Regenerate the figures of the planx-sdk README and manual.

Usage, from the repository root (needs matplotlib next to the package)::

    pip install -e . matplotlib
    python docs/assets/make_assets.py

Writes ``docs/assets/hero.svg``: three analyses of one synthetic 3.6 km town (a street
grid with two diagonal avenues and a river crossed by five bridges), each computed by
planx-sdk on network distances:

1. angular integration (NAIN, radius n) from the directed space syntax engine,
2. GP access per 10,000 residents from the enhanced two-step floating catchment area,
3. the 15-minute city score (share of five amenity categories within 1,200 m).

The script is deterministic (fixed seeds, no timestamps) and works offline.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402

from planx.engine import graphs, paths, syntax  # noqa: E402
from planx.spatial import calculate_15m_city_score, enhanced_2sfca  # noqa: E402

OUT = Path(__file__).resolve().parent
PRIMARY, SECONDARY, TERTIARY, NEUTRAL, GRID = "#0e7490", "#f59e0b", "#6366f1", "#64748b", "#e2e8f0"
WATER = "#cfe3ea"
INK = "#1e293b"
FIG_W, FIG_H = 8.2, 4.25  # inches: 820 x 425 px at 100 dpi
MAP_W, MAP_BOTTOM = 0.315, 0.205  # map panel width and bottom (figure fractions)

SPACING = 300.0  # block size (m)
BLOCKS = 12  # blocks per side: a 3.6 km square town
RIVER = (2100.0, 2400.0)  # the river fills this band of y; only bridges cross it
BRIDGES_X = (600.0, 1800.0, 3000.0)  # straight bridges; the two diagonals add two more
CELL = 100.0  # population grid resolution (m)

plt.rcParams.update(
    {
        "svg.fonttype": "path",
        "svg.hashsalt": "geophilo",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
    }
)


def crosses_river(p: tuple[float, float], q: tuple[float, float]) -> bool:
    """True when the straight edge p-q spans the river band."""
    lo, hi = sorted((p[1], q[1]))
    return lo <= RIVER[0] and hi >= RIVER[1]


def is_bridge_or_land(p: tuple[float, float], q: tuple[float, float]) -> bool:
    """Keep every edge on land, the straight bridges and the two diagonal bridges."""
    if not crosses_river(p, q):
        return True
    return p[0] != q[0] or p[0] in BRIDGES_X


def street_network(rng: np.random.Generator) -> list[np.ndarray]:
    """Grid streets, two diagonal avenues and a river, with a few links removed."""
    ticks = np.arange(BLOCKS + 1) * SPACING
    edges: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for v in ticks:
        for a, b in zip(ticks[:-1], ticks[1:]):
            edges.append(((a, v), (b, v)))  # horizontal
            edges.append(((v, a), (v, b)))  # vertical
    for i in range(BLOCKS):  # the two diagonal avenues run node to node
        a, b = ticks[i], ticks[i + 1]
        edges.append(((a, a), (b, b)))
        edges.append(((a, ticks[-1] - a), (b, ticks[-1] - b)))
    kept = [e for e in edges if is_bridge_or_land(*e)]
    # Remove 12 % of the plain grid links (never a bridge or an avenue) while the
    # network stays in one piece: dead ends and missing links make the map legible.
    order = rng.permutation(len(kept))
    removable = int(0.12 * len(kept))
    removed: set[int] = set()
    for idx in order:
        if len(removed) >= removable:
            break
        (x0, y0), (x1, y1) = kept[idx]
        if (x0 != x1 and y0 != y1) or crosses_river(kept[idx][0], kept[idx][1]):
            continue
        trial = [np.array(e) for k, e in enumerate(kept) if k not in removed and k != idx]
        if graphs.weak_component_count(graphs.build_node_graph(trial)) == 1:
            removed.add(int(idx))
    return [np.array(e, dtype=float) for k, e in enumerate(kept) if k not in removed]


def population_grid(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Residents per 100 m cell: two centres, noise, nobody in the river."""
    centres = np.arange(CELL / 2, BLOCKS * SPACING, CELL)
    gx, gy = np.meshgrid(centres, centres)
    dens = 260.0 * np.exp(-((gx - 1700.0) ** 2 + (gy - 1500.0) ** 2) / (2 * 850.0**2))
    dens += 160.0 * np.exp(-((gx - 2900.0) ** 2 + (gy - 3000.0) ** 2) / (2 * 450.0**2))
    dens = (dens + 15.0) * rng.uniform(0.7, 1.3, size=dens.shape)
    wet = (gy > RIVER[0]) & (gy < RIVER[1])
    dens[wet] = 0.0
    return gx, gy, dens


def network_distances(
    graph: graphs.NodeGraph, origins: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Walk distance (m) origin -> target: snap + shortest path on the streets + snap."""
    o_node = graphs.nearest_nodes(graph, origins)
    t_node = graphs.nearest_nodes(graph, targets)
    o_snap = np.hypot(*(origins - graph.node_xy[o_node]).T)
    t_snap = np.hypot(*(targets - graph.node_xy[t_node]).T)
    d = paths.many_to_many(graph.indptr, graph.adj_node, graph.adj_cost, graph.num_nodes, t_node)
    return o_snap[:, None] + d[:, o_node].T + t_snap[None, :]


def draw_river(ax: plt.Axes) -> None:
    extent = BLOCKS * SPACING
    ax.fill_between([0.0, extent], RIVER[0], RIVER[1], color=WATER, lw=0, zorder=0)


def draw_streets(ax: plt.Axes, lines: list[np.ndarray], **kw) -> None:
    for xy in lines:
        ax.plot(xy[:, 0], xy[:, 1], solid_capstyle="round", **kw)


def scale_bar(ax: plt.Axes) -> None:
    ax.plot([0.0, 1000.0], [-200.0, -200.0], color=INK, lw=2.2, solid_capstyle="butt")
    ax.text(1080.0, -200.0, "1 km", ha="left", va="center", fontsize=10, color=INK)


def map_axes(fig: plt.Figure, left: float, title: str, api: str) -> plt.Axes:
    """A frameless, equal-aspect map panel with its title and the planx call."""
    x_span, y_span = BLOCKS * SPACING + 80.0, BLOCKS * SPACING + 420.0
    height = MAP_W * FIG_W / FIG_H * y_span / x_span
    ax = fig.add_axes((left, MAP_BOTTOM, MAP_W, height))
    ax.set_xlim(-40.0, BLOCKS * SPACING + 40.0)
    ax.set_ylim(-380.0, BLOCKS * SPACING + 40.0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.text(left, 0.937, title, fontsize=12, fontweight="bold", color=INK, va="baseline")
    fig.text(left, 0.883, api, fontsize=10, color=NEUTRAL, va="baseline")
    return ax


def colorbar(fig: plt.Figure, left: float, mappable, label: str, **kw) -> None:
    cax = fig.add_axes((left, 0.146, MAP_W, 0.031))
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", **kw)
    cb.set_label(label, fontsize=10, color=INK, labelpad=3)
    cb.ax.tick_params(labelsize=10, colors=INK, length=2)
    cb.outline.set_visible(False)


def main() -> None:
    rng = np.random.default_rng(2030)
    lines = street_network(rng)
    graph = graphs.build_node_graph(lines)

    # 1. Space syntax: directed segment-end engine, global radius.
    seg = graphs.build_segment_graph(lines)
    nain = syntax.segment_angular_analysis(seg, engine="directed")["nain"]

    # 2 and 3. Residents on a 100 m grid, walking on the street network.
    gx, gy, pop = population_grid(rng)
    live = pop > 0
    origins = np.column_stack([gx[live], gy[live]])

    clinics = np.array(
        [[1650, 1350], [2850, 2950], [600, 950], [3050, 650], [900, 3050], [2350, 1950]], float
    )
    gps = np.array([14.0, 7.0, 4.0, 4.0, 3.0, 5.0])
    d_clinic = network_distances(graph, origins, clinics)
    access = enhanced_2sfca(
        d_clinic, supply=gps, demand=pop[live], cutoff=2000.0, decay_method="gaussian", beta=800.0
    )
    access_map = np.full(pop.shape, np.nan)
    access_map[live] = access * 10_000.0

    categories = ["grocery", "school", "clinic", "park", "pharmacy"]
    counts = {"grocery": 9, "school": 6, "park": 5, "pharmacy": 5}
    sites, labels = [clinics], ["clinic"] * len(clinics)
    for cat, k in counts.items():
        xy = rng.normal([1800.0, 1650.0], [950.0, 950.0], size=(k, 2)).clip(100.0, 3500.0)
        xy[:, 1] = np.where(
            (xy[:, 1] > RIVER[0]) & (xy[:, 1] < RIVER[1]), RIVER[0] - 80.0, xy[:, 1]
        )
        sites.append(xy)
        labels += [cat] * k
    amenities = np.vstack(sites)
    d_amen = network_distances(graph, origins, amenities)
    score = calculate_15m_city_score(
        d_amen, labels, dict.fromkeys(categories, 1.0), max_threshold=1200.0
    )
    score_map = np.full(pop.shape, np.nan)
    score_map[live] = score

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    extent = (0.0, BLOCKS * SPACING, 0.0, BLOCKS * SPACING)
    lefts = (0.015, 0.3425, 0.67)

    ax = map_axes(fig, lefts[0], "Space syntax", "segment_angular_analysis")
    draw_river(ax)
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(np.percentile(nain, 2), np.percentile(nain, 98))
    for k in np.argsort(nain):
        xy = lines[k]
        ax.plot(xy[:, 0], xy[:, 1], color=cmap(norm(nain[k])), lw=2.0, solid_capstyle="round")
    scale_bar(ax)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar(fig, lefts[0], sm, "Angular integration NAIN (radius n)")

    ax = map_axes(fig, lefts[1], "Clinic access", "enhanced_2sfca")
    draw_river(ax)
    im = ax.imshow(
        access_map, origin="lower", extent=extent, cmap="viridis", interpolation="nearest"
    )
    draw_streets(ax, lines, color="white", lw=0.6, alpha=0.55)
    ax.scatter(*clinics.T, s=10 * gps + 20, color=SECONDARY, edgecolor=INK, lw=0.8, zorder=5)
    scale_bar(ax)
    colorbar(fig, lefts[1], im, "GPs per 10,000 residents (E2SFCA)")

    ax = map_axes(fig, lefts[2], "15-minute city", "calculate_15m_city_score")
    draw_river(ax)
    im = ax.imshow(
        score_map,
        origin="lower",
        extent=extent,
        cmap=plt.get_cmap("cividis", 6),
        norm=BoundaryNorm(np.arange(-10.0, 111.0, 20.0), 6),
        interpolation="nearest",
    )
    draw_streets(ax, lines, color="white", lw=0.6, alpha=0.55)
    ax.scatter(*amenities.T, s=14, color=TERTIARY, edgecolor="white", lw=0.6, zorder=5)
    scale_bar(ax)
    colorbar(fig, lefts[2], im, "Amenity categories within 1.2 km (%)", ticks=range(0, 101, 20))

    fig.savefig(OUT / "hero.svg", format="svg", metadata={"Date": None})
    plt.close(fig)
    print(
        f"hero.svg: {len(lines)} street links, {len(origins)} populated cells, "
        f"NAIN {nain.min():.2f}-{nain.max():.2f}, "
        f"access {np.nanmin(access_map):.2f}-{np.nanmax(access_map):.2f} GPs/10k, "
        f"mean 15-minute score {score.mean():.1f}"
    )


if __name__ == "__main__":
    main()
