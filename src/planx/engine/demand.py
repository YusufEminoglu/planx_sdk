# -*- coding: utf-8 -*-
"""Travel demand modeling engine routines."""

from __future__ import annotations

import numpy as np


def trip_generation(
    pop: np.ndarray, jobs: np.ndarray, p_rate: float, a_rate: float
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate productions and attractions from zone population and jobs."""
    P = (pop * p_rate).astype(np.float64)
    A = (jobs * a_rate).astype(np.float64)
    return P, A


def gravity(
    P: np.ndarray,
    A: np.ndarray,
    cost: np.ndarray,
    beta: float,
    kind: str = "exp",
    max_iter: int = 100,
    tol: float = 1e-4,
) -> tuple[np.ndarray, int, float]:
    """Doubly constrained gravity model using Furness/IPF balancing.

    Returns:
        flow_matrix: 2D array of shape (N, M)
        iterations: number of iterations run
        error: final maximum absolute difference from P/A totals
    """
    P = np.asarray(P, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    cost = np.asarray(cost, dtype=np.float64)
    if P.ndim != 1 or A.ndim != 1:
        raise ValueError("P and A must be one-dimensional arrays")
    if cost.ndim != 2 or cost.shape != (len(P), len(A)):
        raise ValueError("cost shape must be (len(P), len(A))")
    if not np.all(np.isfinite(P)) or np.any(P < 0):
        raise ValueError("P must contain finite, non-negative values")
    if not np.all(np.isfinite(A)) or np.any(A < 0):
        raise ValueError("A must contain finite, non-negative values")
    if not np.all(np.isfinite(cost)) or np.any(cost < 0):
        raise ValueError("cost must contain finite, non-negative values")
    if kind not in {"exp", "power"}:
        raise ValueError("kind must be 'exp' or 'power'")
    if not np.isfinite(beta) or beta < 0:
        raise ValueError("beta must be a finite, non-negative value")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be a finite, positive value")

    N, M = cost.shape
    if P.sum() == 0 or A.sum() == 0:
        return np.zeros((N, M), dtype=np.float64), 0, 0.0

    # Scale A to match P to ensure convergence
    P_sum = P.sum()
    A_sum = A.sum()
    A = A * (P_sum / A_sum)

    # Deterrence matrix
    if kind == "power":
        F = np.power(np.maximum(cost, 1e-6), -beta)
    else:
        F = np.exp(-beta * cost)

    # Balancing
    r = np.ones(N, dtype=np.float64)
    s = np.ones(M, dtype=np.float64)

    iters = 0
    diff = 1.0

    for iteration in range(1, max_iter + 1):
        iters = iteration
        denom_r = F @ s
        denom_r[denom_r < 1e-12] = 1e-12
        r = P / denom_r

        denom_s = F.T @ r
        denom_s[denom_s < 1e-12] = 1e-12
        s = A / denom_s

        T = (r[:, None] * F) * s[None, :]

        row_diff = np.abs(T.sum(axis=1) - P).max()
        col_diff = np.abs(T.sum(axis=0) - A).max()
        diff = max(row_diff, col_diff)

        if diff < tol:
            break

    return T, iters, float(diff)


def mode_split(times: list[np.ndarray], betas: list[float], asc: list[float]) -> list[np.ndarray]:
    """Compute multinomial logit shares per OD pair."""
    K = len(times)
    if K == 0:
        raise ValueError("at least one travel-time array is required")
    if len(betas) != K or len(asc) != K:
        raise ValueError("times, betas, and asc must have identical lengths")
    time_arrays = [np.asarray(values, dtype=np.float64) for values in times]
    shape = time_arrays[0].shape
    if any(values.shape != shape for values in time_arrays):
        raise ValueError("all travel-time arrays must have identical shapes")
    if any(not np.all(np.isfinite(values)) for values in time_arrays):
        raise ValueError("travel times must contain only finite values")
    coefficients = np.asarray(betas, dtype=np.float64)
    constants = np.asarray(asc, dtype=np.float64)
    if not np.all(np.isfinite(coefficients)) or not np.all(np.isfinite(constants)):
        raise ValueError("betas and asc must contain only finite values")

    utils = []
    for k in range(K):
        u = constants[k] + coefficients[k] * time_arrays[k]
        utils.append(u)

    max_util = np.maximum.reduce(utils)

    exps = []
    for k in range(K):
        exps.append(np.exp(utils[k] - max_util))

    total_exp = sum(exps)
    total_exp[total_exp < 1e-12] = 1e-12

    shares = []
    for k in range(K):
        shares.append(exps[k] / total_exp)

    return shares


def mean_trip_cost(T: np.ndarray, cost: np.ndarray, interzonal_only: bool = True) -> float:
    """Flow-weighted mean cost of the modelled trips.

    ``interzonal_only`` leaves the diagonal out: an intrazonal trip's cost is
    whatever the zone's centroid-to-itself cost happens to be (zero when both
    ends snap to one node), which says nothing about trip length. Returns NaN
    when there are no trips with a finite cost.
    """
    T = np.asarray(T, dtype=np.float64)
    cost = np.asarray(cost, dtype=np.float64)
    mask = np.isfinite(cost)
    if interzonal_only and T.shape[0] == T.shape[1]:
        mask &= ~np.eye(T.shape[0], dtype=bool)
    total = float(T[mask].sum())
    return float((T[mask] * cost[mask]).sum() / total) if total > 0 else float("nan")


def calibrate_beta(
    P: np.ndarray,
    A: np.ndarray,
    cost: np.ndarray,
    target: float,
    kind: str = "exp",
    max_iter: int = 100,
    tol: float = 1e-4,
    lo: float = 1e-8,
    hi: float = 50.0,
    steps: int = 60,
) -> tuple[float, float, int, bool]:
    """Deterrence coefficient whose modelled mean trip cost equals ``target``.

    The mean interzonal trip cost of :func:`gravity` falls as beta rises (a
    stronger deterrent keeps trips short), so the root is bracketed and found
    by bisection on log(beta) - slower than Hyman's (1969) secant iteration
    but it cannot overshoot into a negative beta, which the secant can on a
    lumpy cost matrix. Returns ``(beta, achieved_mean, evaluations,
    feasible)``; ``feasible`` is False when the target lies outside what any
    beta in [lo, hi] can produce, and the bound nearest to it is returned.
    """

    def mean_at(beta: float) -> float:
        T, _, _ = gravity(P, A, cost, beta, kind, max_iter, tol)
        return mean_trip_cost(T, cost)

    m_lo, m_hi = mean_at(lo), mean_at(hi)
    if not (np.isfinite(m_lo) and np.isfinite(m_hi)):
        return lo, m_lo, 2, False
    if target >= m_lo:
        return lo, m_lo, 2, target == m_lo
    if target <= m_hi:
        return hi, m_hi, 2, target == m_hi
    a, b = float(np.log(lo)), float(np.log(hi))
    mid_mean = m_lo
    evaluations = 2
    for _ in range(steps):
        evaluations += 1
        mid = 0.5 * (a + b)
        mid_mean = mean_at(float(np.exp(mid)))
        if mid_mean > target:
            a = mid
        else:
            b = mid
        if abs(mid_mean - target) <= 1e-6 * max(1.0, abs(target)):
            break
    return float(np.exp(0.5 * (a + b))), mid_mean, evaluations, True
