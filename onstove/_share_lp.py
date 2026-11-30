"""Price-decomposition solver (numpy/scipy) for the stove-share LP used by ``conditional_opt``."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


@dataclass
class ShareLPResult:
    """Outcome of a share-LP solve."""
    x: np.ndarray | None
    status: str
    objective: float
    bound: float
    n_tied: int
    iterations: int
    message: str


def _greedy_fill(rcost: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Row-wise minimiser of ``sum(rcost * x)`` s.t. ``lower <= x <= upper``, ``sum(x) <= 1``.

    Inputs are ``(n, K)``; unavailable entries must be ``rcost=+inf, lower=upper=0``.
    Each row starts at ``lower`` and its remaining room (1 - sum(lower)) is given to
    the entries with negative cost, cheapest first, up to their ``upper`` bounds.
    Requires ``lower.sum(axis=1) <= 1``. Fully vectorised over rows.
    """
    x = np.array(lower, dtype=float)
    room = 1.0 - x.sum(axis=1, keepdims=True)
    cap = np.where(rcost < 0, upper - lower, 0.0)
    order = np.argsort(rcost, axis=1, kind="stable")
    cap_sorted = np.take_along_axis(cap, order, axis=1)
    before = np.cumsum(cap_sorted, axis=1) - cap_sorted
    fill_sorted = np.clip(room - before, 0.0, cap_sorted)
    np.put_along_axis(x, order, np.take_along_axis(x, order, axis=1) + fill_sorted, axis=1)
    return x


def _min_option_gap(rcost: np.ndarray, pop: np.ndarray, movable: np.ndarray) -> np.ndarray:
    """Per settlement, the smallest gap between any two of its per-person option values.

    The options are the ``movable`` entries (available, ``upper > lower``) at ``rcost / pop``
    plus 0 for "stay put". Settlements with ``pop == 0`` or no movable entry get ``inf``,
    so they are never tied.
    """
    pos = pop > 0
    q = np.full(rcost.shape, np.inf)
    q[pos] = rcost[pos] / pop[pos, None]
    q[~movable] = np.inf
    q = np.sort(np.concatenate([q, np.zeros((len(pop), 1))], axis=1), axis=1)
    with np.errstate(invalid="ignore"):
        diffs = np.diff(q, axis=1)                   # inf - inf gives nan
    gap = np.where(np.isnan(diffs), np.inf, diffs).min(axis=1)
    gap[~pos] = np.inf
    return gap


def _is_feasible(x, lower, upper, pop, share_lo, share_hi) -> bool:
    """Independent check of the share-LP constraints with the 1e-6 tolerances."""
    shares = pop @ x
    band_tol = 1e-6 * pop.sum()
    return bool(np.isfinite(x).all()
                and (x >= lower - 1e-6).all() and (x <= upper + 1e-6).all()
                and (x.sum(axis=1) <= 1 + 1e-6).all()
                and (shares >= share_lo - band_tol).all() and (shares <= share_hi + band_tol).all())


def _solve_tie_lp(cost, lower, upper, pop, band_lo, band_hi):
    """Solve the share LP restricted to the tied settlements; returns x (m, K) or None."""
    m, K = cost.shape
    ri, ci = np.nonzero(np.isfinite(cost))
    nv = len(ri)
    a_row = sp.csr_matrix((np.ones(nv), (ri, np.arange(nv))), shape=(m, nv))
    a_band = sp.csr_matrix((pop[ri], (ci, np.arange(nv))), shape=(K, nv))
    res = linprog(cost[ri, ci], A_ub=sp.vstack([a_row, a_band, -a_band]).tocsr(),
                  b_ub=np.r_[np.ones(m), band_hi, -band_lo],
                  bounds=np.column_stack([lower[ri, ci], upper[ri, ci]]), method="highs")
    if res.status != 0:
        return None
    x = np.zeros((m, K))
    x[ri, ci] = np.clip(res.x, lower[ri, ci], upper[ri, ci])
    return x


def _price_search(cost, lower, upper, pop, share_lo, share_hi, box, gap_tol, max_iter):
    """Kelley cutting planes for the dual prices ``(alpha, beta)`` in ``[0, box]``.

    Returns ``(alpha, beta, best_g, theta, iterations, best_x, failure)``: the prices with
    the best dual value ``best_g``, the master's upper bound ``theta`` (``nan`` if it never
    ran), the oracle allocation at those prices, and ``failure`` (None, or a reason string
    when the master LP failed or ``max_iter`` was reached; ``best_g`` is still a valid dual
    value then). ``cost`` has NaN for unavailable entries.
    """
    n, K = cost.shape
    avail = ~np.isnan(cost)
    lower = np.where(avail, lower, 0.0)
    upper = np.where(avail, upper, 0.0)
    c_inf = np.where(avail, cost, np.inf)
    c_zero = np.where(avail, cost, 0.0)
    pop_col = pop[:, None]
    # Master variables (alpha, beta, theta); cut t: theta - s_t . (alpha, beta) <= c . x_t.
    a_cuts = np.zeros((max_iter, 2 * K + 1))
    a_cuts[:, -1] = 1.0
    b_cuts = np.zeros(max_iter)
    master_c = np.r_[np.zeros(2 * K), -1.0]
    alpha, beta = np.zeros(K), np.zeros(K)
    best_g, best_alpha, best_beta, best_x = -np.inf, alpha, beta, None
    theta = float("nan")
    bounds = None
    it = 0
    while it < max_iter:
        x = _greedy_fill(c_inf + (alpha - beta) * pop_col, lower, upper)
        shares = pop @ x
        cx = float((c_zero * x).sum())
        g = cx + alpha @ (shares - share_hi) + beta @ (share_lo - shares)
        if g > best_g:
            best_g, best_alpha, best_beta, best_x = g, alpha, beta, x
        a_cuts[it, :K] = share_hi - shares
        a_cuts[it, K:2 * K] = shares - share_lo
        b_cuts[it] = cx
        it += 1
        if bounds is None:
            bounds = [(0.0, box)] * (2 * K) + [(None, None)]
        master = linprog(master_c, A_ub=a_cuts[:it], b_ub=b_cuts[:it], bounds=bounds, method="highs")
        if master.status != 0:
            return best_alpha, best_beta, best_g, theta, it, best_x, "price master LP failed"
        theta = -master.fun
        if theta - best_g <= gap_tol * max(1.0, abs(best_g)):
            return best_alpha, best_beta, best_g, theta, it, best_x, None
        # HiGHS may return values slightly outside the bounds; g is recomputed at the clipped
        # prices, which keeps it a valid lower bound (it needs alpha, beta >= 0).
        alpha = np.clip(master.x[:K], 0.0, box)
        beta = np.clip(master.x[K:2 * K], 0.0, box)
    return best_alpha, best_beta, best_g, theta, it, best_x, "max_iter reached"


def solve_share_lp(cost, lower, upper, pop, share_lo, share_hi, *,
                   gap_tol=1e-9, tie_windows=(1e-5, 1e-4, 1e-3, 1e-2),
                   max_iter=500, max_tied=50_000) -> ShareLPResult:
    """Certified solve of ``min sum(cost * x)`` over the stove-share LP by price decomposition.

    Constraints: ``lower <= x <= upper``, ``x.sum(1) <= 1`` and
    ``share_lo <= pop @ x <= share_hi``. NaN in ``cost`` marks an unavailable entry (x = 0).
    The bands are dualised and the prices found by Kelley cutting planes; the settlements
    whose options are tied at those prices are re-solved in a small LP, and the result is
    returned as ``'optimal'`` only when its objective meets the dual bound and it passes an
    independent feasibility check. Otherwise the status is ``'not_certified'``.
    """
    cost = np.asarray(cost, dtype=float)
    pop = np.asarray(pop, dtype=float)
    share_lo = np.asarray(share_lo, dtype=float)
    share_hi = np.asarray(share_hi, dtype=float)
    n, K = cost.shape
    avail = ~np.isnan(cost)
    lower = np.where(avail, lower, 0.0)
    upper = np.where(avail, upper, 0.0)
    c_inf = np.where(avail, cost, np.inf)            # oracle cost; inf = unavailable
    c_zero = np.where(avail, cost, 0.0)              # for objective values
    pop_col = pop[:, None]

    pos = avail & (pop_col > 0)
    per_person = np.abs(cost[pos] / np.broadcast_to(pop_col, cost.shape)[pos])
    scale = float(np.median(per_person)) if per_person.size else 0.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    box = 1e4 * scale

    def not_certified(reason, bound, n_tied, it):
        return ShareLPResult(None, "not_certified", float("nan"), bound, n_tied, it,
                             f"{reason} after {it} price rounds")

    # Stage 1: Kelley cutting planes on the Lagrangian dual of the bands.
    alpha0, beta0, best_g, _, it, best_x, failure = _price_search(
        cost, lower, upper, pop, share_lo, share_hi, box, gap_tol, max_iter)
    if failure:
        return not_certified(failure, best_g, 0, it)
    best_alpha, best_beta = alpha0, beta0
    if (best_alpha >= 0.99 * box).any() or (best_beta >= 0.99 * box).any():
        # Stage 2: prices ran to the box, so the bands may be infeasible. With cost = 0 and
        # prices in [0, 1], any g > 0 is a Farkas-style proof that no feasible x exists.
        _, _, zero_g, _, zero_it, _, _ = _price_search(
            np.where(avail, 0.0, np.nan), lower, upper, pop, share_lo, share_hi, 1.0,
            gap_tol, max_iter)
        if zero_g > 1e-9 * pop.sum():
            return ShareLPResult(None, "infeasible", float("nan"), best_g, 0, it + zero_it,
                                 f"infeasible: the share bands cannot be met "
                                 f"(proof value {zero_g:.3g} after {zero_it} price rounds)")
        return not_certified("prices on box", best_g, 0, it)

    # Stage 3: fix the clear settlements, re-solve the tied ones, certify.
    rcost = c_inf + (best_alpha - best_beta) * pop_col
    movable = avail & (upper - lower > 1e-12)
    gap_rows = _min_option_gap(rcost, pop, movable)
    # The window is relative to the median per-person *cost*, not the reduced cost: when the
    # prices cancel most costs (e.g. identical settlements), median |rcost / pop| collapses
    # to ~0 and no settlement would ever count as tied.

    reason, n_tied = "gap not closed", 0
    for eps in tie_windows:
        tied = gap_rows < eps * scale
        n_tied = int(tied.sum())
        if n_tied > max_tied:
            reason = f"too many tied settlements ({n_tied} > {max_tied})"
            break                       # windows ascend, so the tied count only grows
        x = best_x.copy()
        if n_tied:
            fixed_shares = pop[~tied] @ best_x[~tied]
            x_tied = _solve_tie_lp(c_inf[tied], lower[tied], upper[tied], pop[tied],
                                   share_lo - fixed_shares, share_hi - fixed_shares)
            if x_tied is None:
                reason = "tie LP failed"
                continue
            x[tied] = x_tied
        objective = float((c_zero * x).sum())
        gap = objective - best_g
        if gap > gap_tol * max(1.0, abs(best_g)):
            reason = "gap not closed"
            continue
        if not _is_feasible(x, lower, upper, pop, share_lo, share_hi):
            reason = "feasibility check failed"
            continue
        return ShareLPResult(x, "optimal", objective, best_g, n_tied, it,
                             f"certified optimal: {it} price rounds, {n_tied} tied settlements, "
                             f"gap {gap:.1e}")
    return not_certified(reason, best_g, n_tied, it)
