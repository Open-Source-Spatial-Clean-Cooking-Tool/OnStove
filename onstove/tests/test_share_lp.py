import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import linprog

from onstove._share_lp import _greedy_fill, _min_option_gap, solve_share_lp


# ---------------------------------------------------------------------------
# Synthetic problems and the HiGHS reference
# ---------------------------------------------------------------------------

def set_bands(p, seed, tight):
    """Clean NaN entries and (re)build feasible bands around a random feasible allocation.

    NaN-cost entries get ``lower = upper = 0``. The bands are centred on the shares of a
    random feasible ``x``, so the problem is always feasible; tight bands (±1% of the
    population) bind, loose ones (±25%) mostly do not and may have a negative lower side.
    """
    rng = np.random.default_rng(seed + 10_000)
    avail = ~np.isnan(p["cost"])
    lower = np.where(avail, p["lower"], 0.0)
    upper = np.where(avail, p["upper"], 0.0)
    xr = lower + rng.uniform(0, 1, lower.shape) * (upper - lower)
    room = 1.0 - lower.sum(1)
    extra = (xr - lower).sum(1)
    t = np.minimum(1.0, room / np.where(extra > 0, extra, 1.0))
    xr = lower + t[:, None] * (xr - lower)
    shares = p["pop"] @ xr
    width = (0.01 if tight else 0.25) * p["pop"].sum()
    p.update(lower=lower, upper=upper, share_lo=shares - width, share_hi=shares + width)
    return p


def make_problem(seed, n, K, *, tight=False):
    """Random share LP with NaNs, retained floors and capacities below 1."""
    rng = np.random.default_rng(seed)
    pop = rng.lognormal(5.0, 1.0, n)
    per_person = rng.normal(-1.0, 1.0, (n, K))
    cost = per_person * pop[:, None]
    cost[rng.uniform(size=(n, K)) < 0.2] = np.nan
    lower = np.where(rng.uniform(size=(n, K)) < 0.3, rng.uniform(0, 0.3, (n, K)), 0.0)
    rows = lower.sum(1)
    lower *= np.minimum(1.0, 0.9 / np.where(rows > 0, rows, 1.0))[:, None]
    upper = np.minimum(1.0, lower + rng.uniform(0.1, 1.0, (n, K)))
    p = dict(cost=cost, lower=lower, upper=upper, pop=pop)
    return set_bands(p, seed, tight)


def linprog_full(p):
    """Solve the whole share LP for a ``make_problem`` dict with ``linprog(method="highs")``."""
    cost, lower, upper, pop = p["cost"], p["lower"], p["upper"], p["pop"]
    n, K = cost.shape
    ri, ci = np.nonzero(~np.isnan(cost))
    nv = len(ri)
    a_row = sp.csr_matrix((np.ones(nv), (ri, np.arange(nv))), shape=(n, nv))
    a_band = sp.csr_matrix((pop[ri], (ci, np.arange(nv))), shape=(K, nv))
    res = linprog(cost[ri, ci], A_ub=sp.vstack([a_row, a_band, -a_band]).tocsr(),
                  b_ub=np.r_[np.ones(n), p["share_hi"], -p["share_lo"]],
                  bounds=np.column_stack([lower[ri, ci], upper[ri, ci]]), method="highs")
    res.ri, res.ci = ri, ci
    return res


def highs_reference(p):
    res = linprog_full(p)
    assert res.status == 0, res.message
    x = np.zeros(p["cost"].shape)
    x[res.ri, res.ci] = res.x
    return res.fun, p["pop"] @ x


def assert_feasible(p, x):
    avail = ~np.isnan(p["cost"])
    tol_band = 1e-6 * p["pop"].sum()
    assert x is not None and not np.isnan(x).any()
    assert (x[~avail] == 0).all()
    assert (x[avail] >= p["lower"][avail] - 1e-6).all()
    assert (x[avail] <= p["upper"][avail] + 1e-6).all()
    assert (x.sum(1) <= 1 + 1e-6).all()
    shares = p["pop"] @ x
    assert (shares >= p["share_lo"] - tol_band).all()
    assert (shares <= p["share_hi"] + tol_band).all()


def assert_matches_highs(p, res):
    obj, shares = highs_reference(p)
    assert res.status == "optimal", res.message
    assert res.objective == pytest.approx(obj, rel=1e-7, abs=1e-9)
    np.testing.assert_allclose(p["pop"] @ res.x, shares, rtol=0, atol=1e-6 * p["pop"].sum())
    assert_feasible(p, res.x)


# ---------------------------------------------------------------------------
# Greedy oracle (Task 1)
# ---------------------------------------------------------------------------

def test_greedy_matches_per_row_lp():
    rng = np.random.default_rng(0)
    n, K = 200, 5
    r = rng.normal(size=(n, K))
    lo = rng.uniform(0, 0.1, (n, K))
    up = lo + rng.uniform(0, 0.6, (n, K))
    x = _greedy_fill(r, lo, up)
    for i in range(n):
        ref = linprog(r[i], A_ub=np.ones((1, K)), b_ub=[1],
                      bounds=list(zip(lo[i], up[i])), method="highs")
        assert r[i] @ x[i] == pytest.approx(ref.fun, abs=1e-12)
    assert (x >= lo - 1e-12).all()
    assert (x <= up + 1e-12).all()
    assert (x.sum(1) <= 1 + 1e-12).all()


def test_greedy_ignores_unavailable_and_positive_costs():
    r = np.array([[np.inf, -1.0, 2.0]])
    lo = np.array([[0, 0, 0.2]])
    up = np.array([[0, 0.5, 0.9]])
    assert _greedy_fill(r, lo, up).tolist() == [[0.0, 0.5, 0.2]]


# ---------------------------------------------------------------------------
# solve_share_lp
# ---------------------------------------------------------------------------

def test_make_problem_tight_bands_bind():
    p = make_problem(2, 500, 4, tight=True)
    loose = dict(p, share_lo=np.full(4, -1.0), share_hi=np.full(4, 2 * p["pop"].sum()))
    assert highs_reference(p)[0] > highs_reference(loose)[0] + 1.0
    assert (p["lower"].sum(1) <= 1).all() and (p["lower"] > 0).any() and (p["upper"] < 1).any()
    assert np.isnan(p["cost"]).any()


@pytest.mark.parametrize("seed,n,K,tight", [(1, 50, 2, False), (2, 500, 4, True), (3, 2000, 8, True), (4, 800, 6, False)])
def test_matches_highs(seed, n, K, tight):
    p = make_problem(seed, n, K, tight=tight)
    res = solve_share_lp(**p)
    obj, shares = highs_reference(p)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(obj, rel=1e-7, abs=1e-9)
    np.testing.assert_allclose((p["pop"][:, None] * res.x).sum(0), shares, rtol=0, atol=1e-6 * p["pop"].sum())
    assert_feasible(p, res.x)          # bounds, row sums, bands with the 1e-6 tolerances
    assert res.objective - res.bound <= 1e-9 * max(1.0, abs(res.bound))


def test_many_identical_settlements():
    p = make_problem(5, 1000, 3, tight=True); p["cost"][:] = p["cost"][0]; p["pop"][:] = 100.0
    set_bands(p, 5, tight=True)
    res = solve_share_lp(**p)
    assert res.status in ("optimal", "not_certified")
    if res.status == "optimal":
        assert res.objective == pytest.approx(highs_reference(p)[0], rel=1e-7)
        assert_feasible(p, res.x)
    # The prices cancel the identical costs, so the tie window must not collapse with them.
    assert res.status == "optimal" and res.n_tied > 0, res.message


def test_caps_give_not_certified():
    p = make_problem(2, 500, 4, tight=True)
    res = solve_share_lp(**p, max_iter=2)
    assert res.status == "not_certified"
    assert "max_iter" in res.message and res.x is None
    res = solve_share_lp(**p, max_tied=0, tie_windows=(1e-2,))
    assert res.status == "not_certified"
    assert "tied" in res.message
    assert res.n_tied > 0


def test_single_stove():
    p = make_problem(6, 300, 1, tight=True)
    assert_matches_highs(p, solve_share_lp(**p))


def test_slack_bands():
    p = make_problem(7, 400, 3)
    p["share_lo"] = np.full(3, -1.0)
    p["share_hi"] = np.full(3, 2 * p["pop"].sum())
    assert_matches_highs(p, solve_share_lp(**p))


def test_all_at_floor():
    p = make_problem(8, 300, 3, tight=True)
    p["upper"] = p["lower"].copy()
    set_bands(p, 8, tight=True)
    res = solve_share_lp(**p)
    assert_matches_highs(p, res)
    np.testing.assert_array_equal(res.x, p["lower"])
    assert res.n_tied == 0


def test_no_free_options():
    p = make_problem(9, 400, 4, tight=True)
    p["cost"][::2] = np.nan
    set_bands(p, 9, tight=True)
    res = solve_share_lp(**p)
    assert_matches_highs(p, res)
    assert (res.x[::2] == 0).all()
    avail = ~np.isnan(p["cost"])
    movable = avail & (p["upper"] - p["lower"] > 1e-12)
    gap = _min_option_gap(np.where(avail, p["cost"], np.inf), p["pop"], movable)
    assert np.isinf(gap[::2]).all()


def test_zero_population():
    p = make_problem(10, 500, 4, tight=True)
    p["pop"][np.random.default_rng(10).choice(500, 50, replace=False)] = 0.0
    set_bands(p, 10, tight=True)
    res = solve_share_lp(**p)
    assert_matches_highs(p, res)
    assert not np.isnan(res.x).any()


def test_infeasible_bands():
    p = make_problem(6, 300, 3)
    p["share_lo"][0] = 0.9 * p["pop"].sum(); p["share_lo"][1] = 0.9 * p["pop"].sum()   # 180% asked for
    res = solve_share_lp(**p)
    assert res.status == "infeasible" and res.x is None
    assert np.isnan(res.objective) and "\n" not in res.message
    assert linprog_full(p).status == 2                  # HiGHS agrees: infeasible


def test_capacity_infeasible():
    p = make_problem(7, 300, 3); p["upper"][:, 0] = 0.1; p["share_lo"][0] = 0.5 * p["pop"].sum()
    assert solve_share_lp(**p).status == "infeasible"


def test_negative_master_prices_are_clipped(monkeypatch):
    """Master prices slightly below 0 (HiGHS tolerance) must not inflate the dual bound."""
    import onstove._share_lp as share_lp
    real_linprog = share_lp.linprog
    K = 4
    p = make_problem(2, 500, K, tight=True)

    def perturbed(c, *args, **kwargs):
        res = real_linprog(c, *args, **kwargs)
        if len(c) == 2 * K + 1 and res.status == 0:         # the price master LP only
            res.x = res.x.copy()
            res.x[:2 * K] -= 1e-6
        return res

    monkeypatch.setattr(share_lp, "linprog", perturbed)
    res = solve_share_lp(**p)
    obj, _ = highs_reference(p)
    assert res.status == "optimal", res.message
    assert res.objective == pytest.approx(obj, rel=1e-7, abs=1e-9)
    assert res.bound <= obj + 1e-9 * max(1.0, abs(obj))
