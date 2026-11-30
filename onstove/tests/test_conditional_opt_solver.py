"""Integration of the price-decomposition share-LP solver into ``OnStove.conditional_opt``.

The toy models are built with ``OnStove.__new__`` and carry only what ``conditional_opt`` reads,
so the tests run in a second without any raster data.
"""
import types

import numpy as np
import pandas as pd
import pytest

import onstove.model as model_mod
from onstove._share_lp import ShareLPResult
from onstove.model import OnStove

# scipy's HiGHS wrappers do not know the ``threads`` option conditional_opt passes; pre-existing.
pytestmark = pytest.mark.filterwarnings("ignore:Unrecognized options detected:scipy.optimize.OptimizeWarning")

T = ["Electricity", "LPG", "Biogas"]


def _tech(rural, urban, in_target, factor, pop_sqkm):
    return types.SimpleNamespace(future_share_rural=rural, future_share_urban=urban,
                                 in_target=in_target, factor=factor, pop_sqkm=pop_sqkm)


def make_toy_model(seed):
    """60 rural and 15 urban settlements; Electricity, LPG, Biogas (rural only) and Trad."""
    rng = np.random.default_rng(seed)
    n_r, n_u = 60, 15
    n = n_r + n_u
    index = pd.Index(np.arange(n) * 3 + 7)          # not a RangeIndex, so positions != labels
    pop = rng.uniform(100, 5000, n)
    rural = np.r_[np.ones(n_r, bool), np.zeros(n_u, bool)]
    gdf = pd.DataFrame({"IsUrban": np.where(rural, 10, 30), "Calibrated_pop": pop,
                        "Households": pop / 4.5, "Camp": 0}, index=index)

    nb_e = rng.uniform(-20, 200, n)
    nb_e[rng.choice(n_r, int(0.3 * n_r), replace=False)] = np.nan
    nb_b = np.where(rural, rng.uniform(-20, 150, n), np.nan)
    gdf["net_benefit_Electricity"] = nb_e
    gdf["net_benefit_LPG"] = rng.uniform(-20, 180, n)
    gdf["net_benefit_Biogas"] = nb_b
    gdf["net_benefit_Trad"] = 0.0

    factor_e = pd.Series(rng.uniform(0.3, 1.0, n), index=index)
    m = OnStove.__new__(OnStove)
    m.gdf = gdf
    m.base_fuel_pool_only = None
    m.techs = {
        "Electricity": _tech(0.3, 0.5, True, factor_e,
                             pd.Series(rng.uniform(0, 0.05, n) * factor_e.to_numpy(), index=index)),
        "LPG": _tech(0.3, 0.4, True, pd.Series(1.0, index=index),
                     pd.Series(rng.uniform(0, 0.1, n), index=index)),
        "Biogas": _tech(0.1, 0.0, True, pd.Series(1.0, index=index), pd.Series(0.0, index=index)),
        "Trad": _tech(0.3, 0.1, False, pd.Series(1.0, index=index), pd.Series(0.8, index=index)),
    }
    return m


def make_tight_model(seed, excess=0.0015):
    """Rural Electricity share that is ``excess`` above what it can jointly reach with LPG's floor.

    Half the rural settlements have Electricity capacity 1 but already 50% on LPG, the other half
    capacity 0.3 and no LPG. Electricity can therefore reach at most sum(pop * min(f, 1 - c)), which
    the per-stove checks in _check_tech and conditional_opt do not see.
    """
    m = make_toy_model(seed)
    gdf, idx = m.gdf, m.gdf.index
    rural = (gdf["IsUrban"] < 20).to_numpy()
    half = np.zeros(len(gdf), bool)
    half[np.flatnonzero(rural)[::2]] = True
    f = np.where(half, 1.0, 0.3)
    c = np.where(half, 0.5, 0.0)
    gdf["net_benefit_Electricity"] = np.abs(gdf["net_benefit_Electricity"].fillna(50.0)) + 1
    pop = gdf["Calibrated_pop"].to_numpy()
    reach = (pop[rural] * np.minimum(f, 1 - c)[rural]).sum() / pop[rural].sum()
    e = reach + excess
    m.techs["Electricity"] = _tech(e, 0.5, True, pd.Series(f, index=idx), pd.Series(0.0, index=idx))
    m.techs["LPG"] = _tech(1 - e, 0.5, True, pd.Series(1.0, index=idx), pd.Series(c, index=idx))
    m.techs["Biogas"].future_share_rural = 0.0
    m.techs["Trad"].future_share_rural = 0.0
    return m


def objective(m):
    return sum((m.gdf[t] * m.gdf[f"net_benefit_{t}"].fillna(0) * m.gdf["Households"]).sum()
               for t in T if t in m.gdf)


def stove_pop(m):
    return m.gdf[[t for t in T if t in m.gdf]].mul(m.gdf["Calibrated_pop"], axis=0).sum()


def assert_same_solution(a, b):
    pop = a.gdf["Calibrated_pop"]
    np.testing.assert_allclose(stove_pop(a), stove_pop(b), atol=1e-6 * pop.sum())
    assert objective(a) == pytest.approx(objective(b), rel=1e-7)


def test_decomposition_matches_highs():
    a, b = make_toy_model(0), make_toy_model(0)
    for m, s in ((a, "decomposition"), (b, "highs-ipm")):
        m.conditional_opt(False, solver=s)
        m.conditional_opt(True, solver=s)
    assert_same_solution(a, b)
    assert "dummy" not in a.gdf and "net_benefit_dummy" not in a.gdf


def test_default_solver_is_decomposition(capsys):
    make_toy_model(0).conditional_opt(False)
    out = capsys.readouterr().out
    assert "Status: Optimal (decomposition:" in out
    assert "Decomposition could not certify" not in out


def test_tolerance_widening(capsys):
    a, b = make_tight_model(1), make_tight_model(1)
    a.conditional_opt(False, tol=0.001, solver="decomposition")
    out_a = capsys.readouterr().out
    b.conditional_opt(False, tol=0.001, solver="highs-ipm")
    out_b = capsys.readouterr().out
    for out in (out_a, out_b):
        assert "an infeasible problem. Increasing tolerance to 0.00200 and retrying." in out
        assert "Increasing tolerance to 0.00400" not in out
    assert "Decomposition could not certify" not in out_a
    assert "Status: Optimal (decomposition:" in out_a
    assert_same_solution(a, b)
    rural = a.gdf["IsUrban"] < 20
    pop = a.gdf.loc[rural, "Calibrated_pop"]
    achieved = (a.gdf.loc[rural, "Electricity"] * pop).sum() / pop.sum()
    target = a.techs["Electricity"].future_share_rural
    assert target - 0.002 - 1e-9 <= achieved < target - 0.001


def _forced(*args, **kwargs):
    return ShareLPResult(None, "not_certified", float("nan"), float("nan"), 0, 0, "forced")


def test_fallback_matches_highs(monkeypatch, capsys):
    monkeypatch.setattr(model_mod, "solve_share_lp", _forced)
    a, b = make_toy_model(0), make_toy_model(0)
    for m, s in ((a, "decomposition"), (b, "highs-ipm")):
        m.conditional_opt(False, solver=s)
        m.conditional_opt(True, solver=s)
    out = capsys.readouterr().out
    line = "Decomposition could not certify the result (forced); solving with HiGHS instead."
    assert out.count(line) == 2
    pd.testing.assert_frame_equal(a.gdf, b.gdf)


def test_fallback_then_retry(monkeypatch, capsys):
    calls = []
    real = model_mod.solve_share_lp

    def first_forced(*args, **kwargs):
        calls.append(args)
        return _forced() if len(calls) == 1 else real(*args, **kwargs)

    monkeypatch.setattr(model_mod, "solve_share_lp", first_forced)
    m = make_tight_model(1)
    m.conditional_opt(False, tol=0.001)
    out = capsys.readouterr().out
    assert len(calls) == 2
    assert out.index("(forced); solving with HiGHS") < out.index("Increasing tolerance to 0.00200") \
        < out.index("Status: Optimal (decomposition:")


def test_urban_and_rural(capsys):
    m = make_toy_model(2)
    shapes = []
    real = model_mod.solve_share_lp

    def spy(cost, *args, **kwargs):
        shapes.append(cost.shape[1])
        return real(cost, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(model_mod, "solve_share_lp", spy)
        m.conditional_opt(True, tol=0.001)
        m.conditional_opt(False, tol=0.001)
    out = capsys.readouterr().out
    assert shapes == [2, 3]
    assert out.count("Status: Optimal (decomposition:") == 2
    assert "Decomposition could not certify" not in out
    for line in out.splitlines():
        if ": Target = " in line:
            target, achieved = (float(v) for v in line.split("Target = ")[1].split(", Achieved = "))
            assert abs(achieved - target) <= 0.001 + 0.0015  # tol plus 3-decimal rounding


def test_write_allocation_matches_old_mapping():
    rng = np.random.default_rng(5)
    m, ref = make_toy_model(3), make_toy_model(3)
    tech = ["dummy", "Electricity", "LPG", "Biogas"]
    for g in (m.gdf, ref.gdf):
        g["dummy"] = -1e-12
        for t in tech[1:]:
            g[t] = 0.25
    rows = m.gdf.index[rng.permutation(len(m.gdf))[:40]]
    valid = rng.uniform(size=(len(rows), len(tech))) < 0.7
    valid[0, :] = True                               # every stove has at least one variable
    X = np.where(valid, rng.uniform(size=valid.shape), 0.0)

    m._write_allocation(rows, tech, X)

    # The per-tech dict mapping conditional_opt used before _write_allocation existed.
    row_idx_lp, col_idx_lp = np.where(valid)
    rev_var_map = list(zip(row_idx_lp, col_idx_lp))
    updates = pd.DataFrame({'index': [rows[i] for i, j in rev_var_map],
                            'tech': [tech[j] for i, j in rev_var_map],
                            'value': X[valid]})
    for tech_name in updates['tech'].unique():
        mask_tech = updates['tech'] == tech_name
        tech_updates = updates.loc[mask_tech, ['index', 'value']]
        idx_map = dict(zip(tech_updates['index'], tech_updates['value']))
        ref.gdf.loc[rows, tech_name] = ref.gdf.loc[rows].index.map(idx_map).fillna(0)

    pd.testing.assert_frame_equal(m.gdf, ref.gdf)


def test_run_forwards_solver(monkeypatch):
    m = make_toy_model(0)
    m._replace_dict, m.specs, m.base_fuel = {}, {"country_name": "Toy"}, object()
    seen = []
    monkeypatch.setattr(m, "conditional_opt", lambda urban, **kw: seen.append(kw.get("solver")), raising=False)
    for name in [n for n in dir(OnStove) if n.startswith("extract_")] + ["get_value_of_time", "prio"]:
        monkeypatch.setattr(m, name, lambda *a, **k: None, raising=False)
    m.run(technologies=[], optimization=True, solver="highs-ipm")
    assert seen == ["highs-ipm", "highs-ipm"]
