"""Choosing where the base-year stove shares come from.

``OnStove._allocate_base_year_shares`` decides between the ``pop_sqkm`` a caller has
already set (DHS-derived rasters) and the ``current_share_urban`` / ``current_share_rural``
values in the tech specs, which ``_techshare_allocation`` turns into ``pop_sqkm``.

The models are built with ``OnStove.__new__`` and carry only what the decision reads, and
``_techshare_allocation`` is replaced by a recorder, so the tests need no raster data.
"""
import contextlib
import io
import types

import pandas as pd
import pytest

from onstove.model import OnStove


def make_model(pop_sqkm_on, names=("Biogas", "Electricity", "Trad")):
    """A model whose stoves in ``pop_sqkm_on`` already have ``pop_sqkm`` set."""
    m = OnStove.__new__(OnStove)
    m.specs = {"country_name": "Toy"}
    m.gdf = pd.DataFrame(index=pd.RangeIndex(4))
    m.allocated = []
    m._techshare_allocation = lambda d: m.allocated.append(sorted(d))
    base_fuels = {}
    for n in names:
        tech = types.SimpleNamespace()
        if n in pop_sqkm_on:
            tech.pop_sqkm = pd.Series(0.25, index=m.gdf.index)
        base_fuels[n] = tech
    return m, base_fuels


def call(model, base_fuels, source):
    """Returns (result, printed output)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        used = model._allocate_base_year_shares(base_fuels, source)
    return used, out.getvalue()


def test_auto_uses_rasters_when_every_stove_has_pop_sqkm():
    m, bf = make_model({"Biogas", "Electricity", "Trad"})
    used, _ = call(m, bf, 'auto')
    assert used == 'rasters'
    assert m.allocated == []


def test_auto_falls_back_to_tech_specs_when_one_stove_is_missing():
    m, bf = make_model({"Biogas", "Electricity"})
    used, printed = call(m, bf, 'auto')
    assert used == 'tech_specs'
    assert m.allocated == [["Biogas", "Electricity", "Trad"]]
    assert "Trad" in printed


def test_auto_uses_tech_specs_when_no_stove_has_pop_sqkm():
    m, bf = make_model(set())
    used, _ = call(m, bf, 'auto')
    assert used == 'tech_specs'
    assert m.allocated == [["Biogas", "Electricity", "Trad"]]


def test_tech_specs_overwrites_pre_set_pop_sqkm():
    m, bf = make_model({"Biogas", "Electricity", "Trad"})
    used, _ = call(m, bf, 'tech_specs')
    assert used == 'tech_specs'
    assert m.allocated == [["Biogas", "Electricity", "Trad"]]


def test_rasters_raises_and_names_every_missing_stove():
    m, bf = make_model({"Biogas"})
    with pytest.raises(ValueError) as excinfo:
        m._allocate_base_year_shares(bf, 'rasters')
    assert "Electricity" in str(excinfo.value)
    assert "Trad" in str(excinfo.value)
    assert m.allocated == []


def test_rasters_raises_when_no_stove_has_pop_sqkm():
    m, bf = make_model(set())
    with pytest.raises(ValueError, match="Biogas"):
        m._allocate_base_year_shares(bf, 'rasters')


def test_unknown_value_raises():
    m, bf = make_model({"Biogas", "Electricity", "Trad"})
    with pytest.raises(ValueError, match="base_year_shares"):
        m._allocate_base_year_shares(bf, 'tech-specs')
    assert m.allocated == []


def test_tech_specs_without_biogas_raises_before_allocating():
    m, bf = make_model(set(), names=("LPG", "Trad"))
    with pytest.raises(ValueError, match="Biogas"):
        m._allocate_base_year_shares(bf, 'tech_specs')
    assert m.allocated == []


def test_source_is_printed_on_every_run():
    m, bf = make_model({"Biogas", "Electricity", "Trad"})
    _, printed = call(m, bf, 'rasters')
    assert "pop_sqkm" in printed


class _Stop(Exception):
    """Raised by the stubbed ``set_base_fuel`` so ``run`` stops right after the base fuel block."""


def make_run_model(base_fuel):
    """A model carrying only what ``run`` touches before and inside the base fuel block."""
    m = OnStove.__new__(OnStove)
    m.specs = {"country_name": "Toy"}
    m._replace_dict = {}
    m.base_fuel = base_fuel
    m.techs = {}
    m.seen = []
    m.get_value_of_time = lambda: None

    def _set_base_fuel(techs, **kwargs):
        m.seen.append(kwargs.get('base_year_shares'))
        raise _Stop

    m.set_base_fuel = _set_base_fuel
    return m


def test_run_forwards_base_year_shares_to_set_base_fuel():
    m = make_run_model(None)
    with pytest.raises(_Stop):
        OnStove.run(m, technologies=[], base_year_shares='tech_specs')
    assert m.seen == ['tech_specs']


def test_run_raises_when_an_explicit_source_cannot_be_honoured():
    m = make_run_model(object())          # base fuel already built, set_base_fuel will not run
    with pytest.raises(ValueError, match="base_fuel = None"):
        OnStove.run(m, technologies=[], base_year_shares='tech_specs')
    assert m.seen == []


def test_run_rejects_an_unknown_value_before_doing_any_work():
    m = make_run_model(None)

    def _boom():
        raise AssertionError("run did work before validating base_year_shares")

    m.get_value_of_time = _boom
    with pytest.raises(ValueError, match="base_year_shares"):
        OnStove.run(m, technologies=[], base_year_shares='tech-specs')
    assert m.seen == []


def test_set_base_fuel_rejects_an_unknown_value_before_doing_any_work():
    m = OnStove.__new__(OnStove)          # no techs attribute: reaching the body would AttributeError
    m.specs = {"country_name": "Toy"}
    with pytest.raises(ValueError, match="base_year_shares"):
        m.set_base_fuel(techs=[], base_year_shares='raster')


def test_run_with_auto_does_not_raise_on_a_cached_base_fuel():
    m = make_run_model(object())
    try:
        OnStove.run(m, technologies=[])
    except Exception as error:            # whatever run reaches next, it must not be the guard
        assert "base_fuel = None" not in str(error)
    assert m.seen == []
