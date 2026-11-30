# Base-year share source selection — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a run choose whether base-year stove shares come from pre-set `pop_sqkm` (DHS rasters) or from `tech_specs.csv`, without editing the source.

**Architecture:** A new private `OnStove._allocate_base_year_shares` owns the decision and replaces the bare `self._techshare_allocation(base_fuels)` call inside `set_base_fuel`. A `base_year_shares` keyword is threaded from `run` through `set_base_fuel` into it. `run` additionally refuses an explicit request it cannot honour because the base fuel is already cached.

**Tech Stack:** Python 3, pandas, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-25-base-year-share-source-design.md`

## Global Constraints

- Default `base_year_shares='auto'` everywhere; no existing caller changes behaviour.
- `_techshare_allocation` is not modified.
- Messages use the existing `f'[{self.specs["country_name"]}] ...'` prefix used throughout `model.py`.
- Tests follow `onstove/tests/test_conditional_opt_solver.py`: `OnStove.__new__` plus `types.SimpleNamespace` technologies, no raster data.
- **Test runner:** `pytest` is not installed in the `stove_shares` conda env, and both base `anaconda3` and `onstove_dev` fail before collection (broken numpy / interpreter crash). Use `C:/Users/babak/anaconda3/envs/stove_shares/python.exe` with the pytest shim at `<scratchpad>/shim/pytest.py` on `sys.path`, which supports `approx`, `mark.parametrize`, `raises`, `MonkeyPatch` but **not** the `capsys` fixture. Where a step's test takes `capsys`, capture stdout with `contextlib.redirect_stdout` instead when running under the shim.
- `onstove/tests/test_model_prep.py:141` calls `set_base_fuel` with no keyword, so it is covered by signature compatibility; it needs the full raster inputs and is not run as part of this work.

## Review Focus

- A typo'd value (`'tech-specs'`, `'raster'`) must raise, not silently behave like `'auto'`. Covered in Task 1, Step 1.
- `base_year_shares='rasters'` when **no** stove has `pop_sqkm` must raise and list all of them, not just report "some missing". Covered in Task 1, Step 1.
- A second `run(...)` with the default `'auto'` must **not** raise — the existing notebook calls `run` and may be re-run. Covered in Task 2, Step 1.
- `base_year_shares='tech_specs'` on a model whose base fuels lack `"Biogas"` or `"Electricity"` would `KeyError` deep inside `_techshare_allocation`; it must raise a named error at the decision point instead. Covered in Task 1, Step 1.
- `set_base_fuel` with exactly one base fuel returns at `model.py:1594` and never reaches the decision, so `base_year_shares` is a no-op there. This is correct — a single base fuel needs no allocation — but must be stated in the docstring. Covered in Task 1, Step 3.

---

### Task 1: The decision, and `set_base_fuel`'s parameter

**Files:**
- Modify: `onstove/model.py` — `set_base_fuel` signature at 1530-1531, its docstring, the call at 1626; new method inserted immediately before `set_base_fuel`
- Test: `onstove/tests/test_base_year_shares.py` (create)

**Interfaces:**
- Consumes: `OnStove._techshare_allocation(tech_dict: dict) -> None`, existing, unmodified.
- Produces:
  - `OnStove._allocate_base_year_shares(self, base_fuels: dict, source: str = 'auto') -> str` — returns `'rasters'` or `'tech_specs'`, the source actually used.
  - `OnStove.set_base_fuel(self, techs=None, displaceable_only=True, displaceable=None, base_year_shares: str = 'auto')`

- [ ] **Step 1: Write the failing tests**

Create `onstove/tests/test_base_year_shares.py`. The helper builds a model carrying only what the decision reads, and records whether `_techshare_allocation` ran.

```python
import types
import pandas as pd
import pytest
from onstove.model import OnStove

def make_model(pop_sqkm_on, names=("Biogas", "Electricity", "Trad")):
    """`pop_sqkm_on` is the set of names that already have pop_sqkm set."""
    m = OnStove.__new__(OnStove)
    m.specs = {"country_name": "Toy"}
    m.gdf = pd.DataFrame(index=pd.RangeIndex(4))
    m.allocated = []
    m._techshare_allocation = lambda d: m.allocated.append(sorted(d))
    base_fuels = {}
    for n in names:
        t = types.SimpleNamespace()
        if n in pop_sqkm_on:
            t.pop_sqkm = pd.Series(0.25, index=m.gdf.index)
        base_fuels[n] = t
    return m, base_fuels

def test_auto_uses_rasters_when_every_stove_has_pop_sqkm():
    m, bf = make_model({"Biogas", "Electricity", "Trad"})
    assert m._allocate_base_year_shares(bf, 'auto') == 'rasters'
    assert m.allocated == []

def test_auto_falls_back_to_tech_specs_when_one_stove_is_missing(capsys):
    m, bf = make_model({"Biogas", "Electricity"})
    assert m._allocate_base_year_shares(bf, 'auto') == 'tech_specs'
    assert m.allocated == [["Biogas", "Electricity", "Trad"]]
    assert "Trad" in capsys.readouterr().out

def test_auto_uses_tech_specs_when_no_stove_has_pop_sqkm():
    m, bf = make_model(set())
    assert m._allocate_base_year_shares(bf, 'auto') == 'tech_specs'
    assert m.allocated == [["Biogas", "Electricity", "Trad"]]

def test_tech_specs_overwrites_pre_set_pop_sqkm():
    m, bf = make_model({"Biogas", "Electricity", "Trad"})
    assert m._allocate_base_year_shares(bf, 'tech_specs') == 'tech_specs'
    assert m.allocated == [["Biogas", "Electricity", "Trad"]]

def test_rasters_raises_and_names_every_missing_stove():
    m, bf = make_model({"Biogas"})
    with pytest.raises(ValueError) as e:
        m._allocate_base_year_shares(bf, 'rasters')
    assert "Electricity" in str(e.value) and "Trad" in str(e.value)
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

def test_source_is_printed_on_every_run(capsys):
    m, bf = make_model({"Biogas", "Electricity", "Trad"})
    m._allocate_base_year_shares(bf, 'rasters')
    assert "pop_sqkm" in capsys.readouterr().out
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest onstove/tests/test_base_year_shares.py -v`
Expected: FAIL, `AttributeError: 'OnStove' object has no attribute '_allocate_base_year_shares'`

- [ ] **Step 3: Implement `_allocate_base_year_shares(self, base_fuels: dict, source: str = 'auto') -> str` in `onstove/model.py`**

Insert it immediately before `set_base_fuel`. Order of checks, which the tests pin:

1. `source` not in `('auto', 'rasters', 'tech_specs')` → `ValueError` whose message contains `base_year_shares` and the offending value.
2. `missing = sorted(n for n, t in base_fuels.items() if getattr(t, 'pop_sqkm', None) is None)`.
3. `'rasters'` and `missing` → `ValueError` listing every name in `missing`.
4. `'auto'` → `used = 'tech_specs' if missing else 'rasters'`; when `missing` is a non-empty strict subset of `base_fuels`, print a line naming the missing stoves and saying the pre-set values are discarded.
5. When `used == 'tech_specs'`: if `"Biogas"` or `"Electricity"` is absent from `base_fuels`, `ValueError` naming the absent one(s) **before** calling anything; otherwise `self._techshare_allocation(base_fuels)`.
6. Print the source used with the `[country_name]` prefix — the word `pop_sqkm` for the rasters case, `tech specs` for the other. Return `used`.

Then change `set_base_fuel`'s signature to add `base_year_shares: str = 'auto'`, replace line 1626 with `self._allocate_base_year_shares(base_fuels, base_year_shares)`, and add to its docstring a `base_year_shares` parameter entry plus one sentence saying it has no effect when there is exactly one base fuel, because that branch returns before any allocation.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest onstove/tests/test_base_year_shares.py -v`
Expected: 9 passed

- [ ] **Step 5: Check nothing else broke**

Run: `pytest onstove/tests/test_share_lp.py onstove/tests/test_conditional_opt_solver.py -q`
Expected: 38 passed

- [ ] **Step 6: Commit**

```bash
git add onstove/model.py onstove/tests/test_base_year_shares.py
git commit -m "Add base_year_shares selection to set_base_fuel"
```

---

### Task 2: `run`'s parameter and the cached base fuel

**Files:**
- Modify: `onstove/model.py` — `run` signature at 2161-2162, its docstring, the `if self.base_fuel is None:` block at 2218-2223
- Test: `onstove/tests/test_base_year_shares.py` (append)

**Interfaces:**
- Consumes: `OnStove.set_base_fuel(..., base_year_shares: str = 'auto')` from Task 1.
- Produces: `OnStove.run(self, technologies='all', tol=0.001, restriction=True, optimization=False, solver='decomposition', base_year_shares: str = 'auto')`

- [ ] **Step 1: Write the failing tests**

Append to `onstove/tests/test_base_year_shares.py`. These drive only the guard, so `run` is allowed to fail on whatever it reaches after the base-fuel block; the assertions are on `m.seen` and on the message.

```python
def make_run_model(base_fuel):
    m = OnStove.__new__(OnStove)
    m.specs = {"country_name": "Toy"}
    m._replace_dict = {}
    m.base_fuel = base_fuel
    m.techs = {}
    m.seen = []
    m.get_value_of_time = lambda: None
    m.set_base_fuel = lambda techs, **kw: m.seen.append(kw.get('base_year_shares'))
    return m

def test_run_forwards_base_year_shares_to_set_base_fuel():
    m = make_run_model(None)
    with pytest.raises(Exception):
        OnStove.run(m, technologies=[], base_year_shares='tech_specs')
    assert m.seen == ['tech_specs']

def test_run_raises_when_an_explicit_source_cannot_be_honoured():
    m = make_run_model(object())          # base fuel already built
    with pytest.raises(ValueError, match="base_fuel = None"):
        OnStove.run(m, technologies=[], base_year_shares='tech_specs')
    assert m.seen == []

def test_run_with_auto_does_not_raise_on_a_cached_base_fuel():
    m = make_run_model(object())
    try:
        OnStove.run(m, technologies=[])
    except ValueError as e:
        assert "base_fuel = None" not in str(e)
    except Exception:
        pass
    assert m.seen == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest onstove/tests/test_base_year_shares.py -k run -v`
Expected: FAIL, `run() got an unexpected keyword argument 'base_year_shares'`

- [ ] **Step 3: Implement the parameter and guard in `OnStove.run`**

Add `base_year_shares: str = 'auto'` to the signature and document it in the docstring, cross-referencing `set_base_fuel`.

Before the `if self.base_fuel is None:` test at 2218, raise `ValueError` when `base_year_shares != 'auto'` and `self.base_fuel is not None`. The message states the requested value, that `set_base_fuel` will not run, and the exact remedy: `Set <model>.base_fuel = None, or reload the model, before running again.`

Inside the branch, pass it through: `self.set_base_fuel(list(self.techs.values()), base_year_shares=base_year_shares)`.

Delete the two stale comment lines at 2221-2222 that point at the commented-out call.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest onstove/tests/test_base_year_shares.py -v`
Expected: 12 passed

- [ ] **Step 5: Check nothing else broke**

Run: `pytest onstove/tests/test_share_lp.py onstove/tests/test_conditional_opt_solver.py -q`
Expected: 38 passed

- [ ] **Step 6: Commit**

```bash
git add onstove/model.py onstove/tests/test_base_year_shares.py
git commit -m "Thread base_year_shares through run and guard the cached base fuel"
```
