# Selecting the source of base-year stove shares

**Date:** 2026-11-25
**Size:** small change
**Supersedes:** 2026-11-25-csv-current-share-fallback-design.md (not built; the
`_techshare_allocation` call was uncommented instead)

## Intent and why

Base-year adoption per settlement lives in `Technology.pop_sqkm`. There are two ways
to fill it:

- **rasters** — the notebook assigns it from the DHS-derived `*_current` columns of
  `gdf` before `run()`;
- **tech_specs** — `OnStove._techshare_allocation` derives it from
  `current_share_urban` / `current_share_rural` in `tech_specs.csv`.

`_techshare_allocation` overwrites `pop_sqkm` unconditionally, so the two cannot
coexist. Choosing between them currently means commenting its call in or out at
`model.py:1626`. This change makes it a run-time argument so both can be run and
compared without editing the source.

## Goals

- `country.run(...)` can produce either base year from the same inputs.
- Which source was used is printed on every run; it is never a silent choice.
- An explicit request that cannot be honoured fails loudly instead of quietly doing
  something else.

## Non-goals

- Changing `_techshare_allocation` itself, or what it computes.
- Changing the notebook, `tech_specs.csv`, or any Ethiopia input.
- Merging the two sources. A run uses one or the other for every stove.

## Constraints

- `run()` caches the base fuel (`if self.base_fuel is None:` at `model.py:2218`) and
  nothing ever resets `base_fuel` to `None` outside `__init__`. A second `run()` on the
  same object skips `set_base_fuel`, so a `base_year_shares` passed there would be
  accepted and ignored.
- `set_base_fuel` has one production caller, `model.py:2223`, plus
  `onstove/tests/test_model_prep.py:141`. Both keep working on the default.
- `_techshare_allocation` is keyed on `tech.name` ("Biogas", "Electricity"
  hard-coded) and takes the `base_fuels` dict, which is already keyed that way.

## Approaches considered

1. **`base_year_shares` parameter on `set_base_fuel` and `run`.** *Chosen.*
2. **Auto-detect only, no parameter** — run `_techshare_allocation` when no stove has
   `pop_sqkm`. Rejected: the choice stays implicit, made by commenting notebook cells
   in and out, and nothing in the run records which path was taken.

## The change

### `base_year_shares: str = 'auto'`

Added to `set_base_fuel` and to `run`, which forwards it.

| value | behaviour |
|-------|-----------|
| `'auto'` | use the pre-set `pop_sqkm` if **every** base-fuel stove has it; otherwise derive all of them from the tech specs |
| `'rasters'` | use the pre-set `pop_sqkm`; raise naming the stoves that lack it |
| `'tech_specs'` | always run `_techshare_allocation`, discarding any pre-set `pop_sqkm` |

A partial state under `'auto'` falls back to the tech specs **for every stove**, not
just the missing ones, so the result always sums to 1 per settlement. It prints a line
naming the stoves that were missing, because that path discards pre-set values.

### New `OnStove._allocate_base_year_shares(base_fuels, source) -> str`

Holds the decision, calls `_techshare_allocation` when the answer is `tech_specs`,
prints the source used, and returns it. Replaces the bare call at `model.py:1626`.
Validates `source` and raises on an unknown value.

### The cached base fuel

In `run`, when `base_year_shares` is given explicitly and `self.base_fuel` is already
set, raise rather than ignore it:

    base_year_shares='tech_specs' was given but the base fuel is already built, so
    set_base_fuel will not run. Set <model>.base_fuel = None, or reload the model,
    before running again.

`'auto'` keeps today's behaviour and does not raise, so no existing script changes.

## What is NOT included, and why

No per-stove provenance stamp. I considered marking the stoves `_techshare_allocation`
writes so a later `'auto'` run would ignore CSV-derived values. The base-fuel guard
above already forces a reload or an explicit `base_fuel = None` between runs, which
clears the question, and the printed source makes the choice visible either way. One
less piece of hidden state.

## Verification

- `test_share_lp.py` and `test_conditional_opt_solver.py` still pass.
- `test_model_prep.py:141` still passes unchanged on the default.
- New tests: `'rasters'` with a stove missing `pop_sqkm` raises and names it; `'auto'`
  with one stove missing falls back to tech specs for all; `'tech_specs'` overwrites a
  pre-set `pop_sqkm`; an unknown value raises.

## Known data caveat, not addressed here

`tech_specs.csv` has no `current_share_urban` / `current_share_rural` rows for
`Traditional_Charcoal` or `Charcoal ICS`, and zeros for `Dung`. Under `'tech_specs'`
all three get a base-year share of exactly zero, against 5.0%, 2.4% and 1.6% from the
rasters, which collapses the displaceable pool to firewood. Comparing the two paths
meaningfully needs those rows added to the csv. That is input data, not code.
