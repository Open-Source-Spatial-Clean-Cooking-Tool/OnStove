# CSV fallback for base-year stove shares

**Date:** 2026-11-25
**Size:** small change

## Intent and why

`Technology.pop_sqkm` holds the base-year share of a settlement's population cooking
with each stove. It is never initialised by `Technology.__init__`, and the only code
that writes it is `OnStove._techshare_allocation`, whose call site is commented out at
`model.py:1627`. In the Ethiopia study it is set by the notebook from DHS-derived
rasters (`country.techs[...].pop_sqkm = country.gdf["<fuel>_current"]/100`).

Most OnStove studies do not have per-settlement base-year rasters. They have national
urban and rural shares in `tech_specs.csv` (`current_share_urban`, `current_share_rural`).
For those studies the model does not degrade gracefully — it raises `AttributeError` in
`get_clean_cooking_access` (`model.py:1766`), before any of the new switching code runs.

This change makes `tech_specs.csv` a working source for base-year shares.

## Goals

- A model that sets no `pop_sqkm` anywhere runs end to end, using the CSV shares.
- Every part of the calculation reads the same number. No path keeps raw `pop_sqkm`
  while another uses the CSV value.
- Where `pop_sqkm` is set, behaviour is unchanged.

## Non-goals

- Reproducing `_techshare_allocation`'s spatial placement within urban and rural areas
  (putting electricity users in electrified cells rather than spreading them evenly).
  The fallback is a flat urban/rural split.
- Un-commenting `_techshare_allocation` or changing it in any way.
- Changing `tech_specs.csv`, the notebook, or any Ethiopia input.

## Anti-goals

- Silently substituting the CSV value where `pop_sqkm` exists but is wrong, empty or
  misaligned. The fallback triggers on the attribute being **absent**, never on it
  being zero or NaN.

## Constraints

- `self.gdf['IsUrban']` must exist. It already must: `_techshare_sumtoone`,
  `_pop_tech`, `_ecooking_adjustment` and `_techshare_allocation` all read it, and
  `calibrate_urban_rural_split` creates it long before `run`. Missing it raises a
  named error rather than defaulting everyone to rural.
- The urban test is `IsUrban > 20`, matching `model.py:1329`, `1445`, `1472`, `1894`.
- `base_fuels` is keyed by `tech.name` while `self.techs` is keyed by the CSV `Fuel`
  column, and the two differ (`Traditional charcoal` vs `Traditional_Charcoal`). The
  helper therefore takes the **technology object**, not a name.
- By the time anything reads a base-year share inside `set_base_fuel`, three things
  have already adjusted the CSV values: `_techshare_sumtoone` (each sums to 1 across
  stoves), `_ecooking_adjustment` (Electricity capped at the real electrification
  rate), `_biogas_adjustment` (Biogas capped at the feasible rural share). The
  fallback therefore needs no renormalisation and no capacity cap.

## Approaches considered

1. **Fallback inside `_tech_current_share` only.** Smallest diff. Rejected: a CSV-only
   model crashes in `get_clean_cooking_access` before that method is reached, and for a
   mixed model it would make `set_base_fuel`'s composite weights disagree with
   `_switching_share`'s current term.
2. **One helper, used by all four readers of `pop_sqkm`.** *Chosen.* Predictable, no
   hidden dependencies, and it resolves the name-vs-key mismatch by taking the object.
3. **Auto-run `_techshare_allocation` when `pop_sqkm` is missing.** Five lines, and it
   adds spatial placement. Rejected: it hard-codes `"Biogas"` and `"Electricity"` as
   dict keys and raises `KeyError` on a model without both.

## The change

New `OnStove._current_share_of(tech, index) -> pd.Series`, placed next to the other
`_tech_*` helpers:

- If `pop_sqkm` is present, normalise it through `_tech_series(..., default=0.0)` and
  clip to `[0, 1]` — exactly today's behaviour.
- Otherwise build a Series over `self.gdf.index` holding `current_share_rural`, set
  `current_share_urban` where `IsUrban > 20`, then reindex onto `index` and clip.

Four call sites move onto it:

| file | line | now |
|------|------|-----|
| `model.py` | 1636 | `set_base_fuel` composite weights — pass `tech`, not the name |
| `model.py` | 1766 | `get_clean_cooking_access` — replaces the bare `tech.pop_sqkm` |
| `model.py` | 3003 | `_tech_current_share` becomes a two-line by-name wrapper |
| `technology.py` | 593 | `Technology._retained_share` — pass `self` |

Two of these gain a `[0, 1]` clip they did not have (1636 and `_retained_share`).

## Verification

- `onstove/tests/test_share_lp.py` and `test_conditional_opt_solver.py` still pass.
- One new test: a toy model with `current_share_urban` / `current_share_rural` set and
  no `pop_sqkm` anywhere returns the CSV split from `_tech_current_share`, and a toy
  model with `pop_sqkm` set returns `pop_sqkm` unchanged.

## Left to the builder

- Whether to emit a one-time `print` naming the stoves that fell back to the CSV.
  Recommendation: yes, one line, matching the existing `_techshare_sumtoone` and
  `_ecooking_adjustment` print style, so a user is never surprised about where their
  base-year shares came from.
