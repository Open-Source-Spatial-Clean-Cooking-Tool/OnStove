"""Diagnostics and attribution sensitivity for OnStove.switching_matrix.

The switching matrix is two different things stacked together. Its column marginals -- how many
people move onto each stove -- come straight out of the optimization and are a hard model output.
Its row marginals and individual cells are an attribution: the LP scores every stove against one
composite ``base_fuel`` per settlement, so a switcher carries no memory of what it came off, and any
split of the switchers across the stoves they left reproduces the same objective value.

``switching_matrix`` closes that gap by drawing switchers from the displaceable pool in proportion to
that pool's local composition. This module does two things with that choice:

1. Checks it against the base year population it is drawing from, since nothing in the method itself
   does (:func:`diagnose`).
2. Re-runs the attribution under three alternative rules, so the spread across them measures how much
   of the reported matrix is the optimization and how much is the assumption (:func:`sensitivity`).

Reads the exported results csv rather than the model pickle, so it runs in seconds and needs no GIS
stack. The stove-to-column mapping mirrors the assignment made in the notebook.
"""

import argparse
import os

import numpy as np
import pandas as pd

# Base year share columns, as assigned to each stove's pop_sqkm in the notebook. Keyed by
# Technology.name, which is what set_base_fuel keys base_fuel_pool and base_fuel_weights by.
CURRENT_COL = {
    'Collected_Traditional_Biomass': 'firewood_trad_current',
    'Traditional charcoal': 'charcoal_trad_current',
    'Dung': 'dung_current',
    'Kerosene': 'kerosene_current',
    'Biomass ICS': 'firewood_ics_current',
    'Charcoal ICS': 'charcoal_ics_current',
    'Electricity': 'electricity_current',
    'LPG': 'lpg_current',
    'Solar': 'solar_current',
    'Biogas': 'biogas_current',
}

# Stoves carrying in_target = False in tech_specs.csv, plus Kerosene and Charcoal ICS which the
# notebook sets. These are the only stoves the optimization is able to empty, so the only stoves a
# switcher can come from. Results exported before Charcoal ICS was marked displaceable need
# --legacy-pool, which drops it back out and reproduces the attribution those runs shipped with.
POOL = ['Collected_Traditional_Biomass', 'Traditional charcoal', 'Charcoal ICS', 'Dung', 'Kerosene']
LEGACY_POOL = [n for n in POOL if n != 'Charcoal ICS']

# Assigned share columns that are not themselves in the pool.
DESTINATIONS = ['Biogas', 'Biomass ICS', 'Electricity', 'LPG', 'Solar']

# Kitchen concentration each stove exposes its users to, from tech_specs.csv. Orders the two greedy
# attributions; firewood and dung tie, and a tie is drawn from together.
PM25 = {
    'Collected_Traditional_Biomass': 855.0,
    'Dung': 855.0,
    'Traditional charcoal': 256.0,
    'Charcoal ICS': 185.0,
    'Kerosene': 55.0,
}


def load(path, quantity='Calibrated_pop'):
    """Reads the columns the attribution needs out of an exported results csv."""
    cols = {'Name', 'IsUrban', quantity}
    cols |= {CURRENT_COL[n] for n in POOL + DESTINATIONS}
    cols |= set(DESTINATIONS)
    gdf = pd.read_csv(path, usecols=lambda c: c in cols)
    missing = cols - set(gdf.columns)
    if missing:
        raise ValueError(f"{os.path.basename(path)} is missing {sorted(missing)}")
    return gdf


def _flows(gdf, quantity):
    """The pieces every attribution rule shares.

    Returns the movers onto each destination, the base year population on each pool stove and the
    pool weights, all per settlement. Mirrors switching_matrix and _tech_current_share: shares are
    read off pop_sqkm, clipped into [0, 1], and a stove losing ground contributes zero rather than a
    negative because the model has no mechanism for moving people back.
    """
    counted = gdf[quantity].to_numpy(dtype=float)

    moved = np.column_stack([
        np.clip(gdf[t].fillna(0.0).to_numpy(dtype=float)
                - np.clip(gdf[CURRENT_COL[t]].fillna(0.0).to_numpy(dtype=float) / 100, 0.0, 1.0),
                0.0, None) * counted
        for t in DESTINATIONS])

    current = np.column_stack([
        np.clip(gdf[CURRENT_COL[s]].fillna(0.0).to_numpy(dtype=float) / 100, 0.0, 1.0)
        for s in POOL])
    available = current * counted[:, None]

    # Renormalised over the pool, which is what set_base_fuel(displaceable_only=True) stores. Where a
    # settlement holds no displaceable population the composite falls back to the all-stove
    # weighting, under which every pool stove weighs zero, so nothing is attributed there at all.
    pool_share = current.sum(axis=1)
    has_pool = pool_share > 0
    weights = np.divide(current, np.where(has_pool, pool_share, 1.0)[:, None],
                        out=np.zeros_like(current), where=has_pool[:, None])

    return moved, available, weights, has_pool


def _greedy(moved, available, order):
    """Draws every switcher off the stoves in ``order``, exhausting each before starting the next.

    Ties in ``order`` are drawn from together, in proportion to what each holds.
    """
    demand = moved.sum(axis=1)
    drawn = np.zeros_like(available)
    remaining = demand.copy()

    for tier in order:
        capacity = available[:, tier].sum(axis=1)
        take = np.minimum(remaining, capacity)
        split = np.divide(available[:, tier], np.where(capacity > 0, capacity, 1.0)[:, None],
                          out=np.zeros((len(demand), len(tier))), where=(capacity > 0)[:, None])
        drawn[:, tier] = split * take[:, None]
        remaining -= take

    return drawn


def _capped(moved, available):
    """Proportional, but no stove gives up more people than it has.

    Water fills: allocates in proportion to the pool, caps whatever overflows at what that stove
    holds, and redistributes the excess across the stoves with room left, until nothing overflows.
    """
    demand = moved.sum(axis=1)
    drawn = np.zeros_like(available)
    open_ = available > 0
    remaining = demand.copy()

    for _ in range(len(POOL)):
        room = np.where(open_, available - drawn, 0.0)
        total_room = room.sum(axis=1)
        active = (remaining > 1e-9) & (total_room > 1e-9)
        if not active.any():
            break
        share = np.divide(room, np.where(total_room > 0, total_room, 1.0)[:, None],
                          out=np.zeros_like(room), where=(total_room > 0)[:, None])
        allocation = np.minimum(share * remaining[:, None], room)
        drawn += np.where(active[:, None], allocation, 0.0)
        remaining = np.maximum(demand - drawn.sum(axis=1), 0.0)
        open_ &= (available - drawn) > 1e-9

    return drawn


def _matrix(moved, drawn, index, groupby=None):
    """Spreads each stove's donated population across the destinations, in proportion to the movers.

    The rule fixes how many people leave each stove; which destination they end up at is fixed by the
    optimization, so the two compose.
    """
    demand = moved.sum(axis=1)
    split = np.divide(moved, np.where(demand > 0, demand, 1.0)[:, None],
                      out=np.zeros_like(moved), where=(demand > 0)[:, None])
    cells = drawn[:, :, None] * split[:, None, :]

    if groupby is None:
        return pd.DataFrame(cells.sum(axis=0), index=POOL, columns=DESTINATIONS)

    frame = pd.DataFrame(cells.reshape(len(demand), -1),
                         columns=pd.MultiIndex.from_product([POOL, DESTINATIONS]), index=index)
    out = frame.groupby(groupby).sum().stack(level=0, future_stack=True)
    out.index.names = [groupby.name, 'left']
    return out.sort_index()


def _tiers(dirtiest_first):
    """Groups the pool into tiers of equal pm25, ordered so the greedy rules empty one tier at a time.

    Derived from PM25 rather than written out, so changing the pool reorders the tiers with it.
    """
    levels = sorted({PM25[name] for name in POOL}, reverse=dirtiest_first)
    return [[i for i, name in enumerate(POOL) if PM25[name] == level] for level in levels]


RULES = {
    'proportional': lambda moved, available, weights: weights * moved.sum(axis=1)[:, None],
    'capped proportional': lambda moved, available, weights: _capped(moved, available),
    'dirtiest first': lambda moved, available, weights: _greedy(moved, available, _tiers(True)),
    'cleanest first': lambda moved, available, weights: _greedy(moved, available, _tiers(False)),
}


def diagnose(gdf, quantity='Calibrated_pop'):
    """Checks the shipped attribution against the base year population it draws from.

    Nothing in switching_matrix reconciles the two. Every destination independently multiplies its
    movers by the pool weights, so the totals drawn off a stove are never compared with what that
    stove actually held, and settlements holding no displaceable population drop out of the matrix
    even when people move there.
    """
    moved, available, weights, has_pool = _flows(gdf, quantity)
    counted = gdf[quantity].to_numpy(dtype=float)
    drawn = weights * moved.sum(axis=1)[:, None]

    overdraw = np.clip(drawn - available, 0.0, None)
    rows_over = (overdraw > 1e-6).any(axis=1)

    report = {
        'settlements': len(gdf),
        'population': counted.sum(),
        'movers (column marginals)': moved.sum(),
        'attributed to a source stove': drawn.sum(),
        'stranded: moved where no displaceable population': moved.sum(axis=1)[~has_pool].sum(),
        'settlements with no displaceable population': int((~has_pool).sum()),
        'overdrawn: attributed beyond base year population': overdraw.sum(),
        'settlements overdrawing a source': int(rows_over.sum()),
        'population in those settlements': counted[rows_over].sum(),
    }
    per_source = pd.DataFrame({
        'base year population': available.sum(axis=0),
        'attributed as leaving': drawn.sum(axis=0),
        'overdrawn': overdraw.sum(axis=0),
    }, index=POOL)
    per_source['overdrawn %'] = np.divide(
        per_source['overdrawn'] * 100, per_source['base year population'],
        out=np.zeros(len(POOL)), where=per_source['base year population'] > 0)
    return report, per_source


def sensitivity(gdf, quantity='Calibrated_pop'):
    """Runs every attribution rule and returns the matrices plus the spread of the row marginals."""
    moved, available, weights, _ = _flows(gdf, quantity)
    matrices = {name: _matrix(moved, rule(moved, available, weights), gdf.index)
                for name, rule in RULES.items()}

    rows = pd.DataFrame({name: m.sum(axis=1) for name, m in matrices.items()})
    rows.loc['TOTAL ATTRIBUTED'] = rows.sum()
    # Capping cannot place a switcher the pool has no room for, so the rules that respect capacity
    # leave a residue unattributed. The movers themselves are unchanged; what shrinks is how much of
    # them the matrix can trace to a source.
    rows.loc['unattributed'] = moved.sum() - rows.loc['TOTAL ATTRIBUTED']
    rows.loc['MOVERS (model output)'] = moved.sum()
    capacity_aware = [n for n in RULES if n != 'proportional']
    spread = pd.DataFrame({
        'shipped (proportional)': rows['proportional'],
        'min': rows[capacity_aware].min(axis=1),
        'max': rows[capacity_aware].max(axis=1),
    })
    spread['range'] = spread['max'] - spread['min']
    spread['range as % of shipped'] = np.divide(
        spread['range'] * 100, spread['shipped (proportional)'],
        out=np.zeros(len(spread)), where=spread['shipped (proportional)'] > 0)
    return matrices, rows, spread


def _fmt(frame):
    return frame.to_string(float_format=lambda v: f"{v:,.0f}".replace(',', ' '))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('results', nargs='+', help='exported results csv(s)')
    parser.add_argument('--quantity', default='Calibrated_pop',
                        help='column to count in; pass Households to count households')
    parser.add_argument('--outdir', default=None, help='directory to write the matrices to')
    parser.add_argument('--legacy-pool', action='store_true',
                        help='drop Charcoal ICS back out of the pool, to audit results exported '
                             'before it was marked displaceable')
    args = parser.parse_args()

    if args.legacy_pool:
        global POOL
        POOL = LEGACY_POOL
        print("Using the legacy pool: Charcoal ICS excluded.")

    for path in args.results:
        scenario = os.path.basename(path).replace('results_', '').replace('.csv', '')
        print(f"\n{'=' * 78}\n{scenario.upper()}  ({args.quantity})\n{'=' * 78}")

        gdf = load(path, args.quantity)
        report, per_source = diagnose(gdf, args.quantity)

        print("\n-- DIAGNOSTIC --")
        for key, value in report.items():
            print(f"  {key:<52} {value:>18,.0f}".replace(',', ' '))
        print("\n" + _fmt(per_source))

        matrices, rows, spread = sensitivity(gdf, args.quantity)
        print("\n-- SENSITIVITY: people leaving each stove, by attribution rule --")
        print(_fmt(rows))
        print("\n-- SPREAD ACROSS THE CAPACITY AWARE RULES (pure ordering sensitivity) --")
        print(_fmt(spread[['shipped (proportional)', 'min', 'max', 'range']]))
        print(spread['range as % of shipped'].to_string(float_format=lambda v: f"{v:.1f}%"))

        columns = pd.DataFrame({name: m.sum(axis=0) for name, m in matrices.items()})
        print("\n-- COLUMN MARGINALS --")
        print("   Movers onto each stove are a hard model output and do not depend on the rule. What")
        print("   varies below is only how much of them each rule can trace back to a source stove.")
        print(_fmt(columns))

        if args.outdir:
            os.makedirs(args.outdir, exist_ok=True)
            for name, matrix in matrices.items():
                slug = name.replace(' ', '_')
                matrix.to_csv(os.path.join(args.outdir, f'switching_{scenario}_{slug}.csv'))
            spread.to_csv(os.path.join(args.outdir, f'switching_{scenario}_spread.csv'))
            print(f"\nWrote matrices to {args.outdir}")


if __name__ == '__main__':
    main()
