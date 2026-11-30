"""Stove-split figures: the population on each stove, as one stacked column per run.

Draws two figures from the results csvs the notebook exports to example/:

- ``pop_split_scenarios``: the conservative, moderate and aggressive optimisation runs side by side.
- ``pop_split_BAU_stacked``: the business-as-usual run on its own, which also carries Charcoal ICS.
  Named apart from the notebook's own ``pop_split_BAU.png`` so neither overwrites the other.

Both keep the same y scale, column width and plot height, so they line up when placed next to each other.
Each is saved as png, svg and pdf in example/ETH. Reads the csv rather than the model pickle, so it runs in
seconds and needs no GIS stack.
"""

import argparse
import os
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Stacked bottom to top, which is also the legend order.
SCENARIO_ORDER = ['Electricity', 'LPG', 'Biogas', 'Solar', 'Biomass ICS', 'Unassigned']
BAU_ORDER = ['Electricity', 'LPG', 'Biogas', 'Solar', 'Biomass ICS', 'Charcoal ICS', 'Unassigned']
FIGURES = {
    'scenarios': dict(out='pop_split_scenarios', order=SCENARIO_ORDER,
                      runs=[('conservative', 'Conservative'), ('moderate', 'Moderate'),
                            ('aggressive', 'Aggressive')]),
    'BAU': dict(out='pop_split_BAU_stacked', order=BAU_ORDER, runs=[('BAU', 'Business as usual')]),
}
# Every stove share column a results csv can carry. Any of these left out of a figure's order but holding
# population is reported, since the column would then fall short of the total.
STOVES = ['Electricity', 'LPG', 'Biogas', 'Solar', 'Biomass ICS', 'Charcoal ICS',
          'Collected_Traditional_Biomass', 'Unassigned']
# Unassigned is the share the model gives no stove, which keeps cooking on what it uses today.
DISPLAY = {'Unassigned': 'Traditional', 'Biomass ICS': 'Advanced biomass'}
COLORS = {'Electricity': '#FFB300', 'LPG': '#4363D8', 'Biogas': '#3CB44B', 'Solar': '#00C2C7',
          'Biomass ICS': '#911EB4', 'Charcoal ICS': '#AAB900', 'Unassigned': '#BDBDBD'}
INK, MUTED, RULE, SURFACE = '#1f1f1f', '#5c5c5c', '#d9d9d9', '#ffffff'

# Geometry in inches, so that a figure with one column keeps the scale of one with three.
DPI = 300
LEFT, RIGHT, TOP = 0.65, 0.2, 0.17
AX_H = 3.32
IN_PER_UNIT = 1.77
LEGEND_PAD, XLABEL_SPACE = 0.08, 0.5
YMAX = 132
BAR_W = 0.46
GAP_PT = 1.1
LABEL_FS, NOTE_FS = 7.5, 7


def name(t):
    return DISPLAY.get(t, t)


def pct(v, tot):
    share = 100.0 * v / tot
    # A visible sliver should never read 0%.
    step = Decimal('0.1') if share < 0.5 else Decimal(1)
    return '%s%%' % Decimal(repr(share)).quantize(step, rounding=ROUND_HALF_UP)


def lum(h):
    h = h.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def label_ink(fill):
    L = lum(fill)
    return '#ffffff' if 1.05 / (L + 0.05) >= (L + 0.05) / (lum(INK) + 0.05) else INK


def dodge(targets, gap):
    """Spread label heights so no two sit closer than gap, keeping each run centred on its targets."""
    groups = [[t] for t in sorted(targets)]
    merged = True
    while merged:
        merged = False
        out = [groups[0]]
        for g in groups[1:]:
            prev = out[-1]
            top_prev = sum(prev) / len(prev) + gap * (len(prev) - 1) / 2
            bot_this = sum(g) / len(g) - gap * (len(g) - 1) / 2
            if bot_this - top_prev < gap:
                out[-1] = prev + g
                merged = True
            else:
                out.append(g)
        groups = out
    ys = []
    for g in groups:
        c = sum(g) / len(g)
        ys += [c + gap * (i - (len(g) - 1) / 2) for i in range(len(g))]
    return ys


def totals(path):
    """Population and population on each stove, summed over settlements."""
    header = pd.read_csv(path, nrows=0).columns
    stoves = [s for s in STOVES if s in header]
    df = pd.read_csv(path, usecols=['Calibrated_pop'] + stoves)
    pop = df['Calibrated_pop']
    return float(pop.sum()), {s: float((df[s].fillna(0) * pop).sum()) for s in stoves}


def legend_handles(order):
    return [Patch(facecolor=COLORS[t], edgecolor='none', label=name(t)) for t in order]


def add_legend(fig, order, ncol, y):
    # Matplotlib fills a legend column by column; feed it the handles so it reads row by row instead.
    handles = legend_handles(order)
    nrow = -(-len(handles) // ncol)
    handles = [handles[r * ncol + c] for c in range(ncol) for r in range(nrow) if r * ncol + c < len(handles)]
    return fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, y),
                      ncol=ncol, frameon=False, fontsize=LABEL_FS, handlelength=1.0, handleheight=1.0,
                      handletextpad=0.4, columnspacing=1.2, borderaxespad=0)


def legend_size(order, ncol):
    fig = plt.figure(figsize=(12, 3), dpi=DPI)
    bb = add_legend(fig, order, ncol, 0).get_window_extent(fig.canvas.get_renderer())
    plt.close(fig)
    return bb.width / DPI, bb.height / DPI


def draw(cols, order, fig_w, ncol, leg_h):
    span = len(cols) + 0.2
    ax_w = span * IN_PER_UNIT
    bottom_in = LEGEND_PAD + leg_h + XLABEL_SPACE
    fig_h = TOP + AX_H + bottom_in
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes([LEFT / fig_w, bottom_in / fig_h, ax_w / fig_w, AX_H / fig_h])
    ax.set_facecolor(SURFACE)
    ax.set_xlim(-0.45, len(cols) - 0.25)
    ax.set_ylim(0, YMAX)
    rnd = fig.canvas.get_renderer()
    ppx = ax_w * DPI / span
    ppy = AX_H * DPI / YMAX
    pad = 3 * DPI / 72
    note_gap = NOTE_FS * 1.45 * DPI / 72 / ppy
    notes = []

    for x0, (_, pop, end) in enumerate(cols):
        bottom, small, segs = 0.0, [], []
        for t in order:
            v = end.get(t, 0.0)
            h = v / 1e6
            ax.bar(x0, h, bottom=bottom, width=BAR_W, color=COLORS[t], linewidth=0, zorder=3)
            if h > 0:
                segs.append((bottom, h))
            txt = pct(v, pop)
            probe = ax.text(0, 0, txt, fontsize=LABEL_FS)
            ext = probe.get_window_extent(rnd)
            probe.remove()
            if h * ppy >= ext.height + 2 * pad and BAR_W * ppx >= ext.width + 2 * pad:
                ax.text(x0, bottom + h / 2, txt, ha='center', va='center', fontsize=LABEL_FS,
                        color=label_ink(COLORS[t]), zorder=4)
            elif h > 0:
                small.append((bottom + h / 2, '%s %s' % (name(t), txt)))
            bottom += h
        # Surface gaps between segments, narrowed beside a sliver so the gap cannot swallow it.
        for (b0, h0), (b1, h1) in zip(segs, segs[1:]):
            lw = min(GAP_PT, 0.5 * min(h0, h1) * ppy / DPI * 72)
            ax.plot([x0 - BAR_W / 2, x0 + BAR_W / 2], [b1, b1], color=SURFACE, linewidth=lw,
                    solid_capstyle='butt', zorder=3.5)
        if small:
            edge = x0 + BAR_W / 2
            tx = edge + 0.07
            for (yc, txt), yl in zip(small, dodge([s[0] for s in small], note_gap)):
                ax.plot([edge + 0.01, tx - 0.015], [yc, yl], color=MUTED, linewidth=0.5, zorder=2,
                        solid_capstyle='butt', clip_on=False)
                notes.append(ax.text(tx, yl, txt, ha='left', va='center', fontsize=NOTE_FS, color=MUTED,
                                     clip_on=False))

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([label for label, _, _ in cols], fontsize=8.5, color=INK)
    ax.tick_params(axis='x', length=0, pad=6)
    ax.set_yticks([0, 25, 50, 75, 100, 125])
    ax.tick_params(axis='y', length=0, colors=MUTED, labelsize=7.5, pad=4)
    ax.set_ylabel('Population (millions)', fontsize=8, color=INK, labelpad=6)
    ax.yaxis.grid(True, color=RULE, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(RULE)
    ax.spines['bottom'].set_linewidth(0.6)
    add_legend(fig, order, ncol, LEGEND_PAD / fig_h)

    fig.canvas.draw()
    reach = max([n.get_window_extent(rnd).x1 / DPI for n in notes] + [LEFT + ax_w])
    return fig, reach + RIGHT


def plot(fig_key, results_dir, out_dir):
    spec = FIGURES[fig_key]
    order = spec['order']
    cols = []
    for run, label in spec['runs']:
        pop, end = totals(os.path.join(results_dir, 'results_%s.csv' % run))
        cols.append((label, pop, end))
        plotted = sum(end.get(t, 0.0) for t in order)
        print('%-13s pop=%.3fM  plotted=%.2f%%  %s' % (
            run, pop / 1e6, 100 * plotted / pop,
            '  '.join('%s=%.2f%%' % (name(t), 100 * end.get(t, 0.0) / pop) for t in order)))
        for s, v in end.items():
            if s not in order and v / pop > 0.0005:
                print('  WARNING: %s holds %.2f%% of the population but is not in the figure' % (s, 100 * v / pop))

    # Width follows the columns and their side labels; the legend wraps to fit that width rather than
    # widening the figure.
    fig, fig_w = draw(cols, order, LEFT + (len(cols) + 0.2) * IN_PER_UNIT + RIGHT, len(order), 0.15)
    plt.close(fig)
    ncol = len(order)
    while ncol > 1 and legend_size(order, ncol)[0] > fig_w - 0.1:
        ncol -= 1
    fig, _ = draw(cols, order, fig_w, ncol, legend_size(order, ncol)[1])
    out = os.path.join(out_dir, spec['out'])
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(out + '.' + ext, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print('saved %s.{png,svg,pdf}  (%.2f x %.2f in, legend in %d column(s))' % (
        out, fig.get_figwidth(), fig.get_figheight(), ncol))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('figures', nargs='*', metavar='figure',
                        help='which figures to draw, from %s (default: all)' % ', '.join(sorted(FIGURES)))
    parser.add_argument('--results-dir', default=os.path.join(ROOT, 'example'),
                        help='folder holding results_<run>.csv')
    parser.add_argument('--out-dir', default=os.path.join(ROOT, 'example', 'ETH'))
    args = parser.parse_args()
    unknown = [f for f in args.figures if f not in FIGURES]
    if unknown:
        parser.error('unknown figure %s; choose from %s' % (', '.join(unknown), ', '.join(sorted(FIGURES))))
    for key in args.figures or sorted(FIGURES):
        plot(key, args.results_dir, args.out_dir)


if __name__ == '__main__':
    main()
