"""Compare the decomposition solver against a reference allocation on a full-size OnStove results pickle.

Usage (from anywhere; the script changes to the pickle's grandparent directory, e.g. example/, because the
pickle's internal paths are relative to it):

    python scripts/compare_lp_solvers.py example/ETH/results_BAU.pkl --out <dir> [--reference stored|highs]

--reference stored (default) compares against the allocation already stored in the pickle.
--reference highs reruns the whole pipeline once with solver='highs-ipm' and uses that as the reference.

Both runs execute conditional_opt(rural), conditional_opt(urban), prio(), the extract_* methods and
summary(remove_none=False). Outputs go only under --out: summary_reference.csv, summary_decomposition.csv, report.txt.
Loading a pickle needs about 10 GB of commit memory, so the script refuses to run with less than 12 GB free
(20 GB with --reference highs, as HiGHS in the same process adds several GB). Windows only; the check is
skipped elsewhere.
"""
import argparse
import contextlib
import io
import os
import sys
import time

MIN_FREE_GB = 12.0               # --reference stored
MIN_FREE_GB_HIGHS = 20.0         # --reference highs: HiGHS in the same process adds several GB

EXTRACT = ["extract_lives_saved", "extract_health_costs_saved", "extract_time_saved", "extract_opportunity_cost",
           "extract_reduced_emissions", "extract_emissions_costs_saved", "extract_investment_costs",
           "extract_fuel_costs", "extract_om_costs", "extract_salvage"]
IND = ['maximum_net_benefit', 'deaths_avoided', 'health_costs_avoided', 'time_saved', 'opportunity_cost_gained',
       'reduced_emissions', 'emissions_costs_saved', 'investment_costs', 'fuel_costs', 'om_costs', 'salvage_value']


def free_commit_gb():
    """Free commit memory in GB (Windows GlobalMemoryStatusEx ullAvailPageFile), or None on other platforms."""
    if sys.platform != "win32":
        return None
    import ctypes

    class MEMSTAT(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MEMSTAT()
    m.dwLength = ctypes.sizeof(MEMSTAT)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        return None
    return m.ullAvailPageFile / 2 ** 30


class Tee(io.TextIOBase):
    """Write to the console and to an in-memory buffer."""

    def __init__(self, stream):
        self.stream, self.buf = stream, io.StringIO()

    def write(self, s):
        self.stream.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()


def parse_args():
    p = argparse.ArgumentParser(description="Compare the decomposition solver with a reference allocation.")
    p.add_argument("pickle", help="results pickle, e.g. example/ETH/results_BAU.pkl (only read, never written)")
    p.add_argument("--out", required=True, help="output directory (created if missing)")
    p.add_argument("--reference", choices=["stored", "highs"], default="stored",
                   help="stored: allocation already in the pickle (default); highs: rerun with solver='highs-ipm' "
                        "(needs 20 GB of free commit memory instead of 12 GB)")
    return p.parse_args()


def snapshot_columns(available, techs):
    """Stoves plus whichever label and indicator columns the pickle actually has."""
    extra = [c for c in ['Unassigned', 'max_benefit_tech', 'main_benefit_tech'] + IND if c in available]
    return list(techs) + extra


def snapshot(country, techs):
    g = country.gdf
    cols = snapshot_columns(g.columns, techs)
    return g[cols].copy(), country.summary(remove_none=False)


def run_pipeline(country, techs, solver, tag):
    """Rerun the allocation pipeline; returns (snapshot, summary, rural_seconds, urban_seconds)."""
    secs = []
    for urban in (False, True):
        print(f"--- {tag}: conditional_opt({urban}, solver='{solver}')")
        t0 = time.perf_counter()
        country.conditional_opt(urban, solver=solver)
        secs.append(time.perf_counter() - t0)
        print(f"--- {tag}: {'urban' if urban else 'rural'} conditional_opt took {secs[-1]:.1f} s")
    country.prio()
    for m in EXTRACT:
        getattr(country, m)()
    snap, summ = snapshot(country, techs)
    return snap, summ, secs[0], secs[1]


def compare(country, techs, A, B, label_a):
    import numpy as np
    import pandas as pd
    g = country.gdf
    pop = g["Calibrated_pop"].to_numpy()
    rural = (g["IsUrban"] < 20).to_numpy()
    a = A[techs].fillna(0).to_numpy()
    b = B[techs].fillna(0).to_numpy()
    # include the unassigned share so a stove <-> unassigned swap counts fully, not by half
    a_ext = np.column_stack([a, np.clip(1 - a.sum(1), 0, None)])
    b_ext = np.column_stack([b, np.clip(1 - b.sum(1), 0, None)])
    moved = 0.5 * np.abs(a_ext - b_ext).sum(1)
    P, Pr = pop.sum(), pop[rural].sum()
    print("\n==== PER SETTLEMENT ====")
    print(f"settlements: {len(g):,} ({rural.sum():,} rural)")
    print(f"population allocated differently: {(pop * moved).sum():,.0f} people = {(pop * moved).sum() / P * 100:.3f}% "
          f"of all, {(pop * moved)[rural].sum() / Pr * 100:.3f}% of rural")
    for t in [1e-6, 1e-3, 1e-2, 0.1, 0.5]:
        m = moved > t
        print(f"  settlements with > {t:g} of pop moved: {m.sum():6,}  holding {pop[m].sum() / P * 100:6.3f}% of population")
    print(f"  largest single-settlement difference: {moved.max():.3f}")
    if 'Unassigned' in A.columns and 'Unassigned' in B.columns:
        dom_a = np.where(A['Unassigned'].to_numpy() > a.max(1), -1, a.argmax(1))
        dom_b = np.where(B['Unassigned'].to_numpy() > b.max(1), -1, b.argmax(1))
    else:
        print("note: 'Unassigned' column missing; dominant stove ignores unassigned population")
        dom_a, dom_b = a.argmax(1), b.argmax(1)
    d = dom_a != dom_b
    print(f"dominant stove differs in {d.sum():,} settlements ({pop[d].sum() / P * 100:.3f}% of pop)")
    for lab in ['max_benefit_tech', 'main_benefit_tech']:
        if lab not in A.columns or lab not in B.columns:
            print(f"note: {lab} missing from the pickle; label comparison skipped")
            continue
        dif = (A[lab].astype(str) != B[lab].astype(str)).to_numpy()
        print(f"{lab} label differs in {dif.sum():,} settlements ({pop[dif].sum() / P * 100:.3f}% of pop)")

    print("\n==== PEOPLE PER STOVE, NATIONAL (millions) ====")
    per = pd.DataFrame({label_a: (a * pop[:, None]).sum(0) / 1e6, "decomposition": (b * pop[:, None]).sum(0) / 1e6},
                       index=techs)
    per["diff"] = per["decomposition"] - per[label_a]
    per["diff %"] = per["diff"] / per[label_a].replace(0, np.nan) * 100
    print(per.round(5).to_string())

    print(f"\n==== BY REGION: people per stove, decomposition - {label_a} ====")
    reg = g["Name"].to_numpy()
    ra = pd.DataFrame(a * pop[:, None], columns=techs).groupby(reg).sum()
    rb = pd.DataFrame(b * pop[:, None], columns=techs).groupby(reg).sum()
    rd = rb - ra
    print(rd.round(0).astype(int).to_string())
    rel = (rd.abs() / ra.replace(0, np.nan)).to_numpy()
    rel = rel[np.isfinite(rel)]
    print(f"largest regional change: {rd.abs().to_numpy().max():,.0f} people "
          f"({(rel.max() * 100 if rel.size else 0):.3f}% of that stove in that region)")
    return moved


def compare_summaries(sa, sb, label_a):
    import numpy as np
    import pandas as pd
    # round-trip through CSV as the summary is saved, then index by its first data column (the category)
    a = pd.read_csv(io.StringIO(sa.to_csv()), index_col=0)
    b = pd.read_csv(io.StringIO(sb.to_csv()), index_col=0)
    k = a.columns[0]
    a, b = a.set_index(k), b.set_index(k)
    num = a.select_dtypes("number").columns
    al, bl = a[num].align(b[num], fill_value=0)
    rel = ((bl - al).abs() / al.abs().replace(0, np.nan)) * 100
    print("\n==== SUMMARY ====")
    print(f"categories: {label_a} {len(a)} | decomposition {len(b)} | only in one: {sorted(set(a.index) ^ set(b.index))}")
    print("largest relative difference in any cell: %.2e %%" % np.nanmax(rel.to_numpy()))
    tot = [i for i in al.index if "otal" in str(i)]
    if tot:
        print("\nTOTAL row")
        print(pd.DataFrame({label_a: al.loc[tot[0]], "decomposition": bl.loc[tot[0]], "diff %": rel.loc[tot[0]]}).to_string())
    big = rel.stack()
    big = big[big > 1e-6].sort_values(ascending=False).head(12)
    print("\ncells differing by more than 1e-6 %:")
    if len(big):
        print(pd.DataFrame({"rel diff %": big.values, label_a: [al.loc[i, j] for i, j in big.index],
                            "decomposition": [bl.loc[i, j] for i, j in big.index]}, index=big.index).to_string())
    else:
        print("  none")


def main():
    args = parse_args()
    pkl = os.path.abspath(args.pickle)
    out = os.path.abspath(args.out)
    if not os.path.isfile(pkl):
        sys.exit(f"error: pickle not found: {pkl}")
    if os.path.dirname(out) == os.path.dirname(pkl) or out == os.path.dirname(pkl):
        sys.exit("error: --out must not be the pickle's own directory; results are never written next to the input")

    free = free_commit_gb()
    need = MIN_FREE_GB_HIGHS if args.reference == "highs" else MIN_FREE_GB
    if free is not None and free < need:
        sys.exit(f"error: only {free:.1f} GB of commit memory is free; this script needs at least {need:.0f} GB "
                 f"(a results pickle peaks near 10 GB; --reference highs adds several GB more). Free memory or close programs and retry. Nothing was run.")

    os.makedirs(out, exist_ok=True)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, repo)
    # the pickle's internal paths are relative to the example directory (the pickle's grandparent)
    os.chdir(os.path.dirname(os.path.dirname(pkl)))

    from onstove import OnStove
    tee = Tee(sys.stdout)
    try:
        with contextlib.redirect_stdout(tee):
            print(f"pickle: {pkl}\nreference: {args.reference}\nfree commit before load: "
                  f"{'n/a' if free is None else f'{free:.1f} GB'}")
            country = OnStove.read_model(pkl)
            techs = [n for n, t in country.techs.items()
                     if getattr(t, "future_share_urban", 0) > 0 or getattr(t, "future_share_rural", 0) > 0]
            print(f"stoves compared: {techs}")

            if args.reference == "stored":
                label = "stored"
                A, SA = snapshot(country, techs)
                ref_times = None
            else:
                label = "HiGHS"
                A, SA, tr, tu = run_pipeline(country, techs, "highs-ipm", "reference")
                ref_times = (tr, tu)
            B, SB, tr, tu = run_pipeline(country, techs, "decomposition", "decomposition")

            print("\n==== TIMES (s) ====")
            if ref_times:
                print(f"reference (highs-ipm): rural {ref_times[0]:.1f}, urban {ref_times[1]:.1f}")
            print(f"decomposition:         rural {tr:.1f}, urban {tu:.1f}")
            compare(country, techs, A, B, label)
            compare_summaries(SA, SB, label)
    except BaseException:
        with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as f:
            f.write(tee.buf.getvalue() + "\n*** run aborted by an exception; partial output above ***\n")
        raise
    SA.to_csv(os.path.join(out, "summary_reference.csv"))
    SB.to_csv(os.path.join(out, "summary_decomposition.csv"))
    with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(tee.buf.getvalue())
    print(f"\nwrote summary_reference.csv, summary_decomposition.csv and report.txt to {out}")


if __name__ == "__main__":
    main()
