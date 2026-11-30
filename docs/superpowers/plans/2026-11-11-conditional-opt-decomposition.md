# Decomposition Solver for `conditional_opt` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Solve the stove-share LP in `OnStove.conditional_opt` with a certified price decomposition (default), falling back to HiGHS whenever the result cannot be certified.

**Architecture:** A new pure-numpy module `onstove/_share_lp.py` solves the LP through Lagrangian prices on the K share bands (Kelley cutting planes over a vectorised greedy oracle), then solves the near-tied settlements as a small LP and certifies the gap against the dual bound. `conditional_opt` calls it inside its existing tolerance loop and builds the sparse HiGHS model only on fallback.

**Tech Stack:** Python ≥ 3.10, numpy, pandas, scipy (`scipy.optimize.linprog`, method `highs`), pytest.

**Spec:** `docs/superpowers/specs/2026-11-11-conditional-opt-decomposition-design.md`

**Reference prototype (throwaway, not in repo):** `C:\Users\babak\AppData\Local\Temp\claude\293a637b14ab62a6\811b2266-df1a-4f5e-bfa1-7c6077e5b17c\scratchpad\probe\lagr2.py`. It certified ETH conservative, aggressive and BAU. Use it for the oracle and the master LP; do not copy its full-LP recovery (Task 2 replaces it with a tie-only LP).

## Global Constraints

- Python 3.10 compatible (CI: `.github/workflows/tests.yml`, `python-version: "3.10.*"`). No new runtime dependencies; no highspy.
- `solve_share_lp(cost, lower, upper, pop, share_lo, share_hi, *, gap_tol=1e-9, tie_windows=(1e-5, 1e-4, 1e-3, 1e-2), max_iter=500, max_tied=50_000) -> ShareLPResult`.
- Status values exactly `'optimal'`, `'infeasible'`, `'not_certified'`.
- Price box `B = 1e4 × median |cost / pop|` over available entries.
- Final feasibility tolerance `1e-6` (bounds, row sums ≤ 1 + 1e-6, bands within ±1e-6 × `pop.sum()`).
- Printout, verbatim: `Status: Optimal (decomposition: <iterations> price rounds, <n_tied> tied settlements, gap <gap:.1e>, <seconds:.0f> s)` and `Decomposition could not certify the result (<reason>); solving with HiGHS instead.`
- `conditional_opt(urban=True, tol=0.001, solver='decomposition', per_switcher=True)`; `run(..., solver='decomposition')` forwards it. Any other `solver` goes to `linprog` exactly as today.
- Commit only the files a task names (`git add <paths>`); never `git commit -a`, because the working tree holds unrelated user edits.
- Pre-assignment of single-option settlements stays unchanged (spec non-goal).
- Never overwrite `example/ETH/results_*.pkl` or other user outputs; full-size checks write to a scratch directory.
- `onstove/model.py` has uncommitted user edits on this branch. The user approved (2026-11-11) including them in the Task 4 commit. Do not revert or reformat them.
- Test command prefix (Windows, this machine): `C:\Users\babak\anaconda3\Scripts\conda.exe run -n onstove_dev python -m pytest`.

## Review Focus

1. **Settlements where every stove is NaN or capacity equals floor** (no free choice). Expect them to be fixed at `lower` and never tied. The test goes in Task 2 (`test_no_free_options`).
2. **Bands with `share_lo < 0` or `share_hi > pop.sum()`** (non-binding). Expect the prices for that band to stay 0 and the result to match HiGHS. Task 2 (`test_slack_bands`).
3. **Zero-population settlements** (`pop == 0`, which would divide by zero in the per-person tie scaling). Expect them to be handled without NaN/inf and never counted as tied. Task 2 (`test_zero_population`).
4. **A `not_certified` fallback inside the tolerance loop**, where HiGHS then asks for a wider tolerance. Expect the next tolerance to try the decomposition first again. Task 4 (`test_fallback_then_retry`).
5. **Urban problem with fewer stoves than rural** (a different K per call). Expect both calls to succeed with their own K. Task 4 (`test_urban_and_rural`).

---

### Task 0: Test environment

**Files:** none in repo.

- [ ] **Step 1:** Install pytest in the dev env: `C:\Users\babak\anaconda3\Scripts\conda.exe install -y -n onstove_dev pytest`
- [ ] **Step 2:** Verify: `C:\Users\babak\anaconda3\Scripts\conda.exe run -n onstove_dev python -m pytest --version` prints a version.

### Task 1: Module skeleton and the greedy oracle

**Files:**
- Create: `onstove/_share_lp.py`
- Test: `onstove/tests/test_share_lp.py`

**Interfaces:**
- Produces: `ShareLPResult` dataclass (fields exactly as in the spec §3.1: `x, status, objective, bound, n_tied, iterations, message`).
- Produces: `_greedy_fill(rcost: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray`. Inputs are `(n, K)` with unavailable entries already set to `rcost=+inf, lower=upper=0`. Returns `x (n, K)` minimising `Σ rcost·x` subject to `lower ≤ x ≤ upper` and row sum ≤ 1. Precondition: `lower` row sums ≤ 1.

- [ ] **Step 1: Write the failing tests**

```python
def test_greedy_matches_per_row_lp():
    rng = np.random.default_rng(0)
    n, K = 200, 5
    r = rng.normal(size=(n, K)); lo = rng.uniform(0, 0.1, (n, K)); up = lo + rng.uniform(0, 0.6, (n, K))
    x = _greedy_fill(r, lo, up)
    for i in range(n):
        ref = linprog(r[i], A_ub=np.ones((1, K)), b_ub=[1], bounds=list(zip(lo[i], up[i])), method="highs")
        assert r[i] @ x[i] == pytest.approx(ref.fun, abs=1e-12)
    assert (x >= lo - 1e-12).all() and (x <= up + 1e-12).all() and (x.sum(1) <= 1 + 1e-12).all()

def test_greedy_ignores_unavailable_and_positive_costs():
    r = np.array([[np.inf, -1.0, 2.0]]); lo = np.array([[0, 0, 0.2]]); up = np.array([[0, 0.5, 0.9]])
    assert _greedy_fill(r, lo, up).tolist() == [[0.0, 0.5, 0.2]]
```

- [ ] **Step 2:** Run `... -m pytest onstove/tests/test_share_lp.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement `ShareLPResult` and `_greedy_fill`. Approach: start at `lower`; room = 1 − row sum; take entries with `rcost < 0` in ascending order per row (`argsort` along axis 1), fill each with `min(upper − lower, remaining room)` using a cumulative sum along the sorted axis. No Python loop over rows.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git add onstove/_share_lp.py onstove/tests/test_share_lp.py && git commit -m "Add share LP module with greedy settlement oracle"`

### Task 2: Price search, tie LP and certificate

**Files:**
- Modify: `onstove/_share_lp.py`
- Test: `onstove/tests/test_share_lp.py`

**Interfaces:**
- Consumes: `_greedy_fill`, `ShareLPResult` (Task 1).
- Produces: `solve_share_lp(...)` with the Global Constraints signature. In this task it returns `'optimal'` or `'not_certified'`. If the prices end on the box, it returns `'not_certified'` with the reason `"prices on box"`, which Task 3 refines.
- Also produces a test helper in the test file: `make_problem(seed, n, K, *, tight=False) -> dict` with `cost, lower, upper, pop, share_lo, share_hi`, and `highs_reference(p) -> (objective, shares)`. It builds the full sparse LP and solves it with `linprog(method="highs")`.

**Algorithm decisions the tests don't determine:**
- Lagrangian of `min c·x` subject to `lo ≤ P x ≤ hi` with `α, β ≥ 0`: `rcost = cost + (α − β)·pop[:, None]`; `g(α, β) = Σ rcost·x̂ − α·hi + β·lo`, where `x̂ = _greedy_fill(rcost, ...)`; subgradient `(P x̂ − hi, lo − P x̂)`.
- Master LP over `(α, β, θ)`: maximise θ subject to `θ ≤ g_t + s_t·((α, β) − (α_t, β_t))` for every cut, `0 ≤ α, β ≤ B`, and θ initially bounded above by `|g_0| + B·Σ(|lo| + |hi|)`. Solved with `linprog(method="highs")` each round, starting from α = β = 0. Stop when `θ* − max g ≤ gap_tol × max(1, |max g|)`. Use the best-`g` prices, not the last.
- "On the box": any price ≥ 0.99 B.
- Tie test: `q = rcost / pop` for settlements with `pop > 0`, and `scale = median |q|` over available entries. A settlement's options are its available entries with `upper − lower > 1e-12`, plus a 0 for "stay put". It is tied if the minimum gap between any two of its sorted option values is `< eps × scale`. Settlements with `pop == 0` or no options are never tied.
- Tie LP: variables of the tied settlements only, with bounds `[lower, upper]`. Rows: per-settlement sum ≤ 1, and bands `lo − P_fixed x_fixed ≤ P_tied x ≤ hi − P_fixed x_fixed`. Solved with `linprog(method="highs")`.
- Certificate: `objective − bound ≤ gap_tol × max(1, |bound|)`, then the final feasibility check from Global Constraints. If the check fails, try the next window. After the last window, return `'not_certified'` with a reason (`"max_iter reached"`, `"too many tied settlements"`, `"tie LP failed"`, `"gap not closed"`, `"feasibility check failed"`).

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("seed,n,K,tight", [(1, 50, 2, False), (2, 500, 4, True), (3, 2000, 8, True), (4, 800, 6, False)])
def test_matches_highs(seed, n, K, tight):
    p = make_problem(seed, n, K, tight=tight)
    res = solve_share_lp(**p)
    obj, shares = highs_reference(p)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(obj, rel=1e-7, abs=1e-9)
    np.testing.assert_allclose((p["pop"][:, None] * res.x).sum(0), shares, rtol=0, atol=1e-6 * p["pop"].sum())
    assert_feasible(p, res.x)          # bounds, row sums, bands with the 1e-6 tolerances

def test_many_identical_settlements():
    p = make_problem(5, 1000, 3, tight=True); p["cost"][:] = p["cost"][0]; p["pop"][:] = 100.0
    res = solve_share_lp(**p)
    assert res.status in ("optimal", "not_certified")
    if res.status == "optimal":
        assert res.objective == pytest.approx(highs_reference(p)[0], rel=1e-7)

def test_caps_give_not_certified():
    p = make_problem(2, 500, 4, tight=True)
    assert solve_share_lp(**p, max_iter=2).status == "not_certified"
    assert solve_share_lp(**p, max_tied=0, tie_windows=(1e-2,)).status in ("optimal", "not_certified")

def test_single_stove(): ...          # K=1, tight band: optimal and matches highs_reference
def test_slack_bands(): ...           # share_lo=-1, share_hi=2*pop.sum(): optimal, matches highs_reference
def test_all_at_floor(): ...          # upper == lower everywhere: x == lower, status optimal, n_tied == 0
def test_no_free_options(): ...       # half the rows all-NaN cost: those rows x == 0, never tied
def test_zero_population(): ...       # 10% of pop == 0: optimal, no NaN in x, matches highs_reference
```

The four stubbed tests each follow the `test_matches_highs` assertions on the stated modified problem.

- [ ] **Step 2:** Run the tests. Expected: FAIL (`solve_share_lp` is not defined).
- [ ] **Step 3:** Implement `solve_share_lp` following the decisions above. Unavailable entries (NaN `cost`) become `rcost=inf, lower=upper=0` before the oracle, and get `x=0` in the result.
- [ ] **Step 4:** Run the tests. Expected: PASS. The whole file should run in under 30 s.
- [ ] **Step 5:** Commit: `git add onstove/_share_lp.py onstove/tests/test_share_lp.py && git commit -m "Add certified price decomposition for the share LP"`.

### Task 3: Infeasibility proof

**Files:**
- Modify: `onstove/_share_lp.py`
- Test: `onstove/tests/test_share_lp.py`

**Interfaces:**
- Consumes: the price search from Task 2, refactored into `_price_search(cost, lower, upper, pop, share_lo, share_hi, box, gap_tol, max_iter) -> (alpha, beta, best_g, theta, iterations)` so it can be called again with `cost=0` and `box=1`.
- Produces: `solve_share_lp` returns `'infeasible'` when the prices end on the box and the zero-cost search (prices in [0, 1]) reaches `best_g > 1e-9 × pop.sum()`. Otherwise it returns `'not_certified'` with the reason `"prices on box"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_infeasible_bands():
    p = make_problem(6, 300, 3)
    p["share_lo"][0] = 0.9 * p["pop"].sum(); p["share_lo"][1] = 0.9 * p["pop"].sum()   # 180% asked for
    res = solve_share_lp(**p)
    assert res.status == "infeasible" and res.x is None
    assert linprog_full(p).status == 2                  # HiGHS agrees: infeasible

def test_capacity_infeasible():
    p = make_problem(7, 300, 3); p["upper"][:, 0] = 0.1; p["share_lo"][0] = 0.5 * p["pop"].sum()
    assert solve_share_lp(**p).status == "infeasible"
```

(`linprog_full` is the full-LP builder behind `highs_reference`. It returns the raw `OptimizeResult`.)

- [ ] **Step 2:** Run the tests. Expected: FAIL (the status is `'not_certified'`).
- [ ] **Step 3:** Implement the infeasibility check as specified above.
- [ ] **Step 4:** Run the whole file. Expected: all PASS.
- [ ] **Step 5:** Commit: `git add onstove/_share_lp.py onstove/tests/test_share_lp.py && git commit -m "Prove infeasible share bands in the decomposition"`

### Task 4: Integrate into `conditional_opt` and `run`

**Files:**
- Modify: `onstove/model.py`. Signature at 3246. Solve block 3444–3575: matrix build, tolerance loop, write-back. `run` at 2162 and its calls at 2258–2259.
- Test: `onstove/tests/test_conditional_opt_solver.py`

**Interfaces:**
- Consumes: `solve_share_lp`, `ShareLPResult` (Tasks 2–3), imported at module level in `model.py` as `from ._share_lp import solve_share_lp, ShareLPResult`, so tests can monkeypatch `onstove.model.solve_share_lp`.
- Produces: `OnStove._build_highs_lp(self, net_benefit_mat, retained, capacity, populations, new_share, remaining_pop, tol) -> (c_vals, A_ub, b_row_ub, bounds, row_idx_lp, col_idx_lp)`. This is today's code at 3461–3498, moved unchanged. The tolerance loop rebuilds `b_ub` from `b_row_ub` as today.
- Produces: `OnStove._write_allocation(self, rows: pd.Index, tech: list[str], X: np.ndarray) -> None`. It writes the dense `(len(rows), len(tech))` array `X` (0 where unavailable) into `self.gdf.loc[rows, tech]` using `self.gdf.index.get_indexer(rows)` and a single array assignment.

**Integration decisions:**
- Decomposition inputs, dropping the dummy column (`tech[0] == 'dummy'`):
  - `cost = -net_benefit_mat[:, 1:] / 1e6`, taken after the `per_switcher` division.
  - `lower = retained.to_numpy()[:, 1:]`, and `upper = np.maximum(capacity.to_numpy()[:, 1:], lower)`.
  - `pop = populations`.
  - `share_lo = (new_share[1:] − tol_current) × remaining_pop`, and `share_hi = (new_share[1:] + tol_current) × remaining_pop`.
- For `'optimal'`, `X = np.column_stack([zeros, res.x])`. For HiGHS, `X[row_idx_lp, col_idx_lp] = result.x`. Both go through `_write_allocation(res.index, tech, X)`.
- `'infeasible'` takes the same branch as today's `is_basic or is_infeasible`.
- `'not_certified'` prints the fallback line, calls `_build_highs_lp` once (cached across tolerances), and runs the existing `linprog` branch for this tolerance.

**Toy model fixture** (in the test file):

`make_toy_model(seed) -> OnStove`, built with `OnStove.__new__(OnStove)`:
- `gdf`: a DataFrame with 60 rural settlements (`IsUrban=10`) and 15 urban ones (`IsUrban=30`). Columns: `Calibrated_pop`, `Households = pop / 4.5`, and `net_benefit_<t>` for each stove.
- `techs`: a dict of `types.SimpleNamespace`. Each has `future_share_rural`, `future_share_urban`, `in_target`, `factor` (a Series) and `pop_sqkm` (a Series).
- Stoves:
  - `Electricity`: in target, factor between 0.3 and 1, NaN in 30 % of rural rows.
  - `LPG`: in target.
  - `Biogas`: in target, rural only.
  - `Trad`: `in_target=False`.

If `_check_tech` needs more attributes, add them to the fixture. Do not change `_check_tech`.

- [ ] **Step 1: Write the failing tests**

```python
def test_decomposition_matches_highs():
    a, b = make_toy_model(0), make_toy_model(0)
    for m, s in ((a, "decomposition"), (b, "highs-ipm")):
        m.conditional_opt(False, solver=s); m.conditional_opt(True, solver=s)
    T = ["Electricity", "LPG", "Biogas"]; pop = a.gdf["Calibrated_pop"]
    np.testing.assert_allclose((a.gdf[T].mul(pop, axis=0)).sum(), (b.gdf[T].mul(pop, axis=0)).sum(), atol=1e-6 * pop.sum())
    nb = lambda m: sum((m.gdf[t] * m.gdf[f"net_benefit_{t}"].fillna(0) * m.gdf["Households"]).sum() for t in T)
    assert nb(a) == pytest.approx(nb(b), rel=1e-7)

def test_default_solver_is_decomposition(capsys):
    make_toy_model(0).conditional_opt(False)
    assert "Status: Optimal (decomposition:" in capsys.readouterr().out

def test_tolerance_widening():          # shares feasible only at 2*tol: final printout shows widened tol, both solvers agree
def test_fallback_matches_highs(monkeypatch, capsys):
    # monkeypatch onstove.model.solve_share_lp to return ShareLPResult(None, "not_certified", nan, nan, 0, 0, "forced")
    # expect "Decomposition could not certify the result (forced); solving with HiGHS instead." and gdf equal to the highs-ipm run
def test_fallback_then_retry(monkeypatch):   # not_certified at tol, HiGHS reports infeasible: next tol calls solve_share_lp again (count calls == 2)
def test_urban_and_rural():             # urban has K=2, rural K=3: both succeed, achieved within tol of targets
def test_write_allocation_matches_old_mapping():  # random X: _write_allocation equals the old per-tech dict-mapping loop (copied into the test as reference)
def test_run_forwards_solver(monkeypatch):  # spy on conditional_opt: run(..., solver="highs-ipm") passes solver="highs-ipm" to both calls
```

For `test_run_forwards_solver`, monkeypatch every step of `run` before the optimisation, or call only the branch that issues the two `conditional_opt` calls. Pick whichever needs fewer patches, and keep it to that one assertion.

- [ ] **Step 2:** Run `... -m pytest onstove/tests/test_conditional_opt_solver.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the integration as specified. Update the `conditional_opt` and `run` docstrings to describe `solver` (decomposition default, HiGHS fallback, `'highs-ipm'` for the old path).
- [ ] **Step 4:** Run both new test files. Expected: all PASS.
- [ ] **Step 5:** Commit, after the precondition in Global Constraints is settled: `git add onstove/model.py onstove/tests/test_conditional_opt_solver.py && git commit -m "Use certified decomposition in conditional_opt with HiGHS fallback"`

### Task 5: Full-size comparison script and ETH check

**Files:**
- Create: `scripts/compare_lp_solvers.py`

**Interfaces:**
- CLI: `python scripts/compare_lp_solvers.py <results.pkl> --out <dir> [--reference stored|highs]`.
  - `stored` (the default) compares against the allocation already in the pickle.
  - `highs` reruns `conditional_opt(solver='highs-ipm')`.
- The script reruns `conditional_opt` for rural then urban, then `prio`, `extract_*` and `summary(remove_none=False)`.
- It writes `summary_reference.csv`, `summary_decomposition.csv` and `report.txt` into `--out`. The report has: time per solve, status line, settlements and people allocated differently, the dominant stove differing, people per stove nationally and by region (`Name` column), the summary total row and the largest relative cell difference.
- It refuses to run if less than 12 GB of commit memory is free (`GlobalMemoryStatusEx`, Windows only; elsewhere it skips the check), and never writes next to the input pickle.

- [ ] **Step 1:** Write the script, porting the logic of the scratchpad `compare_spatial_stored.py` and `compare_summary_env.py`.
- [ ] **Step 2:** Run it on `example/ETH/results_BAU.pkl --out <scratchpad>/eth_bau` (with `cwd=example/`, as the pickle's paths expect). Expected, matching the prototype:
  - `Status: Optimal (decomposition: ...)` for rural, with a gap ≤ 1e-7;
  - about 11 settlements and about 266 people differing;
  - 0 regional difference;
  - summary totals within 1e-4 %.
- [ ] **Step 3:** Repeat for `results_conservative.pkl`, `results_moderate.pkl` and `results_aggressive.pkl`, one at a time and checking free memory before each. Expected: certified, and summary totals within 1e-4 %. Conservative and aggressive should show 7–9 differing settlements. Moderate has no prototype baseline, so also run it with `--reference highs` if the stored comparison shows more than about 1,000 people differing. Report all four rural solve times to the user.
- [ ] **Step 4:** Commit: `git add scripts/compare_lp_solvers.py && git commit -m "Add script comparing decomposition and HiGHS allocations"`
