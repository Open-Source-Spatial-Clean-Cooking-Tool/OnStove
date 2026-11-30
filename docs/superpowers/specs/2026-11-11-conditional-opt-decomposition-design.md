# Price decomposition solver for `conditional_opt`

Date: 2026-11-11
Status: design approved in conversation, awaiting written-spec review

## 1. Goal

Make the stove-allocation LP in `OnStove.conditional_opt` solve fast enough for bigger countries, without changing
its results.

**Success criteria**

- For the same inputs, the new solver reaches the same objective as HiGHS (relative difference ≤ 1e-7) and the same
  national share per stove. Allocations in individual settlements may differ only where several allocations are
  equally optimal (exact ties).
- Every returned answer is either proven optimal, proven infeasible, or produced by HiGHS. The new solver never returns an
  unproven answer.
- Existing notebooks and `run()` calls work unchanged, with the decomposition as the new default.

**Non-goals**

- Changing the model. The pre-assignment of single-option settlements (`model.py` ~3348-3381) is kept exactly as it
  is: it forces the only available stove to full capacity, which is a modelling choice and not just a speed trick.
  Removing it would change results and is a separate decision.
- Speeding up the rest of `run()` (base fuel, discounting loops, saving).
- HiPO or other external solvers.

## 2. Evidence (ETH, 2026-11-10/11, throwaway prototype)

Rural LP: 586,936 settlements, 6 targeted stoves, about 2.74M variables.

| Scenario | HiGHS ipm | Decomposition prototype | Certified gap | Tied settlements |
|---|---:|---:|---:|---:|
| Conservative | 223 s | 66 s | rel. diff 6e-15 | 5,739 (window 1e-4) |
| Aggressive | 838 s (notebook), 1,333 s standalone | 43 s | 6.1e-9 | 767 (1e-5) |
| BAU | > 3,600 s (time limit, no solution) | 87 s | 1.2e-9 | 654 (1e-5) |

Run through `prio`, `extract_*` and `summary`, the decomposition results differ from HiGHS (for BAU, from the stored
`results_BAU.pkl` run) in 7-11 settlements (94-493 people), all of them equal-value swaps. Regional totals per stove
differ by at most 47 people, and by 0 for BAU. Summary totals agree within 4e-5 %, and every summary cell within
0.01 %. The number of stoves per settlement is identical. HiGHS peaks at about 11 GB of commit memory in a full
section-3 run.

## 3. Design

### 3.1 Placement and interface

New module `onstove/_share_lp.py`: pure numpy/scipy code with no knowledge of OnStove (no GeoDataFrame, no technology
objects), so it can be tested on synthetic problems.

```python
@dataclass
class ShareLPResult:
    x: np.ndarray | None   # (n, K) allocation; None unless status == 'optimal'
    status: str            # 'optimal' | 'infeasible' | 'not_certified'
    objective: float       # cost·x of the returned allocation (nan if x is None)
    bound: float           # lower bound from the prices; gap = objective - bound
    n_tied: int            # settlements passed to the tie LP
    iterations: int        # price-search rounds
    message: str           # one line for the printout, including the reason when not optimal

def solve_share_lp(cost, lower, upper, pop, share_lo, share_hi, *,
                   gap_tol=1e-9, tie_windows=(1e-5, 1e-4, 1e-3, 1e-2),
                   max_iter=500, max_tied=50_000) -> ShareLPResult
```

- `cost`, `lower`, `upper`: dense `(n, K)`. `cost` is the value to minimise: the existing `-net_benefit × households / 1e6`,
  after the `per_switcher` division. NaN in `cost` means the stove is unavailable there; its variable is fixed to 0.
- `pop`: `(n,)` settlement populations. `share_lo`, `share_hi`: `(K,)` band limits in absolute population, i.e.
  `(s ∓ tol) × remaining_pop`. `share_lo` may be negative, in which case it does not bind.
- The per-settlement row `Σ_k x[i, k] ≤ 1` is built in, not passed as a matrix.
- The dummy stove is not passed. It is a free zero-cost column whose band never binds, and HiGHS presolve already
  drops it.
- The function needs Python 3.10 (the CI version) and does not import highspy.

The default `gap_tol` was tightened from 1e-7 to 1e-9 after the full-size BAU run: at 1e-7 the certified result sat 5e-8 below the optimum and moved 805 people versus the stored HiGHS run; at 1e-9 it matches the prototype's optimum at no extra run time.

### 3.2 Algorithm

The problem: minimise `Σ cost·x` subject to `lower ≤ x ≤ upper`, `Σ_k x[i,k] ≤ 1` for each settlement, and
`share_lo[k] ≤ Σ_i pop[i]·x[i,k] ≤ share_hi[k]` for each stove. Only the K share bands link settlements together.

**Stage 1: price search (Lagrangian dual, Kelley cutting planes).**

- Dualise the share bands with prices `α ≥ 0` (upper side) and `β ≥ 0` (lower side). Given the prices, the adjusted cost of
  `x[i,k]` is `r[i,k] = cost[i,k] + (α_k − β_k)·pop[i]`.
- Oracle: each settlement starts at `lower` and fills its remaining room `1 − Σ lower` with the stoves of negative `r`,
  in ascending order, each up to `upper − lower`. This is the exact solution of the per-settlement LP. It is computed
  vectorised for all settlements at once (one sort over `(n, K)`, about 0.3 s for ETH).
- The oracle gives the dual value `g(α, β)`, a valid lower bound on the optimum, and a subgradient (share residuals).
  Each call adds one cut to a master LP with `2K + 1` variables (scipy `linprog`, highs), which proposes the next
  prices.
- Prices are boxed at `B = 1e4 × median |cost / pop|` (over available entries) to keep the master bounded.
- Stop when the master's upper estimate minus the best `g` is ≤ `gap_tol × max(1, |best g|)`, or after `max_iter`
  rounds; in the second case the result is `'not_certified'`.

**Stage 2: infeasibility check (only when the final prices sit on the box).**

- Prices at the box mean the bands probably cannot be met together. To make this a proof, run the same search with
  `cost = 0` and prices limited to [0, 1]. A best dual value > a small positive tolerance proves the bands are
  infeasible, and the result is `'infeasible'`.
- Otherwise the result is `'not_certified'`.

**Stage 3: fix the clear settlements, solve the ties, certify.**

- At the best prices, scale each settlement's adjusted costs per person (`r[i,k] / pop[i]`) and divide by the median
  absolute scaled cost. A settlement's options are its available stoves with `upper > lower`, plus "stay put" with
  scaled cost 0. The settlement is **tied** if any two of its options are within the current tie window of each
  other.
- Every non-tied settlement is fixed to its oracle allocation. Its contribution is subtracted from each band.
- The tied settlements form their own small LP with the reduced bands, solved with scipy `linprog(highs)`.
- If there are more than `max_tied` tied settlements, the result is `'not_certified'`.
- **Certificate:** if the combined objective minus the best dual bound is ≤ `gap_tol × max(1, |bound|)`, and the
  tie LP succeeded, the result is `'optimal'`. Otherwise try the next tie window. If all windows fail, the result is
  `'not_certified'`.

**Final feasibility check (every `'optimal'` result).** Independently of the solver, check `lower − 1e-6 ≤ x ≤
upper + 1e-6`, every settlement's sum ≤ 1 + 1e-6, and every band within ±1e-6 × `remaining_pop`. Any violation
downgrades the result to `'not_certified'`.

**Memory:** about six `(n, K)` float arrays (about 170 MB for ETH), linear in settlements.

### 3.3 Integration in `conditional_opt`

- Everything before the solve is unchanged: stove selection, the dummy, `_retain_current_shares`, `_check_tech`, the
  `in_target` filter, pre-assignment, share reconciliation and the `per_switcher` division.
- New signature: `conditional_opt(urban=True, tol=0.001, solver='decomposition', per_switcher=True)`. Any other value
  is passed to `linprog` as today, so `'highs-ipm'` reproduces today's behaviour exactly.
- `run()` gains a `solver='decomposition'` keyword that it forwards to both `conditional_opt` calls. Its default keeps
  existing notebooks unchanged.
- The tolerance loop (doubling up to `max_tol = 0.1`) stays. At each tolerance, with `solver='decomposition'`:
  - `'optimal'`: write back and print target vs achieved, as today.
  - `'infeasible'`: widen the tolerance, as for a HiGHS "infeasible"/"basic" status today.
  - `'not_certified'`: print `Decomposition could not certify the result (<reason>); solving with HiGHS instead.`,
    build the sparse matrix and bounds (today's code, moved into a private helper) and solve this tolerance with
    `highs-ipm`. Its outcome (success, retry, error) goes through the existing branches. If HiGHS asks for a
    retry, the next tolerance tries the decomposition first again.
- The sparse `A_ub` and the bounds list are built only when HiGHS actually runs.
- Status line: `Status: Optimal (decomposition: <iterations> price rounds, <n_tied> tied settlements, gap <gap>,
  <seconds> s)`.
- **Write-back (both paths):** replace the per-stove dict mapping with one array assignment. Build a dense
  `(n_multi, K)` result with 0 where a stove is unavailable, and write it into the `tech` columns of the multi-option
  rows via positional indices. The values are identical to the current code.
- Urban and rural use the same path.

### 3.4 Error handling summary

| Situation | Outcome |
|---|---|
| Prices converge, ties solved, certificate passes | decomposition result |
| Bands proven infeasible | widen tolerance (existing loop); `ValueError` past `max_tol`, as today |
| `max_iter` reached, too many ties, tie LP fails, certificate or feasibility check fails | HiGHS for that tolerance |
| HiGHS fails | existing error/retry branches |

## 4. Testing

Pytest in `onstove/tests/`, run by the existing CI on Python 3.10.

1. **`test_share_lp.py`: synthetic problems against HiGHS.** Random instances (50-2,000 settlements, 2-8 stoves) with
   NaNs, retained floors, capacities below 1, and tight and loose bands. Check: equal objective (≤ 1e-7 relative),
   equal national share per stove, and independent constraint satisfaction. Allocations per settlement are not compared.
2. **Edge cases.**
   - Infeasible bands give `'infeasible'`, and HiGHS agrees.
   - Many identical settlements give `'optimal'` with the HiGHS objective, or `'not_certified'`, never a wrong answer.
   - Forcing a small `max_iter` or `max_tied` gives `'not_certified'`, and `conditional_opt` then matches `highs-ipm`
     exactly.
   - One stove; all bands slack; everything at its floor.
3. **Through `conditional_opt`.**
   - `solver='decomposition'` and `'highs-ipm'` give the same target/achieved shares and total net benefit on a small
     model (an existing fixture if it is small enough, otherwise a tiny GeoDataFrame built in the test).
   - A problem infeasible at `tol` and feasible at `2 × tol` widens and succeeds.
   - The new write-back yields the same GeoDataFrame values as the old mapping.
4. **Manual full-size check (not CI).** Rerun the ETH comparison for conservative, aggressive and BAU with the real
   implementation, through `prio`, `extract_*` and `summary`. Report time, gap, differing settlements and
   summary differences. The comparison script moves to `scripts/compare_lp_solvers.py` so it can be rerun for other
   countries.
