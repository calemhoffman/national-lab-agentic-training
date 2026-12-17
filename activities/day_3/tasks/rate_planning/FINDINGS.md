# Pilot findings: is greedy good enough?

2026-12-17. These results shaped [plan.md](plan.md) and answer the stage 1 decision point in [PLAN_policy_harness.md](../../PLAN_policy_harness.md).

**In short:** with all the simulation data, greedy is nearly optimal, so planners can't be told apart. With limited lookups they can, because the result depends on choosing the right rate pairs to simulate.

**Keep this file away from the planners being tested:** it names the rate pair that matters most.

## Method

- **Data:** `fullscan_improv` (single rates) and `corr2subscan_improv` (all 903 pairs of 43 rates), at ×0.1, ×0.5, ×2 and ×10.
- **Variations:** 200 random sets of 20 rates, each with an uncertainty factor between ×1.5 and ×10. 3a is held fixed, because it is already known to about ±15%.
- **Residual:** the expected spread left after measuring a set of rates perfectly, including pair interactions.
- **ε:** remaining spread (standard deviation) as a fraction of the starting spread.
- **Optimum:** exact, from an integer solver.
- **Cost:** 4 runs per single rate and 16 per pair, so full data for 20 rates costs 80 + 3,040 = 3,120 runs.

## Results

### 1. With all the data, greedy is nearly optimal

Share of variations where greedy needs more measurements than the optimum:

| Output | ε = 0.25 | ε = 0.1 |
|---|---|---|
| `L_ratio` | 0% | 0% |
| `peak_fit_chi2` | 4% (at most 1 extra) | 3.5% (at most 3 extra) |

### 2. With limited lookups, pair choice decides the result

Mean measurements beyond the optimum, on `peak_fit_chi2`:

| Runs | Greedy, ε = 0.25 | Told the strongest pairs, ε = 0.25 | Greedy, ε = 0.1 | Told the strongest pairs, ε = 0.1 |
|---|---|---|---|---|
| 80 (single rates only) | 1.54 | n/a | 0.73 | n/a |
| 200 | 1.17 | 0.11 | 0.64 | 0.28 |
| 400 | 0.55 | 0.04 | 0.35 | 0.06 |
| 800 | 0.17 | 0.03 | 0.13 | 0.01 |
| 3,120 (everything) | 0.03 | n/a | 0.01 | n/a |

Greedy here looks up pairs of the strongest single rates first. Choosing pairs at random does worse than this at every budget tested (200, 400 and 800).

### 3. The two outputs behave very differently

Shares of the total variance, with all 42 rates uncertain:

| | `peak_fit_chi2` | `L_ratio` |
|---|---|---|
| From pair interactions | 62% | 4% |
| Largest single pair | 59Cu(p,a) with 59Cu(p,g): 49% | 30S(a,p) with 31Cl(p,g): 0.3% |

On `L_ratio`, knowing the strongest pairs barely helps at 200 runs (1.83 extra, against 1.93 for greedy), because its interactions are spread over many pairs.

## What this means for the plan

- **Limit the lookups.** Otherwise there is nothing for a better planner to improve.
- **The residual must include interactions.** Without them, and with equal measurement costs, sorting rates by variance is always optimal.
- **Finding the optimum isn't limited to short plans.** The solver handled all 43 rates in seconds, when interactions stop at pairs.

## Not tested

- The branch-point rule (look up pairs that share a target nucleus). If it matches the optimum, a model adds nothing here.
- Any language model.
- Three-rate interactions. The `corr3subscan_noflow` scan covers all 11,480 triples of its 42 rates and could check this.
- Realistic starting uncertainties. The random factors mean these results compare planners; **they don't recommend real measurements.**
- Other noise levels. Pair effects below an assumed solver noise (0.002 in `peak_fit_chi2`, 0.0002 in `L_ratio`) were set to zero.
