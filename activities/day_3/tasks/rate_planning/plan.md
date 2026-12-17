# Benchmark Summary

`rate_planning` measures whether a planner can find a short list of reaction-rate measurements **when it can only look up a limited number of simulations**. Each planner gets 20 uncertain rates and a run budget, and returns an ordered measurement list. Code scores the list against the exact optimum.

```
variation ──▶ planner ◀──▶ lookup (budget enforced) ──▶ ordered list ──▶ scorer
20 rates,     any of         1 rate  =  4 runs           20 names         measurements beyond
uncertainties the 6 below    1 pair  = 16 runs                            the optimum
```

It implements stages 1 and 2 of [PLAN_policy_harness.md](../../PLAN_policy_harness.md).

**Status tags:** **[decided]** agreed. **[proposed]** a default that stands unless changed. **[open]** needs a decision before data exploration.

---

# Why lookups are limited

Pilot: 200 variations of 20 rates, 3a fixed, ε = 0.25, scored on `peak_fit_chi2`. "Extra" means measurements beyond the optimum.

| Runs | Greedy, pairs chosen from the top single rates | Greedy, told the strongest pairs |
|---|---|---|
| 80 (single rates only) | 1.54 extra | not applicable |
| 200 | 1.17 | **0.11** |
| 400 | 0.55 | 0.04 |
| 800 | 0.17 | 0.03 |
| 3,120 (everything) | 0.03 | not applicable |

- With every simulation available, greedy is nearly optimal, so planners can't be told apart.
- At 200 runs, knowing **which pairs to look up** removes about 90% of greedy's excess. That choice is what this benchmark tests.

The same test on `L_ratio` shows no such gap. Its interactions are small and spread over many pairs, so even knowing the strongest pairs barely helps at 200 runs (1.93 extra against 1.83).

---

# Configuration Details

## Basic Information

*Benchmark name:* `rate_planning`

*Data source location:* local campaigns, read through `activities/day_3/xrb_data.py`:
- `onezonerp_gs1826_fullscan_improv`: one rate changed per run.
- `onezonerp_gs1826_corr2subscan_improv`: all 903 pairs of 43 rates.
- Scale factors used: ×0.1, ×0.5, ×2, ×10.

The variations are generated once, with a fixed seed, into `data/test.jsonl`.

*Data splits:*
- `test_split: "test"`: 200 variations **[proposed]**
- `training_split`, `validation_split`, `fewshot_split`: `null` until fine-tuning (see Risks)

*Record schema:*
```json
{"id": "v001", "rates": ["59Cu(p,a)56Ni", "..."], "uncertainty_factor": [4.2, 1.8],
 "output": "peak_fit_chi2", "epsilon": 0.25, "budget_runs": 200, "optimal_steps": 6}
```
`optimal_steps` is for the scorer only and must never reach a planner.

## The problem each planner sees

| Item | Definition | Status |
|---|---|---|
| Rates | 20 of 42, drawn at random. 3a is excluded because it is already known to about ±15%. | [proposed] |
| Output scored | `peak_fit_chi2`, with `L_ratio` as a control | **[open 1]** |
| Goal ε | Remaining spread (standard deviation) ≤ ε × starting spread | [decided] |
| Value of ε | 0.25, also reported at 0.1 | **[open 2]** |
| Starting uncertainty | One factor per rate, drawn between ×1.5 and ×10 | **[open 3]** |
| A measurement | Removes that rate's uncertainty completely; every measurement costs the same | [proposed] |
| Interactions | Included up to pairs, so the residual isn't a simple sum over rates | [decided] |
| Run budget | 200 and 400; 80 and 3,120 as end points | [proposed] |

## Lookup rules

- `lookup(rate)` costs 4 runs and returns the change in the output at each scale factor.
- `lookup(rate_a, rate_b)` costs 16 runs and returns the change at each combination.
- `estimate(order)` is free. It calculates the residual from what the planner has looked up so far, so no model has to do the arithmetic.
- The environment counts runs and refuses lookups beyond the budget. A planner's own count is never used.

## Planners compared

All planners get the same variations, tools and budget.

| Planner | Uses | Role |
|---|---|---|
| Ranking | Single rates only | Simplest baseline |
| Greedy | Single rates, then pairs of the strongest singles | **Reference line** |
| Branch-point rule | Single rates, then pairs that share a target nucleus, e.g. 59Cu(p,a) and 59Cu(p,g) | Checks whether a simple rule is enough without a model |
| General model | Its own choice | Tests the harness |
| Fine-tuned model | Its own choice | Tests fine-tuning (later) |
| Optimum | Everything, through an integer solver | Zero point of the score; not a competitor |

## Task Configuration

*Task output format:* `output_type: generate_until`. Every planner is registered as an lm-eval model class, following the `lexical-overlap` example in genesis-skills. The class runs the planner's whole lookup loop and returns one JSON string.

*Prompt template:*
```
You plan nuclear reaction-rate measurements. Order these rates so that the fewest
measurements bring the spread in {{output}} down to {{epsilon}} of its starting value.
You may spend {{budget_runs}} simulation runs on lookups.

Rates and uncertainty factors:
59Cu(p,a)56Ni  x4.2
...

Return JSON: {"order": [all 20 rates, most important first]}
```

*Expected output:* `{"order": ["59Cu(p,a)56Ni", "59Cu(p,g)60Zn", "..."], "runs_used": 196}`. The wrapper adds `runs_used` from the environment's counter.

*Target extraction:* `doc_to_target: "optimal_steps"`

*Output post-processing:* read the last JSON object and match rate names exactly. A missing, repeated or unknown rate makes the answer invalid. An invalid answer scores as needing all 20 measurements and is also counted separately. **[proposed]**

*Metrics / process_results:*

| Metric | Definition | Better |
|---|---|---|
| `extra_steps` (main) | Measurements until the true residual is ≤ ε, minus `optimal_steps` | Lower |
| `optimal_rate` | Share of variations with zero extra steps | Higher |
| `runs_used` | Mean runs spent | Lower |
| `invalid` | Share of invalid answers | Lower |

All are means over variations. Planners return a full ordering and the scorer finds where it reaches ε, so stopping too early or too late doesn't affect the score. Tokens are recorded separately.

*Control:* the same variations with rate names replaced by `R01` to `R20`. The drop in score shows how much a model relies on physics knowledge.

## Implementation Plan

*Custom code required:*
- [ ] Generate variations and solve for `optimal_steps`
- [ ] Lookup environment with the budget counter
- [ ] Ranking, greedy and branch-point planners, registered as models
- [ ] `process_results` and the answer parser in `utils.py`
- [ ] Wrapper for the model-based planner

*Validation plan:*
1. Ranking and greedy reproduce the pilot table above.
2. No planner ever beats `optimal_steps`.
3. Spending past the budget is refused.
4. Invalid answers are caught: missing, repeated and unknown rates.
5. Run `--limit 5` and read all five transcripts before a full run.

*Dependencies:* `lm_eval` and `scipy` are not in this project's `pyproject.toml` and need to be added.

## Open decisions

1. **Output scored:** `peak_fit_chi2` (recommended: the only one of the two where choosing pairs matters), `L_ratio`, or both at once.
2. **ε:** 0.25 (recommended: larger gap between planners), 0.1, or a value tied to the observational uncertainty.
3. **Starting uncertainties:** random factors (recommended for the first version) or values from an evaluated rate library (more realistic, but needs a source).

## Risks and assumptions

- **The branch-point rule may be enough.** If it matches the optimum, a model adds nothing here and the problem needs to be harder. Test this before running any model.
- **Every variation shares one set of physics.** A fine-tuned model could memorize that the 59Cu pair matters. Before fine-tuning, hold out some *rates*, not just some variations.
- **`peak_fit_chi2` measures burst shape only.** A plan that is good for it isn't automatically good for rise time or fluence.
- **Three-rate interactions are ignored.** The corr3 scan could check this; that hasn't been done.
- **Very small pair effects are set to zero** as solver noise. The pilot assumed a noise level of 0.002 in `peak_fit_chi2`.

---

# Definition of Done (Planner)

- [ ] The three open decisions are settled
- [x] Example prompt and expected output shown
- [x] Output parsing defined
- [x] Metrics specified
- [x] Main risks listed

---

# Verification Checklists

*Filled in during data exploration and testing.*

---

# Implementation Notes

*Filled in during data exploration, implementation and testing.*
