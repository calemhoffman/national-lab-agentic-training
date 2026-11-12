---
name: med-budget
description: Calculate the mirror energy difference (MED) decomposition (E_EMSO, E_ll, E_Cr, E_CM) for T=1/2 mirror pairs A=31, 35, 39 (31S-31P, 35Ar-35Cl, 39Ca-39K) from spectroscopic factors C2S, and compare the prediction to measured MEDs. Use when asked to predict MEDs, compare a C2S dataset (cl34_jun, cl34_nov, k38_oct) to experiment, explain which term drives a state's MED, or test what a given C2S would imply for an MED.
---

# MED budget

Runs a validated first-principles MED calculator (`med_calc`, outside this repo)
and returns a per-state table: each decomposition term, the predicted MED, the
measured MED, the residual, and flags that say how far to trust each row.

**Always use the script. Do not compute MED terms by hand, read the med_calc
source to re-derive them, or parse `med.dat`.**

## Setup

`MED_CALC_DIR` must point at the `med_calc` folder (the one containing
`run_sequence.py`). Just run the script: it reports if setup is missing. Do not
inspect environment variables or search the filesystem for the path; if the
script says it is not set, ask the user.

## Commands

`SKILL_DIR` is this skill's folder (in this repo: `.agents/skills/med-budget`).
Run from the repository root so `uv` finds the project environment:

```bash
uv run python SKILL_DIR/scripts/med_budget.py --list                  # systems, C2S datasets, measured MEDs
uv run python SKILL_DIR/scripts/med_budget.py --dataset cl34_jun      # a stored C2S dataset
uv run python SKILL_DIR/scripts/med_budget.py --mass 35 --c2s "9:0.3,13:1.0" --upper 9   # user-supplied C2S
```

- `--c2s` takes `2J:C2S` pairs; 2J is twice the spin (13 means 13/2-).
- `--upper 9,11` marks those C2S values as upper limits.
- `--orbit` changes the valence orbit (default `0f7/2`).
- `--json` gives machine-readable output.
- Run `--list` first if you don't know which datasets or states exist.

## Reading the output

Columns: `E_EMSO` (electromagnetic spin-orbit), `E_ll` (orbit-orbit), `E_Cr`
(Coulomb radial / core expansion), `E_CM` (Coulomb multipole), `predicted` (sum),
`measured`, and `residual = predicted - measured`. All values are in keV.

- `E_EMSO` and `E_ll` scale linearly with C2S. `E_Cr` is constant across a band.
- A row's **flags** say how far to trust it. Always repeat them to the user.

## Caveats (state them when reporting results)

1. **The 13/2- anchor (A=35, 39) is not a test.** The E_Cr screening (0.108) was
   fitted on those states, so agreement there is by construction.
2. **E_CM is not calculated (shown as 0).** It needs full shell-model
   wavefunctions. Lower-spin states therefore come out systematically too
   negative; a large negative residual at low spin is expected, not a failure.
3. **An upper-limit C2S makes the prediction a bound**, not a value.
4. **A=31 is outside the E_Cr calibration** (its anchor needs about 0.21, not 0.108).
5. **C2S values are provisional**, and measured MEDs carry no uncertainties yet,
   so no residual can be called significant.
6. Some states have no measured MED. The row says "no measured MED"; never fill it in.

## When the user asks "why"

Read `references/decomposition.md` for the meaning of each term and its equation.
