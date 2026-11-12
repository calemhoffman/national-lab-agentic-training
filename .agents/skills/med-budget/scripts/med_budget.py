"""Forward MED decomposition for T=1/2 mirror pairs, compared to measured MEDs.

Thin wrapper around the med_calc package (run_sequence.compute_rows), which lives
outside this repo. Point MED_CALC_DIR at the folder that contains run_sequence.py.
Read-only: never writes into med_calc.

  med_budget.py --list
  med_budget.py --dataset cl34_jun
  med_budget.py --mass 35 --c2s "9:0.3,13:1.0" [--upper 9] [--orbit 0f7/2]
  add --json for machine-readable output
"""
import argparse
import json
import math
import os
import sys

sys.dont_write_bytecode = True  # keep __pycache__ out of med_calc

ANCHOR_FIT = {35, 39}           # E_Cr screening (0.108) was fitted on these 13/2- states
MAX_C2S = 1.5


def fail(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(2)


def load_med_calc():
    d = os.environ.get("MED_CALC_DIR", "")
    if not os.path.isfile(os.path.join(d, "run_sequence.py")):
        fail("set MED_CALC_DIR to the med_calc folder (the one containing run_sequence.py)")
    os.chdir(d)                 # med_calc opens inputs/*.yaml relative to its own folder
    sys.path.insert(0, d)
    import yaml
    import run_sequence
    import constants
    c2s_cfg = yaml.safe_load(open("inputs/c2s.yaml"))
    systems = yaml.safe_load(open("inputs/systems.yaml"))
    return run_sequence, constants, c2s_cfg, systems


def measured(systems: dict, mass: int, two_j: int):
    v = systems.get("med_experimental", {}).get(mass, {}).get(two_j)
    return v["med"] if isinstance(v, dict) else v   # accepts a future {med:, source:} format


def parse_c2s(text: str, orbit: str, upper: set[int]) -> dict:
    states = {}
    for part in text.split(","):
        try:
            tj_s, val_s = part.split(":")
            tj, val = int(tj_s), float(val_s)
        except ValueError:
            fail(f"bad --c2s entry {part!r}; expected 2J:C2S, e.g. 13:1.0")
        if tj <= 0 or tj % 2 == 0:
            fail(f"2J must be a positive odd integer, got {tj}")
        if not math.isfinite(val) or not 0 <= val <= MAX_C2S:
            fail(f"C2S for 2J={tj} must be between 0 and {MAX_C2S}, got {val}")
        states[str(tj)] = {"orbit": orbit, "c2s": val, **({"limit": "upper"} if tj in upper else {})}
    if missing := upper - {int(k) for k in states}:
        fail(f"--upper lists 2J={sorted(missing)} with no C2S given")
    return states


def flags(mass: int, row: dict) -> list[str]:
    f = []
    if row["tj"] == 13 and mass in ANCHOR_FIT:
        f.append("anchor: E_Cr fitted here, agreement is not a test")
    if row["limit"] == "upper":
        f.append("C2S is an upper limit: predicted MED is a bound")
    if row["exp"] is None:
        f.append("no measured MED")
    if mass not in ANCHOR_FIT:
        f.append("outside E_Cr calibration (A=31 anchor needs ~0.21, not 0.108)")
    return f


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--list", action="store_true", help="show systems, datasets and measured MEDs")
    src.add_argument("--dataset", help="dataset key from med_calc inputs/c2s.yaml")
    src.add_argument("--c2s", help='custom strengths "2J:C2S,...", e.g. "9:0.3,13:1.0" (needs --mass)')
    p.add_argument("--mass", type=int, help="A of the mirror pair (31, 35 or 39)")
    p.add_argument("--orbit", default="0f7/2", help="valence orbit for --c2s (default 0f7/2)")
    p.add_argument("--upper", default="", help='2J values whose C2S is an upper limit, e.g. "9,11"')
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    a = p.parse_args()

    rs, constants, c2s_cfg, systems = load_med_calc()
    known_masses = set(systems["systems"])

    if a.list:
        print("Systems:", ", ".join(f"A={m} ({s['pair']})" for m, s in systems["systems"].items()))
        print("\nDatasets (c2s.yaml):")
        for k, ds in c2s_cfg["datasets"].items():
            sts = ", ".join(f"{tj}:{s['c2s']}{'(UL)' if s.get('limit') == 'upper' else ''}"
                            for tj, s in sorted(ds["states"].items(), key=lambda kv: int(kv[0])))
            print(f"  {k:<10} A={ds['mass']}  {sts}   {ds.get('label', '')}")
        print("\nMeasured MEDs, keV (systems.yaml), 2J: MED")
        for m, d in systems["med_experimental"].items():
            print(f"  A={m}: " + ", ".join(f"{tj}: {measured(systems, m, tj)}" for tj in sorted(d)))
        return

    if a.dataset:
        if a.dataset not in c2s_cfg["datasets"]:
            fail(f"unknown dataset {a.dataset!r}; choose from {sorted(c2s_cfg['datasets'])}")
        name, ds = a.dataset, c2s_cfg["datasets"][a.dataset]
    else:
        if a.mass not in known_masses:
            fail(f"--mass must be one of {sorted(known_masses)}, got {a.mass}")
        if a.orbit not in constants.ORBITS:
            fail(f"unknown orbit {a.orbit!r}; choose from {sorted(constants.ORBITS)}")
        try:
            upper = {int(x) for x in a.upper.split(",") if x.strip()}
        except ValueError:
            fail(f"bad --upper {a.upper!r}; expected e.g. 9,11")
        name = "custom"
        ds = {"label": "custom C2S", "mass": a.mass, "norm": 1.0,
              "states": parse_c2s(a.c2s, a.orbit, upper)}

    mass = ds["mass"]
    rows = rs.compute_rows({"datasets": {name: ds}})
    out = []
    for r in rows:
        exp = measured(systems, mass, r["tj"])
        r = {**r, "exp": exp, "diff": None if exp is None else r["total"] - exp}
        out.append({"two_j": r["tj"], "c2s": r["c2s"], "E_EMSO": r["e_emso"], "E_ll": r["e_ll"],
                    "E_Cr": r["e_cr"], "E_CM": r["e_cm"], "predicted": r["total"],
                    "measured": exp, "residual": r["diff"], "flags": flags(mass, r)})

    if a.json:
        print(json.dumps({"dataset": name, "label": ds.get("label"), "mass": mass,
                          "pair": systems["systems"][mass]["pair"], "rows": out}, indent=2))
        return

    fmt = lambda v: "--" if v is None else f"{v:+.1f}"
    print(f"MED budget, A={mass} ({systems['systems'][mass]['pair']}), dataset: {name}, keV")
    print("| 2J | C2S | E_EMSO | E_ll | E_Cr | E_CM | predicted | measured | residual | flags |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for o in out:
        print(f"| {o['two_j']}/2- | {o['c2s']:.2f} | {fmt(o['E_EMSO'])} | {fmt(o['E_ll'])} | {fmt(o['E_Cr'])} | "
              f"{fmt(o['E_CM'])} | {fmt(o['predicted'])} | {fmt(o['measured'])} | {fmt(o['residual'])} | "
              f"{'; '.join(o['flags'])} |")
    print("\nresidual = predicted - measured. E_CM is not calculated (0); see SKILL.md caveats.")


if __name__ == "__main__":
    main()
