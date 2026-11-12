"""Checks for med_budget.py. Needs MED_CALC_DIR. Run: uv run python test_med_budget.py"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "med_budget.py")
CALC = os.environ.get("MED_CALC_DIR", "")
assert os.path.isfile(os.path.join(CALC, "run_sequence.py")), "set MED_CALC_DIR first"


def run(*args):
    return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True)


def rows(*args):
    r = run(*args, "--json")
    assert r.returncode == 0, r.stderr
    return {row["two_j"]: row for row in json.loads(r.stdout)["rows"]}


def vault_status():
    r = subprocess.run(["git", "status", "--porcelain", "."], cwd=CALC, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


before = vault_status()

# 1. Every dataset reproduces the committed MED_RESULTS_TABLE.md (no numbers hard-coded here)
table = open(os.path.join(CALC, "MED_RESULTS_TABLE.md")).read().replace("−", "-")
in_table = set(re.findall(r"-?\d+\.\d", table))
for ds in ("cl34_jun", "cl34_nov", "k38_oct"):
    for row in rows("--dataset", ds).values():
        for k in ("E_EMSO", "E_ll", "E_Cr", "predicted"):
            assert f"{row[k]:.1f}" in in_table, f"{ds} 2J={row['two_j']} {k}={row[k]:.1f} not in table"

# 2. E_EMSO and E_ll scale linearly with C2S; E_Cr does not
full, half = rows("--mass", "35", "--c2s", "13:1.0")[13], rows("--mass", "35", "--c2s", "13:0.5")[13]
assert abs(half["E_EMSO"] - full["E_EMSO"] / 2) < 1e-9 and abs(half["E_ll"] - full["E_ll"] / 2) < 1e-9
assert half["E_Cr"] == full["E_Cr"]

# 3. Measured values and residuals come from systems.yaml (incl. states run_sequence.MED_EXP lacks)
r39 = rows("--mass", "39", "--c2s", "7:0.1,15:0.5")
assert r39[7]["measured"] is not None and r39[15]["measured"] is not None
for row in r39.values():
    assert abs(row["residual"] - (row["predicted"] - row["measured"])) < 1e-9
assert rows("--mass", "35", "--c2s", "17:0.2")[17]["measured"] is None   # no data -> None, flagged
assert "no measured MED" in rows("--mass", "35", "--c2s", "17:0.2")[17]["flags"]

# 4. Flags
assert any("anchor" in f for f in rows("--dataset", "cl34_jun")[13]["flags"])
assert any("upper limit" in f for f in rows("--dataset", "cl34_jun")[9]["flags"])
assert any("outside" in f for f in rows("--mass", "31", "--c2s", "13:1.0")[13]["flags"])

# 5. Bad input -> exit code 2 with a clear message, never a traceback
BAD = [
    ("--mass", "37", "--c2s", "13:1.0"), ("--mass", "35", "--c2s", "13:-0.2"),
    ("--mass", "35", "--c2s", "13:nan"), ("--mass", "35", "--c2s", "12:1.0"),
    ("--mass", "35", "--c2s", "13"), ("--mass", "35", "--c2s", "13:1", "--orbit", "9z9/2"),
    ("--mass", "35", "--c2s", "13:1", "--upper", "9"), ("--dataset", "nope"),
]
for args in BAD:
    r = run(*args)
    assert r.returncode == 2 and r.stderr.startswith("error:") and "Traceback" not in r.stderr, (args, r.stderr)

# 6. Read-only: the med_calc folder is unchanged
assert vault_status() == before, "med_calc folder changed during tests"

print("all med_budget checks passed")
