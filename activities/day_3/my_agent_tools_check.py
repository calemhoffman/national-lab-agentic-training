"""Assert-based self-check for xrb_data.py against facts measured from the raw manifests.

Run: uv run python my_agent_tools_check.py   (~30 s: loads all campaigns, re-streams one)
"""
import gzip
import json
import time

import numpy as np

import xrb_data

NOFLOW, FULL = 'onezonerp_gs1826_corr3subscan_noflow', 'onezonerp_gs1826_fullscan_improv'
CORR2 = 'onezonerp_gs1826_corr2subscan_improv'
EXPECTED_ROWS = {
    CORR2: 32541,
    'onezonerp_gs1826_corr3subscan_flows': 134779,
    NOFLOW: 735456,
    FULL: 61694,
}

t = time.time()
for name, rows in EXPECTED_ROWS.items():
    ov = xrb_data.load(name).overview()
    assert ov['runs'] == rows, (name, ov['runs'])
    assert np.isclose(ov['baseline']['peak_flux_1e9_erg_cm2_s'], 74.11478805677434), name
print(f'row counts + shared baseline ok ({time.time() - t:.0f}s to load)')

fail = xrb_data.load(NOFLOW).failures()
assert fail['n_failures'] == 6 and fail['shared_by_all'] == ['59Cu(p,a)56Nix100'], fail['shared_by_all']
assert xrb_data.load(FULL).failures()['n_failures'] == 2
at100 = {d['scale']: d for d in xrb_data.load(NOFLOW).rate_effect('59Cu(p,a)56Ni', 'peak_flux_1e9_erg_cm2_s')['by_scale']}[100.0]
assert (at100['n_runs'], at100['n_failed']) == (13120, 6), at100
assert {'recurrence_time_h', 'T_start_K'} <= set(xrb_data.load(NOFLOW).overview()['constant_features'])
print('failures + constant features ok')

# Independent route: stream the raw JSON for one rate and compare medians with rate_effect.
# corr2, because there every rate appears in many runs (fullscan has 1 run per rate and scale).
full = xrb_data.load(FULL)
corr2 = xrb_data.load(CORR2)
top = corr2.rate_sensitivity('peak_flux_1e9_erg_cm2_s', scale=100, top_k=1)['top'][0]
rate, base = top['rate'], 74.11478805677434
raw = []
for path in xrb_data.NucAstroManifest()._campaign_files()[CORR2]:
    for line in gzip.open(path, 'rt'):
        r = json.loads(line)
        if r.get('features') and f'{rate}x100' in (r['inputs'].get('rate_changes') or []):
            raw.append((r['features']['peak_flux_1e9_erg_cm2_s'] - base) / base)
eff = {d['scale']: d for d in corr2.rate_effect(rate, 'peak_flux_1e9_erg_cm2_s')['by_scale']}
assert len(raw) > 10 and np.isclose(np.median(raw), eff[100.0]['median_rel_change']), (np.median(raw), eff[100.0])
assert np.isclose(top['median_rel_change'], eff[100.0]['median_rel_change'])
print(f'independent check ok: {rate} x100 -> peak flux {np.median(raw):+.1%} ({len(raw)} runs)')

for bad in (lambda: full.rate_effect('nonsense', 'T_peak_GK'), lambda: full.feature_index('flux')):
    try:
        bad()
        raise AssertionError('expected ValueError')
    except ValueError:
        pass
print('error messages ok\nALL CHECKS PASSED')
