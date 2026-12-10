"""In-memory XRB campaign data and the aggregate queries behind the agent's tools.

Each campaign is read once (gzip + JSON is the slow part, ~12 s for all four) into
NumPy arrays; every query after that is a vectorized filter. The LLM never counts or
averages rows itself: these functions do the arithmetic and return small dicts.
"""
from __future__ import annotations

import gzip
import json
from array import array
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from my_agent import NucAstroManifest

FEATURES = [
    'peak_flux_1e9_erg_cm2_s', 'rise_time_s', 'duration_s', 'mean_A_ashes',
    'T_peak_GK', 'Q_nuc_MeV_per_u', 'fluence_1e6_erg_cm2', 't_to_runaway_s',
    'L_ratio', 'X_H_left', 'convexity', 'nonexp', 'gauss_frac',
    'peak_fit_S', 'peak_fit_A', 'peak_fit_dt_s', 'peak_fit_chi2',
    'recurrence_time_h', 'T_start_K',  # constant in these campaigns (model inputs)
]
# Light-curve observables + ash composition; all vary across runs (recurrence time does not).
DEFAULT_FEATURES = FEATURES[:4]
MARGINAL_NOTE = (
    'Effect = median relative change from the baseline over every run containing the rate. '
    'In multi-rate campaigns (corr2/corr3) this is a marginal effect: partner rates also vary.'
)


def split_rate(change: str) -> tuple[str, float]:
    """'59Cu(p,a)56Nix100' -> ('59Cu(p,a)56Ni', 100.0)."""
    rate, scale = change.rsplit('x', 1)
    return rate, float(scale)


class CampaignData:
    """One campaign's runs as arrays: features X, status, and a flat run-to-rate index."""

    def __init__(self, name: str, files: list[Path]) -> None:
        self.name = name
        # array() keeps numbers as raw 8-byte values while loading: ~5x less peak memory than lists.
        run_ids, status, rows, errors = [], [], array('d'), {}
        rate_ids: dict[str, int] = {}
        m_run, m_rate, m_scale = array('q'), array('q'), array('d')
        nan_row = [np.nan] * len(FEATURES)
        for path in files:
            with gzip.open(path, 'rt', encoding='utf-8') as fp:
                for line in fp:
                    r = json.loads(line)
                    i = len(run_ids)
                    run_ids.append(r['run_id'])
                    status.append(r['status'])
                    ft = r.get('features') or {}
                    rows.extend([ft.get(k, np.nan) for k in FEATURES] if ft else nan_row)
                    if r['status'] != 'ok':
                        errors[i] = r.get('error')
                    for change in r.get('inputs', {}).get('rate_changes') or []:
                        rate, scale = split_rate(change)
                        m_run.append(i)
                        m_rate.append(rate_ids.setdefault(rate, len(rate_ids)))
                        m_scale.append(scale)

        self.run_ids = run_ids
        self.status = np.array(status)
        self.errors = errors
        self.X = np.frombuffer(rows, dtype=float).reshape(-1, len(FEATURES))
        self.rates = list(rate_ids)              # rate id -> name
        self.m_run = np.frombuffer(m_run, dtype=np.int64)
        self.m_rate = np.frombuffer(m_rate, dtype=np.int64)
        self.m_scale = np.frombuffer(m_scale, dtype=float)

        n_changes = np.bincount(self.m_run, minlength=len(run_ids))
        self.is_baseline = n_changes == 0
        self.n_changes = n_changes
        self.baseline = np.nanmedian(self.X[self.is_baseline], axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            self.rel = (self.X - self.baseline) / np.abs(self.baseline)

    # ---------- helpers ----------
    def feature_index(self, feature: str) -> int:
        if feature not in FEATURES:
            raise ValueError(f'Unknown feature {feature!r}. Valid: {FEATURES}')
        return FEATURES.index(feature)

    def match_rate(self, rate: str) -> int:
        """Exact rate name, or a substring that matches exactly one rate."""
        if rate in self.rates:
            return self.rates.index(rate)
        hits = [r for r in self.rates if rate in r]
        if len(hits) == 1:
            return self.rates.index(hits[0])
        if not hits:
            raise ValueError(f'No rate matching {rate!r} in {self.name}.')
        raise ValueError(f'{rate!r} matches {len(hits)} rates, be more specific: {hits[:15]}')

    # ---------- queries (the tools) ----------
    def overview(self) -> dict[str, Any]:
        return {
            'campaign': self.name,
            'runs': len(self.run_ids),
            'status_counts': dict(Counter(self.status.tolist())),
            'rate_changes_per_run': {str(k): int(v) for k, v in zip(*np.unique(self.n_changes, return_counts=True))},
            'distinct_rates': len(self.rates),
            'scale_factors': sorted(set(self.m_scale.tolist())),
            'baseline_runs': int(self.is_baseline.sum()),
            'baseline': {f: float(self.baseline[self.feature_index(f)]) for f in DEFAULT_FEATURES},
            'features': FEATURES,
            'constant_features': [f for i, f in enumerate(FEATURES) if np.nanmax(np.abs(self.rel[:, i])) == 0],
        }

    def rate_sensitivity(self, feature: str, scale: float | None = None, top_k: int = 10) -> dict[str, Any]:
        f = self.feature_index(feature)
        keep = np.ones(len(self.m_run), bool) if scale is None else np.isclose(self.m_scale, scale)
        if not keep.any():
            raise ValueError(f'No runs at scale {scale} in {self.name}. Scales: {sorted(set(self.m_scale.tolist()))}')
        runs, rates = self.m_run[keep], self.m_rate[keep]
        vals = self.rel[runs, f]
        order = np.argsort(rates, kind='stable')
        rates, runs, vals = rates[order], runs[order], vals[order]
        bounds = np.flatnonzero(np.diff(rates)) + 1
        out = []
        for g_rate, g_runs, g_vals in zip(np.split(rates, bounds), np.split(runs, bounds), np.split(vals, bounds)):
            ok = ~np.isnan(g_vals)
            if not ok.any():
                continue
            j = int(np.nanargmax(np.abs(g_vals)))
            out.append({
                'rate': self.rates[g_rate[0]],
                'n_runs': int(ok.sum()),
                'median_rel_change': float(np.median(g_vals[ok])),
                'max_abs_rel_change': float(g_vals[j]),
                'max_run_id': self.run_ids[g_runs[j]],
            })
        out.sort(key=lambda d: abs(d['median_rel_change']), reverse=True)
        return {
            'campaign': self.name, 'feature': feature, 'scale': scale,
            'baseline_value': float(self.baseline[f]), 'rates_ranked': len(out),
            'top': out[:max(1, min(top_k, 50))], 'method': MARGINAL_NOTE,
        }

    def rate_effect(self, rate: str, feature: str) -> dict[str, Any]:
        f, r = self.feature_index(feature), self.match_rate(rate)
        sel = self.m_rate == r
        by_scale = []
        for s in sorted(set(self.m_scale[sel].tolist())):
            runs = self.m_run[sel & np.isclose(self.m_scale, s)]
            vals = self.rel[runs, f]
            vals = vals[~np.isnan(vals)]  # failed runs have no features
            by_scale.append({
                'scale': s, 'n_runs': int(runs.size), 'n_failed': int((self.status[runs] != 'ok').sum()),
                'median_rel_change': float(np.median(vals)) if vals.size else None,
                'min_rel_change': float(vals.min()) if vals.size else None,
                'max_rel_change': float(vals.max()) if vals.size else None,
            })
        return {
            'campaign': self.name, 'rate': self.rates[r], 'feature': feature,
            'baseline_value': float(self.baseline[f]), 'by_scale': by_scale, 'method': MARGINAL_NOTE,
        }

    def failures(self) -> dict[str, Any]:
        runs = []
        for i, err in self.errors.items():
            changes = [f'{self.rates[k]}x{s:g}' for k, s in
                       zip(self.m_rate[self.m_run == i], self.m_scale[self.m_run == i])]
            runs.append({'run_id': self.run_ids[i], 'status': str(self.status[i]), 'error': err, 'rate_changes': changes})
        shared = sorted(set.intersection(*(set(r['rate_changes']) for r in runs))) if runs else []
        return {'campaign': self.name, 'n_failures': len(runs), 'shared_by_all': shared, 'runs': runs}


@cache
def load(campaign: str) -> CampaignData:
    """Load a campaign once per process; later calls return the cached arrays."""
    files = NucAstroManifest()._campaign_files().get(campaign)
    if not files:
        raise ValueError(f'Unknown campaign {campaign!r}. Valid: {campaign_names()}')
    return CampaignData(campaign, files)


def campaign_names() -> list[str]:
    return sorted(NucAstroManifest()._campaign_files())
