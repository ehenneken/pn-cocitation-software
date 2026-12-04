"""
bootstrap_conditional.py -- citing-document bootstrap conditional on the initial state (second-round review).

The entire observed history up to and including the observed start year (1996-2000) is held fixed, with the observed start
year and core; only later years are resampled within calendar year (complete seed vectors, annual counts preserved).
Cumulative counts through the start year are observed, so no core pair can fall below c_min and no resample is rejected.
Failed fits are recorded as NaN and counted per statistic.
"""
from __future__ import annotations
import itertools
import numpy as np
from . import bootstrap as B

KEYS = ['tau', 'beta_origin', 'beta_free', 'beta_norm', 'frac_scale', 'norm_change']


def run(tsv_path, seeds, years, c_min=5, n_boot=1000, rng_seed=42, origin=1995):
    ss, M = B.load_papers(tsv_path, seeds, years)
    pairs = list(itertools.combinations(range(len(ss)), 2))
    cit0, co0 = B._cumulate([M[y] for y in years], pairs)
    si0, core0 = B._start_core(cit0, co0, pairs, len(years), c_min); start = years[si0]
    rng = np.random.default_rng(rng_seed); res = []
    for _ in range(n_boot):
        mats = [M[y] if y <= start else M[y][rng.integers(0, len(M[y]), len(M[y]))] for y in years]
        cit, co = B._cumulate(mats, pairs)
        res.append(B._summ(B._series(cit, co, pairs, years, si0, core0, c_min), origin))
    q = lambda k: [float(np.nanpercentile([r[k] for r in res], p)) for p in (2.5, 50, 97.5)]
    return dict(n=n_boot, usable=len(res), start=start, n_core_pairs=len(core0),
                valid_fits={k: int(sum(np.isfinite(r[k]) for r in res)) for k in KEYS}, **{k: q(k) for k in KEYS})


if __name__ == '__main__':
    import sys, json
    seeds = [l.split()[0] for l in open(sys.argv[2]) if l.strip() and not l.startswith('#')]
    print(json.dumps(run(sys.argv[1], seeds, list(range(1996, 2026))), indent=1))
