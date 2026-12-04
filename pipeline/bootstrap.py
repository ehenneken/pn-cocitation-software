from __future__ import annotations
"""
bootstrap.py — Year-stratified citing-document bootstrap (paper Sec. 2.9).

Within each calendar year, citing papers are resampled with replacement together
with their complete seed-citation vectors, so a paper's co-citations stay intact and
the number of citing papers per year is preserved. Cumulative counts, distances and
fits are then recomputed.

  recompute_core=False : core pair set and start year fixed at the original data
                         (resamples in which a core pair falls below c_min are unusable
                         and counted; CIs are conditional on usable resamples)
  recompute_core=True  : start year and core set recomputed per resample (all resamples usable
                         in the PN data); this is the headline interval
"""
import csv
import itertools
import math
import numpy as np
from . import geometry as geo, cohesion as C


def load_papers(tsv_path, seeds, years):
    idx = {s: i for i, s in enumerate(sorted(seeds))}
    papers = {y: {} for y in years}
    with open(tsv_path, newline='') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            y = int(r['year'])
            if r['cited_bibcode'] in idx and y in papers:
                papers[y].setdefault(r['citing_bibcode'], np.zeros(len(idx), int))[idx[r['cited_bibcode']]] = 1
    return sorted(idx), {y: np.array(list(v.values())) for y, v in papers.items()}


def _cumulate(mats, pairs):
    cit = np.cumsum([m.sum(0) for m in mats], axis=0)
    co = np.cumsum([[(m[:, i] * m[:, j]).sum() for i, j in pairs] for m in mats], axis=0)
    return cit, co


def _distances(cit, co, yi, pairs, sel, c_min):
    out = {}
    for k, (i, j) in enumerate(pairs):
        if sel is not None and (i, j) not in sel:
            continue
        d = geo.solve_distance(cit[yi, i], cit[yi, j], co[yi, k], c_min=c_min)
        if d is None:
            if sel is not None:
                return None
            continue
        out[(i, j)] = d
    return out


def _start_core(cit, co, pairs, ny, c_min):
    Dl = [_distances(cit, co, yi, pairs, None, c_min) for yi in range(ny)]
    n = [len(D) for D in Dl]
    si = next(yi for yi in range(ny) if n[yi] >= max(n) // 2)
    return si, set(Dl[si])


def _series(cit, co, pairs, years, si, core, c_min):
    ys, g, nm, rs, rf = [], [], [], [], []
    u0 = None
    for yi in range(si, len(years)):
        D = _distances(cit, co, yi, pairs, core, c_min)
        if D is None:
            return None
        rr = np.sqrt(cit[yi] / math.pi)
        if u0 is None:                       # start-year normalized separations, frozen for the reference
            u0 = {p: D[p] / (rr[p[0]] + rr[p[1]]) for p in core}
        rf.append(1 / np.mean([u0[p] * (rr[p[0]] + rr[p[1]]) for p in core]))
        g.append(1 / np.mean(list(D.values())))
        nm.append(1 / np.mean([D[p] / (rr[p[0]] + rr[p[1]]) for p in core]))
        rs.append(np.mean([rr[p[0]] + rr[p[1]] for p in core]))
        ys.append(years[yi])
    return np.array(ys, float), np.array(g), np.array(nm), np.array(rs), np.array(rf)


def _summ(ser, origin):
    y, g, nm, rs, rf = ser
    b = C.fit_pl_free(y, g)
    return dict(tau=C.fit_exp(y, g)['tau'], beta_origin=C.fit_pl_fixed(y, g, origin)['beta'],
                beta_free=b['beta'] if b else np.nan, beta_norm=C.fit_pl_fixed(y, nm, origin)['beta'],
                frac_scale=math.log(rs[-1] / rs[0]) / math.log(g[0] / g[-1]),
                frac_ref=math.log(g[0] / rf[-1]) / math.log(g[0] / g[-1]),
                ref_max_rel_err=float(np.max(np.abs(rf / g - 1))), norm_change=nm[-1] / nm[0] - 1)


def citing_bootstrap(tsv_path, seeds, years, c_min=5, n_boot=1000, rng_seed=42,
                     recompute_core=True, origin=1995):
    seeds_sorted, M = load_papers(tsv_path, seeds, years)
    pairs = list(itertools.combinations(range(len(seeds_sorted)), 2))
    cit0, co0 = _cumulate([M[y] for y in years], pairs)
    si0, core0 = _start_core(cit0, co0, pairs, len(years), c_min)
    rng = np.random.default_rng(rng_seed)
    res, bad = [], 0
    for _ in range(n_boot):
        mats = [M[y][rng.integers(0, len(M[y]), len(M[y]))] for y in years]
        cit, co = _cumulate(mats, pairs)
        try:
            si, core = _start_core(cit, co, pairs, len(years), c_min) if recompute_core else (si0, core0)
            ser = _series(cit, co, pairs, years, si, core, c_min)
            if ser is None:
                bad += 1
                continue
            r = _summ(ser, origin); r['start'] = years[si]; res.append(r)
        except Exception:
            bad += 1
    keys = ['tau', 'beta_origin', 'beta_free', 'beta_norm', 'frac_scale', 'frac_ref', 'ref_max_rel_err', 'norm_change']
    q = lambda k: [float(np.nanpercentile([r[k] for r in res], p)) for p in (2.5, 50, 97.5)]
    out = dict(n=n_boot, usable=len(res), unusable=bad, recompute_core=recompute_core,
               valid_fits={k: int(sum(np.isfinite(r[k]) for r in res)) for k in keys},   # failed fits are NaN
               **{k: q(k) for k in keys})
    if recompute_core:
        out['start_year_counts'] = {int(s): int(sum(r['start'] == s for r in res)) for s in sorted({r['start'] for r in res})}
    return out
