from __future__ import annotations
"""
scale.py — Scale-confound analyses (paper Sections 2.10 and 4.4).

In the circle model areas are proportional to counts. If all counts grow by a
common factor λ, distances grow as √λ and any inverse-distance cohesion falls as
λ^(-1/2) with no change in relative geometry. These functions separate that
geometric scale growth from changes in the relative arrangement:

  normalized_cohesion   Γ̃₂ = 1 / mean[ d_ij / (r_i + r_j) ]           (scale-free)
  scale_only_reference  raw Γ₂ predicted if every pair keeps its start-year
                        normalized separation u_ij = d_ij/(r_i+r_j) fixed
  fixed_support_omega3  Ω₃ (and its normalized form, T / π r_min²) on the set of
                        triples valid at the half-coverage start, fixed thereafter
"""
import itertools
import math
import numpy as np
from . import geometry as geo, cohesion as C


def _rad(data, s, y):
    return math.sqrt(data['cum_cit'][s][y] / math.pi)


def normalized_cohesion(data, core, s, c_min=5):
    ys, raw, nrm, rsum = [], [], [], []
    for y in data['years']:
        if y < s:
            continue
        D = geo.distance_matrix(data, y, c_min=c_min)
        ys.append(y)
        raw.append(1 / np.mean([D[p] for p in core]))
        nrm.append(1 / np.mean([D[p] / (_rad(data, p[0], y) + _rad(data, p[1], y)) for p in core]))
        rsum.append(np.mean([_rad(data, p[0], y) + _rad(data, p[1], y) for p in core]))
    return np.array(ys, float), np.array(raw), np.array(nrm), np.array(rsum)


def scale_only_reference(data, core, s, c_min=5):
    D0 = geo.distance_matrix(data, s, c_min=c_min)
    u0 = {p: D0[p] / (_rad(data, p[0], s) + _rad(data, p[1], s)) for p in core}
    return np.array([1 / np.mean([u0[p] * (_rad(data, p[0], y) + _rad(data, p[1], y)) for p in core])
                     for y in data['years'] if y >= s])


def _triples_at(data, y, c_min, t_min, ngrid):
    D = geo.distance_matrix(data, y, c_min=c_min)
    out = {}
    for t in itertools.combinations(sorted(data['seeds']), 3):
        pr = [(min(a, b), max(a, b)) for a, b in itertools.combinations(t, 2)]
        if any(p not in D for p in pr):
            continue
        dij, dik, djk = (D[p] for p in pr)
        if dij + dik < djk - 1e-6 or dij + djk < dik - 1e-6 or dik + djk < dij - 1e-6:
            continue
        r = [_rad(data, s, y) for s in t]
        T = geo.triple_overlap(dij, dik, djk, *r, ngrid=ngrid)
        if T is not None and T >= t_min:
            out[t] = (T, min(r))
    return out


def fixed_support_omega3(data, c_min=5, t_min=0.1, ngrid=500):
    tri = {y: _triples_at(data, y, c_min, t_min, ngrid) for y in data['years']}
    n = {y: len(v) for y, v in tri.items()}
    st = next(y for y in data['years'] if n[y] >= max(n.values()) // 2)
    T0 = set(tri[st])
    ok = [y for y in data['years'] if y >= st and T0 <= set(tri[y])]
    raw = np.array([1 / np.mean([tri[y][t][0] for t in T0]) for y in ok])
    nrm = np.array([1 / np.mean([tri[y][t][0] / (math.pi * tri[y][t][1] ** 2) for t in T0]) for y in ok])
    return dict(start=st, n_triples=len(T0), years=np.array(ok, float), raw=raw, norm=nrm)


def exponents(y, g, origin=1995):
    """Power-law exponents (fixed origin and free origin) under one loss (nonlinear least squares)."""
    a = C.fit_pl_fixed(y, g, origin)
    b = C.fit_pl_free(y, g)
    return dict(beta_origin=a['beta'], r2_origin=a['r2'],
                beta_free=b['beta'] if b else None, t0=b['t0'] if b else None, r2_free=b['r2'] if b else None)


def decomposition(data, core, s, c_min=5):
    """Endpoint log-decomposition of the raw cohesion decline (descriptive, not causal).

    Γ₂ = 1 / (R̄ · u^w) exactly, with R̄ = mean(R_p), R_p = r_i + r_j, and the radius-weighted
    normalized separation u^w = mean(R_p u_p) / R̄. Hence
        ln[Γ₂(s)/Γ₂(t)] = ln[R̄(t)/R̄(s)] + ln[u^w(t)/u^w(s)]  (exact);
    'share_radius' is the first term divided by the left-hand side. The scale-only reference
    freezes every pair's start-year u_p; 'share_ref' = ln[Γ₂(s)/Γ_ref(t)] / ln[Γ₂(s)/Γ₂(t)].
    The unweighted Γ̃₂ = 1/mean(u_p) differs from 1/u^w by the covariance of R_p and u_p."""
    ys, raw, nrm, rsum = normalized_cohesion(data, core, s, c_min)
    ref = scale_only_reference(data, core, s, c_min)
    uw = 1 / (raw * rsum)
    lhs = math.log(raw[0] / raw[-1])
    return dict(years=ys.tolist(), u_weighted=uw.tolist(), u_weighted_change=float(uw[-1] / uw[0] - 1),
                share_radius=float(math.log(rsum[-1] / rsum[0]) / lhs),
                share_uw=float(math.log(uw[-1] / uw[0]) / lhs),
                share_ref=float(math.log(raw[0] / ref[-1]) / lhs),
                ref_max_rel_err=float(np.max(np.abs(ref / raw - 1))),
                ref_max_rel_err_year=int(ys[int(np.argmax(np.abs(ref / raw - 1)))]),
                normalized_change=float(nrm[-1] / nrm[0] - 1),
                pair_u_ratios=None)
