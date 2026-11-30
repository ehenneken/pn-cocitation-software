from __future__ import annotations
"""
quads.py — Quadruple-citation diagnostics (exploratory; paper Sec. 4.6).

Four circles are specified by six pairwise distances, but a planar configuration of
four points has only five degrees of freedom, so the placement is over-determined and
the quadruple overlap depends on which circle is placed last. This module reports:

  residual   norm of the three distance residuals of the last-placed circle divided by
             its mean distance to the other three (a norm, not an RMS; rms = norm/√3)
  gram_off   share of the squared eigenvalues of the double-centred Gram matrix carried by
             the 3rd and 4th eigenvalue (0 for an exactly planar set of distances)
  anchor     all four choices of the last-placed circle, all quads with six valid pairs,
             regardless of the sign of the overlap
  gamma4_by_anchor   Γ₄ for each last-placed choice, and the anchor-averaged quad area
"""
import itertools
import math
import numpy as np
from . import geometry as geo


def _quads(data, D):
    for q in itertools.combinations(sorted(data['seeds']), 4):
        pr = list(itertools.combinations(q, 2))
        if any((a, b) not in D for a, b in pr):
            continue
        D4 = np.zeros((4, 4))
        for a, b in pr:
            D4[q.index(a), q.index(b)] = D4[q.index(b), q.index(a)] = D[(a, b)]
        yield q, D4


def gram_off_plane(D4):
    J = np.eye(4) - 0.25
    w = np.sort(np.linalg.eigvalsh(-0.5 * J @ (D4 ** 2) @ J))[::-1]
    return float((w[2] ** 2 + w[3] ** 2) / np.sum(w ** 2)), bool(w[-1] < -1e-9 * abs(w[0]))


def quad_diagnostics(data, year, c_min=5):
    D = geo.distance_matrix(data, year, c_min=c_min)
    rows = []
    for q, D4 in _quads(data, D):
        norms = []
        for k in range(4):
            order = [i for i in range(4) if i != k] + [k]
            r = geo.place_circles(D4[np.ix_(order, order)], 4)
            norms.append(None if r is None else r[2])
        if any(n is None for n in norms):
            continue
        off, neg = gram_off_plane(D4)
        rows.append(dict(quad=q, norms=norms, gram_off=off, negative_eig=neg))
    return rows


def gamma4_by_anchor(data, year, c_min=5, ngrid=300):
    D = geo.distance_matrix(data, year, c_min=c_min)
    per_k = [[] for _ in range(4)]
    sym, symn = [], []
    for q, D4 in _quads(data, D):
        rad = np.array([math.sqrt(data['cum_cit'][s][year] / math.pi) for s in q])
        Qs = []
        for k in range(4):
            order = [i for i in range(4) if i != k] + [k]
            r = geo.place_circles(D4[np.ix_(order, order)], 4)
            if r is None:
                Qs.append(np.nan); continue
            Q = geo.grid_overlap(r[0], r[1], rad[order], ngrid=ngrid)
            per_k[k].append(Q); Qs.append(Q)
        if not any(np.isnan(Qs)):
            sym.append(np.mean(Qs)); symn.append(np.mean(Qs) / (math.pi * rad.min() ** 2))
    g = lambda a: (1 / np.mean(a) if len(a) >= 3 and np.mean(a) > 0 else None)
    pos = lambda a: [x for x in a if x > 0]
    return dict(year=year, n_quads=len(sym), g4_by_last=[g(pos(a)) for a in per_k],
                n_pos_by_last=[len(pos(a)) for a in per_k], g4_sym=g(sym), g4_sym_norm=g(symn))


def observed_vs_predicted(data, year, c_min=5, ngrid=400):
    """Pearson/Spearman r between observed quad-citation counts and predicted overlap area,
    for each choice of the last-placed circle and for the anchor-averaged area."""
    from scipy.stats import pearsonr, spearmanr
    D = geo.distance_matrix(data, year, c_min=c_min)
    obs, Q = [], []
    for q, D4 in _quads(data, D):
        rad = np.array([math.sqrt(data['cum_cit'][s][year] / math.pi) for s in q])
        row = []
        for k in range(4):
            order = [i for i in range(4) if i != k] + [k]
            r = geo.place_circles(D4[np.ix_(order, order)], 4)
            row.append(geo.grid_overlap(r[0], r[1], rad[order], ngrid=ngrid))
        obs.append(data['cum_quadcit'][q][year]); Q.append(row)
    obs, Q = np.array(obs, float), np.array(Q)
    out = dict(year=year, n=len(obs),
               pearson_by_last=[float(pearsonr(obs, Q[:, k])[0]) for k in range(4)],
               spearman_by_last=[float(spearmanr(obs, Q[:, k])[0]) for k in range(4)],
               pearson_mean_anchor=float(pearsonr(obs, Q.mean(1))[0]),
               spearman_mean_anchor=float(spearmanr(obs, Q.mean(1))[0]),
               frac_sign_dependent=float(np.mean(((Q > 0).any(1)) & ((Q == 0).any(1)))))
    return out
