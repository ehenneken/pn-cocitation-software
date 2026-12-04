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
  anchor     all four choices of the last-placed circle

Conventions (one set, used for every quad number in the paper):
  eligible set   quads (seeds in sorted order) with six valid pairs for which all four anchor
                 placements succeed (triangle inequality satisfied for the first three circles)
  area           grid integration, ngrid = 500, for every anchor; zero areas are retained
  Γ₄ (by anchor) 1 / mean of Q over the eligible set (zeros included); the anchor-averaged
                 area is the mean of the four Q values of each quad
  Γ̃₄            1 / mean of Q / (π r_min²) over the same set
  positive-overlap counts are reported separately and do not define the support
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


def quad_summary(data, year, c_min=5, ngrid=500, with_observed=False):
    """All quad quantities at one epoch, on one eligible set (see module docstring)."""
    D = geo.distance_matrix(data, year, c_min=c_min)
    Q, Qn, norms, goff, neg, obs = [], [], [], [], [], []
    n_six = 0
    for q, D4 in _quads(data, D):
        n_six += 1
        rad = np.array([math.sqrt(data['cum_cit'][s][year] / math.pi) for s in q])
        row, nr = [], []
        for k in range(4):
            order = [i for i in range(4) if i != k] + [k]
            r = geo.place_circles(D4[np.ix_(order, order)], 4)
            if r is None:
                break
            row.append(geo.grid_overlap(r[0], r[1], rad[order], ngrid=ngrid)); nr.append(r[2])
        if len(row) < 4:
            continue
        Q.append(row); norms.append(nr)
        Qn.append(np.array(row) / (math.pi * rad.min() ** 2))
        off, ng = gram_off_plane(D4); goff.append(off); neg.append(ng)
        if with_observed:
            obs.append(data['cum_quadcit'][q][year])
    if not Q:
        return dict(year=year, n_six_pairs=n_six, n_eligible=0)
    Q, Qn, norms = np.array(Q), np.array(Qn), np.array(norms)
    g = lambda a: float(1 / a.mean()) if a.mean() > 0 else None
    out = dict(year=year, n_six_pairs=n_six, n_eligible=len(Q),
               n_pos_by_last=[int((Q[:, k] > 0).sum()) for k in range(4)],
               n_pos_mean=int((Q.mean(1) > 0).sum()),
               n_pos_any=int((Q > 0).any(1).sum()), n_pos_all=int((Q > 0).all(1).sum()),
               frac_sign_dependent=float(((Q > 0).any(1) & (Q == 0).any(1)).mean()),
               g4_by_last=[g(Q[:, k]) for k in range(4)], g4_sym=g(Q.mean(1)),
               g4n_by_last=[g(Qn[:, k]) for k in range(4)], g4n_sym=g(Qn.mean(1)),
               norm_median=float(np.median(norms[:, 0])), norm_by_last_median=[float(np.median(norms[:, k])) for k in range(4)],
               norm_mean_median=float(np.median(norms.mean(1))),
               norm_iqr=[float(np.percentile(norms.mean(1), p)) for p in (25, 75)],
               gram_off_median=float(np.median(goff)), frac_negative_eig=float(np.mean(neg)))
    if with_observed and len(Q) > 3:
        from scipy.stats import pearsonr, spearmanr
        o = np.array(obs, float)
        out.update(pearson_by_last=[float(pearsonr(o, Q[:, k])[0]) for k in range(4)],
                   spearman_by_last=[float(spearmanr(o, Q[:, k])[0]) for k in range(4)],
                   pearson_mean_anchor=float(pearsonr(o, Q.mean(1))[0]),
                   spearman_mean_anchor=float(spearmanr(o, Q.mean(1))[0]))
    return out
