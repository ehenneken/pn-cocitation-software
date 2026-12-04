from __future__ import annotations
"""
baselines.py — Reference predictors for the tri-citation reconstruction (paper Sec. 4.5).

Inputs: single and pairwise counts (all predictors), plus N where noted (maxent, kirkwood,
independence). The circle model and the bounds midpoint do not use N.
  bounds_midpoint   midpoint of the Fréchet bounds on |A∩B∩C|
  maxent            maximum-entropy (no three-way interaction) 2×2×2 table fitted to the
                    three pairwise margins by iterative proportional fitting (tolerance 1e-10 in
                    counts); N is the number of distinct citing papers citing at least one seed
                    (the reference population is conditional on citing a seed)
  kirkwood          N · c_ij c_ik c_jk / (c_i c_j c_k)
  independence      c_i c_j c_k / N²
"""
import numpy as np


def frechet_bounds(ci, cj, ck, cij, cik, cjk, N=None):
    """Fréchet bounds on |A∩B∩C| from singles and pairs. If the population size N is given the
    exact upper bound also includes the non-negativity of the all-zero cell,
    N - ci - cj - ck + cij + cik + cjk >= c_ijk (redundant for the PN data, kept for generality)."""
    lo = max(0, cij + cik - ci, cij + cjk - cj, cik + cjk - ck)
    hi = min(cij, cik, cjk)
    if N is not None:
        hi = min(hi, N - ci - cj - ck + cij + cik + cjk)
    return lo, hi


def maxent(ci, cj, ck, cij, cik, cjk, N, tol=1e-10, max_iter=100000, return_info=False):
    """Local maximum-entropy (no three-way interaction) 2x2x2 table fitted to the three pairwise
    margins by iterative proportional fitting, started from uniform cell counts N/8. Iteration stops
    when the largest absolute margin error (in counts) is below tol; the fitted margins are then
    checked. Cells with a zero target margin stay zero (the update multiplies by 0)."""
    T = np.ones((2, 2, 2)) * N / 8
    m_ij = np.array([[N - ci - cj + cij, cj - cij], [ci - cij, cij]], float)
    m_ik = np.array([[N - ci - ck + cik, ck - cik], [ci - cik, cik]], float)
    m_jk = np.array([[N - cj - ck + cjk, ck - cjk], [cj - cjk, cjk]], float)
    err = np.inf
    for it in range(1, max_iter + 1):
        T *= np.divide(m_ij, T.sum(2), out=np.zeros((2, 2)), where=T.sum(2) > 0)[:, :, None]
        T *= np.divide(m_ik, T.sum(1), out=np.zeros((2, 2)), where=T.sum(1) > 0)[:, None, :]
        T *= np.divide(m_jk, T.sum(0), out=np.zeros((2, 2)), where=T.sum(0) > 0)[None, :, :]
        err = max(abs(T.sum(2) - m_ij).max(), abs(T.sum(1) - m_ik).max(), abs(T.sum(0) - m_jk).max())
        if err < tol:
            break
    if return_info:
        return float(T[1, 1, 1]), dict(iterations=it, max_margin_error=float(err), converged=bool(err < tol))
    return float(T[1, 1, 1])


def kirkwood(ci, cj, ck, cij, cik, cjk, N):
    return N * cij * cik * cjk / (ci * cj * ck)


def independence(ci, cj, ck, N):
    return ci * cj * ck / N ** 2
