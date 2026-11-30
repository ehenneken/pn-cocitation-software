from __future__ import annotations
"""
baselines.py — Reference predictors for the tri-citation reconstruction (paper Sec. 4.5).

All use only the single and pairwise counts that the circle model also uses:
  bounds_midpoint   midpoint of the Fréchet bounds on |A∩B∩C|
  maxent            maximum-entropy (no three-way interaction) 2×2×2 table fitted to the
                    three pairwise margins by iterative proportional fitting; N is the number
                    of distinct citing papers citing at least one seed
  kirkwood          N · c_ij c_ik c_jk / (c_i c_j c_k)
  independence      c_i c_j c_k / N²
"""
import numpy as np


def frechet_bounds(ci, cj, ck, cij, cik, cjk):
    lo = max(0, cij + cik - ci, cij + cjk - cj, cik + cjk - ck)
    return lo, min(cij, cik, cjk)


def maxent(ci, cj, ck, cij, cik, cjk, N, iters=500):
    T = np.ones((2, 2, 2)) * N / 8
    m_ij = np.array([[N - ci - cj + cij, cj - cij], [ci - cij, cij]], float)
    m_ik = np.array([[N - ci - ck + cik, ck - cik], [ci - cik, cik]], float)
    m_jk = np.array([[N - cj - ck + cjk, ck - cjk], [cj - cjk, cjk]], float)
    for _ in range(iters):
        T *= (m_ij / T.sum(2))[:, :, None]
        T *= (m_ik / T.sum(1))[:, None, :]
        T *= (m_jk / T.sum(0))[None, :, :]
    return float(T[1, 1, 1])


def kirkwood(ci, cj, ck, cij, cik, cjk, N):
    return N * cij * cik * cjk / (ci * cj * ck)


def independence(ci, cj, ck, N):
    return ci * cj * ck / N ** 2
