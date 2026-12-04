"""
maxent_global.py -- global eight-seed maximum-entropy reconstruction of tri-citation counts (second-round review).

A distribution over the 2^n - 1 nonempty binary seed-citation vectors (the all-zero cell is structurally empty:
every counted citing paper cites at least one seed), with no interaction beyond second order, fitted by iterative
proportional fitting to all n single and n(n-1)/2 pairwise counts (every 2x2 margin). Triple counts are read off the
fitted table. Reference population N = number of distinct citing papers citing at least one seed.
"""
from __future__ import annotations
import itertools
import numpy as np
from scipy.stats import spearmanr
from . import bootstrap as B


def fit(V, tol=1e-9, max_iter=200000):
    """V: (N, n) 0/1 matrix, rows = citing papers. Returns (cell table T, bits, info)."""
    n = V.shape[1]; N = len(V)
    cell_obs = np.bincount(V @ (1 << np.arange(n)), minlength=2 ** n).astype(float)
    bits = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
    pairs = list(itertools.combinations(range(n), 2))
    masks = {(i, j, a, b): (bits[:, i] == a) & (bits[:, j] == b) for i, j in pairs for a in (0, 1) for b in (0, 1)}
    tgt = {k: cell_obs[m].sum() for k, m in masks.items()}
    T = np.ones(2 ** n); T[0] = 0; T *= N / T.sum()
    err = np.inf
    for it in range(1, max_iter + 1):
        for k, m in masks.items():
            cur = T[m].sum()
            if cur > 0:
                T[m] *= tgt[k] / cur
        if it % 25 == 0 or it == 1:
            err = max(abs(T[m].sum() - tgt[k]) for k, m in masks.items())
            if err < tol:
                break
    return T, bits, dict(iterations=it, max_margin_error=float(err), converged=bool(err < tol), N=N)


def predict_triples(T, bits, triples):
    return np.array([T[(bits[:, i] == 1) & (bits[:, j] == 1) & (bits[:, k] == 1)].sum() for i, j, k in triples])


def run(tsv_path, seeds, years):
    ss, M = B.load_papers(tsv_path, seeds, years)
    V = np.vstack([M[y] for y in years]); V = V[V.sum(1) > 0]
    T, bits, info = fit(V)
    trip = list(itertools.combinations(range(len(ss)), 3))
    obs = np.array([int((V[:, i] * V[:, j] * V[:, k]).sum()) for i, j, k in trip], float)
    pred = predict_triples(T, bits, trip)
    sse, sst = ((obs - pred) ** 2).sum(), ((obs - obs.mean()) ** 2).sum()
    slope, icpt = np.polyfit(pred, obs, 1)
    return dict(info=info, n=len(trip), pearson=float(np.corrcoef(pred, obs)[0, 1]), spearman=float(spearmanr(pred, obs)[0]),
                r2_identity=float(1 - sse / sst), rmse=float(np.sqrt(((pred - obs) ** 2).mean())),
                mae=float(np.abs(pred - obs).mean()), bias=float((pred - obs).mean()),
                calib_slope=float(slope), calib_intercept=float(icpt), observed=obs.tolist(), predicted=pred.tolist())


if __name__ == '__main__':
    import sys, json
    seeds = [l.split()[0] for l in open(sys.argv[2]) if l.strip() and not l.startswith('#')]
    r = run(sys.argv[1], seeds, list(range(1996, 2026)))
    print(json.dumps({k: v for k, v in r.items() if k not in ('observed', 'predicted')}, indent=1))
