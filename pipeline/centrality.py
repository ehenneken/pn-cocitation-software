"""
centrality.py -- raw and size-normalized geometric centrality (second-round review).
  kappa_i       = 1 / mean_j d_ij                       (as metrics.py)
  kappa_tilde_i = 1 / mean_j [ d_ij / (r_i + r_j) ]     (invariant to a common rescaling of counts)
averaged over the valid partners j of paper i (at least three, as for kappa_i).
"""
from __future__ import annotations
import math
import numpy as np
from . import counts, geometry as geo


def trajectories(data, c_min=5, min_partners=3):
    Y = data['years']; S = sorted(data['seeds']) if 'seeds' in data else sorted(data['cum_cit'])
    raw = {s: [] for s in S}; nrm = {s: [] for s in S}
    for y in Y:
        D = geo.distance_matrix(data, y, c_min=c_min)
        for s in S:
            d, u = [], []
            for o in S:
                v = D.get((min(s, o), max(s, o))) if o != s else None
                if v is None:
                    continue
                d.append(v)
                u.append(v / (math.sqrt(data['cum_cit'][s][y] / math.pi) + math.sqrt(data['cum_cit'][o][y] / math.pi)))
            ok = len(d) >= min_partners
            raw[s].append(1 / np.mean(d) if ok else math.nan); nrm[s].append(1 / np.mean(u) if ok else math.nan)
    return dict(years=list(Y), raw=raw, norm=nrm)


if __name__ == '__main__':
    import sys, json
    seeds = [l.split()[0] for l in open(sys.argv[2]) if l.strip() and not l.startswith('#')]
    json.dump(trajectories(counts.build(sys.argv[1], seeds, 1996, 2025)), open(sys.argv[3], 'w'))
