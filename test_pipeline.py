"""Tests for the co-citation pipeline.

Usage:  python test_pipeline.py <seed_set.txt> <filtered_citations.tsv>
(1) Scale invariance: multiplying every count by 4 multiplies every distance by 2, leaves the
    normalized separations d/(r_i+r_j) unchanged and scales raw cohesion by 1/2.
(2) Regression against the published PN morphology results.
"""
import sys, math, itertools, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from pipeline import counts, geometry as geo, cohesion as C, scale

def close(a, b, tol, label):
    assert abs(a - b) <= tol, f'{label}: {a} vs {b} (tol {tol})'
    print(f'ok  {label}: {a:.4f} (expected {b})')

def main(seed_file, tsv):
    seeds = [l.split('|')[0].split()[0] for l in open(seed_file) if l.strip() and not l.startswith('#')]
    data = counts.build(tsv, seeds, 1996, 2025)
    # (1) scale invariance on the 2025 distance matrix
    big = copy.deepcopy(data)
    for s in big['cum_cit']:
        big['cum_cit'][s] = {y: 4 * v for y, v in big['cum_cit'][s].items()}
    for k in big['cum_cocit']:
        big['cum_cocit'][k] = {y: 4 * v for y, v in big['cum_cocit'][k].items()}
    D1, D4 = geo.distance_matrix(data, 2025), geo.distance_matrix(big, 2025)
    assert D1.keys() == D4.keys()
    for p in D1:
        assert abs(D4[p] / D1[p] - 2) < 1e-4, p
    for p in D1:
        u1 = D1[p] / sum(math.sqrt(data['cum_cit'][s][2025] / math.pi) for s in p)
        u4 = D4[p] / sum(math.sqrt(big['cum_cit'][s][2025] / math.pi) for s in p)
        assert abs(u1 - u4) < 1e-4
    print('ok  scale invariance: distances x2, normalized separations unchanged')
    # (2) regression
    s0 = C.start_year(data); core = sorted(C.core_set(data, s0))
    assert (s0, len(core)) == (2000, 14); print('ok  start 2000, 14 core pairs')
    r = C.analyse(data, n_boot=0)
    close(r['exp']['tau'], 6.95, 0.05, 'tau2')
    close(r['pl_free']['beta'], 0.309, 0.005, 'beta free')
    close(r['pl_fixed']['beta'], 0.403, 0.005, 'beta origin 1995 (NLS)')
    ys, raw, nrm, rsum = scale.normalized_cohesion(data, core, s0)
    close(scale.exponents(ys, nrm)['beta_origin'], 0.030, 0.01, 'normalized-cohesion exponent')
    close(math.log(rsum[-1] / rsum[0]) / math.log(raw[0] / raw[-1]), 0.92, 0.01, 'share of decline from scale growth')
    print('all tests passed')

if __name__ == '__main__':
    main(*sys.argv[1:3])
