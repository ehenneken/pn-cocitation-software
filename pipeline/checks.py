from __future__ import annotations
"""
checks.py — Numerical checks reported in the paper (Appendix B.3, Sec. 2.6, Sec. 4.5).

analytic_convergence   grid integration (500 and 2000) against the closed-form area, triples and quads
optimizer_convergence  success flag and finite objective of every Nelder-Mead run in the quad placements
placement_checks       ratio of Gamma4 over the four anchors; feasibility of the scale-only reference;
                       predicted quad overlaps above the smallest pairwise count
Run:  python -m pipeline.checks seed_set.txt filtered_citations.tsv out.json
"""
import itertools, json, math, sys
import numpy as np
from . import counts, geometry as geo, analytic, quads, cohesion as C


def _rad(data, s, y):
    return math.sqrt(data['cum_cit'][s][y] / math.pi)


def _D4(D, q):
    D4 = np.zeros((4, 4))
    for a, b in itertools.combinations(q, 2):
        D4[q.index(a), q.index(b)] = D4[q.index(b), q.index(a)] = D[(a, b)]
    return D4


def analytic_convergence(data, epochs=(2005, 2015, 2025), quad_year=2025, c_min=5):
    rows = []
    for y in epochs:
        D = geo.distance_matrix(data, y, c_min=c_min)
        for t in itertools.combinations(sorted(data['seeds']), 3):
            pr = list(itertools.combinations(t, 2))
            if any(p not in D for p in pr):
                continue
            D3 = np.array([[0, D[pr[0]], D[pr[1]]], [D[pr[0]], 0, D[pr[2]]], [D[pr[1]], D[pr[2]], 0]])
            r = geo.place_circles(D3, 3)
            if r is None:
                continue
            rs = [_rad(data, s, y) for s in t]
            rows.append((analytic.intersection_area(r[0], r[1], rs),
                         geo.grid_overlap(r[0], r[1], rs, 500), geo.grid_overlap(r[0], r[1], rs, 2000)))
    R = np.array(rows)
    D = geo.distance_matrix(data, quad_year, c_min=c_min); Q = []
    for q in itertools.combinations(sorted(data['seeds']), 4):
        if any(p not in D for p in itertools.combinations(q, 2)):
            continue
        D4 = _D4(D, q); rad = np.array([_rad(data, s, quad_year) for s in q])
        for k in range(4):
            o = [i for i in range(4) if i != k] + [k]
            r = geo.place_circles(D4[np.ix_(o, o)], 4)
            if r is not None:
                Q.append((analytic.intersection_area(r[0], r[1], rad[o]), geo.grid_overlap(r[0], r[1], rad[o], 500),
                          geo.grid_overlap(r[0], r[1], rad[o], 2000)))
    Q = np.array(Q)

    def stat(A):
        out = {}
        for nm, i in (('grid500', 1), ('grid2000', 2)):
            ab = np.abs(A[:, i] - A[:, 0]); m = A[:, 0] > 1.0
            out[nm] = dict(max_abs=float(ab.max()), max_rel_area_gt_1=float(np.max(ab[m] / A[m, 0])))
        out['grid500_vs_grid2000_max_abs'] = float(np.abs(A[:, 1] - A[:, 2]).max())
        out['n'] = len(A); out['min_area'] = float(A[:, 0].min())
        return out
    return dict(triples=stat(R), quads=stat(Q))


def optimizer_convergence(data, years=None):
    log = []; orig = geo.minimize

    def wrap(*a, **k):
        r = orig(*a, **k); log.append((bool(r.success), bool(np.isfinite(r.fun)), int(r.nit))); return r
    geo.minimize = wrap
    per = {}
    try:
        for y in (years or data['years']):
            log.clear(); S = quads.quad_summary(data, y)
            if S['n_eligible']:
                per[int(y)] = dict(calls=len(log), success=sum(l[0] for l in log), finite=sum(l[1] for l in log),
                                   max_iter=max(l[2] for l in log))
    finally:
        geo.minimize = orig
    return per


def placement_checks(data, c_min=5, check_years=(2011, 2015, 2020, 2025)):
    ratio = {}
    for y in data['years']:
        S = quads.quad_summary(data, y)
        g = [v for v in S.get('g4_by_last', []) if v]
        if S['n_eligible'] >= 3 and g:
            ratio[int(y)] = dict(n_eligible=S['n_eligible'], max_over_min=max(g) / min(g))
    s = C.start_year(data); core = sorted(C.core_set(data, s)); D0 = geo.distance_matrix(data, s, c_min=c_min)
    viol = 0; margin = 1e9
    for p in core:
        u0 = D0[p] / (_rad(data, p[0], s) + _rad(data, p[1], s))
        for y in range(s, data['years'][-1] + 1):
            lo = abs(_rad(data, p[0], y) - _rad(data, p[1], y)) / (_rad(data, p[0], y) + _rad(data, p[1], y))
            margin = min(margin, u0 - lo); viol += not (lo <= u0 <= 1)
    feas = {}
    for y in check_years:
        D = geo.distance_matrix(data, y, c_min=c_min); n = 0; exc = [0, 0, 0, 0, 0]
        for q in itertools.combinations(sorted(data['seeds']), 4):
            pr = list(itertools.combinations(q, 2))
            if any(p not in D for p in pr):
                continue
            D4 = _D4(D, q); rad = np.array([_rad(data, s_, y) for s_ in q]); row = []
            for k in range(4):
                o = [i for i in range(4) if i != k] + [k]; r = geo.place_circles(D4[np.ix_(o, o)], 4)
                if r is None:
                    break
                row.append(geo.grid_overlap(r[0], r[1], rad[o], 500))
            if len(row) < 4:
                continue
            n += 1; ub = min(data['cum_cocit'][p][y] for p in pr)
            for k in range(4):
                exc[k] += row[k] > ub + 1e-9
            exc[4] += np.mean(row) > ub + 1e-9
        feas[int(y)] = dict(eligible=n, exceed_by_anchor=[int(v) for v in exc[:4]], exceed_anchor_average=int(exc[4]))
    return dict(gamma4_placement_ratio=ratio,
                scale_only_reference=dict(start=int(s), pairs=len(core), violations=int(viol), min_margin=float(margin)),
                quad_count_upper_bound=feas)


def run(tsv, seeds, years, out=None):
    data = counts.build(tsv, seeds, years[0], years[-1])
    res = dict(analytic_convergence=analytic_convergence(data), optimizer_convergence=optimizer_convergence(data),
               placement_checks=placement_checks(data))
    if out:
        json.dump(res, open(out, 'w'), indent=1)
    return res


if __name__ == '__main__':
    seeds = [l.split('|')[0].split()[0] for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
    r = run(sys.argv[2], seeds, list(range(1996, 2026)), sys.argv[3] if len(sys.argv) > 3 else None)
    print(json.dumps(r['analytic_convergence'], indent=1)); print(r['placement_checks']['scale_only_reference'])
