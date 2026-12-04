from __future__ import annotations
"""
run.py — Main entry point for the co-citation pipeline.

Usage:
    python run.py <seed_set_file> <citation_tsv> [options]

Options:
    --year-start  INT    Analysis window start year (default: 1996)
    --year-end    INT    Analysis window end year   (default: 2025)
    --c-min       INT    Co-citation threshold      (default: 5)
    --t-min       FLOAT  Min triple area threshold  (default: 0.1)
    --ngrid       INT    Grid integration resolution (default: 500)
    --bootstrap        Run the year-stratified citing-document bootstrap (slow)
    --n-boot      INT    Bootstrap resamples        (default: 1000)
    --diagnostics      Scale-confound, tri-citation baseline and quad diagnostics (v3)
    --sensitivity      Run 3x3 c_min x Y0 sensitivity grid (slow)
    --out-dir     PATH   Directory for output CSV files (default: .)

Validation against the PN morphology paper:
    python run.py seed_set.txt filtered_citations_pn_v2.tsv

Expected outputs for the PN morphology set (fixed core set, start 2000, 14 pairs):
    β (free origin) = 0.31;  β (origin 1995) = 0.40 (nonlinear least squares for both)
    τ₂ = 6.95 yr (window-dependent descriptor), CI [5.65, 9.26]
    τ₃ = 15.3 yr (parametric-bootstrap CI [8.2, 27.5])
    Tri-citation r = 0.955

The --bootstrap option runs the year-stratified citing-document bootstrap (citing papers
resampled within each year with their seed vectors intact; start year and core recomputed per
resample, plus a variant with the core fixed). --diagnostics adds normalized cohesion, the
scale-only reference, fixed-support Ω₃, tri-citation baselines and quad diagnostics.
"""

import argparse
import itertools
import math
import sys
import json
import csv
from pathlib import Path
import numpy as np

# Allow running from parent directory
sys.path.insert(0, str(Path(__file__).parent.parent))
from pipeline import seed_set as ss
from pipeline import counts, geometry as geo, metrics, fitting, cohesion, scale, baselines, quads, bootstrap


def parse_args():
    p = argparse.ArgumentParser(description='Co-citation pipeline')
    p.add_argument('seed_file',   help='Seed set .txt file')
    p.add_argument('citation_tsv', help='Filtered citation TSV')
    p.add_argument('--year-start', type=int, default=1996)
    p.add_argument('--year-end',   type=int, default=2025)
    p.add_argument('--c-min',      type=int, default=5)
    p.add_argument('--t-min',      type=float, default=0.1)
    p.add_argument('--ngrid',      type=int, default=500)
    p.add_argument('--bootstrap',  action='store_true')
    p.add_argument('--n-boot',     type=int, default=1000)
    p.add_argument('--sensitivity',action='store_true')
    p.add_argument('--diagnostics',action='store_true')
    p.add_argument('--out-dir',    default='.')
    return p.parse_args()


def fmt(v, decimals=2):
    return f'{v:.{decimals}f}' if v is not None and not math.isnan(v) else 'NaN'


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load seed set ──────────────────────────────────────────────────
    print("=" * 65)
    print(ss.summary(args.seed_file))
    seeds = ss.bibcodes(args.seed_file)
    seed_meta = ss.load(args.seed_file)

    # ── 2. Build count data ───────────────────────────────────────────────
    print(f"\nLoading citation data from: {args.citation_tsv}")
    print(f"Window: {args.year_start}–{args.year_end},  c_min={args.c_min}")
    data = counts.build(args.citation_tsv, seeds,
                        year_start=args.year_start,
                        year_end=args.year_end)
    print(f"  {data['n_edges']} citation edges loaded.")
    print()
    print(counts.coverage_report(data, c_min=args.c_min))

    # ── 3. Compute metrics ────────────────────────────────────────────────
    print("\nComputing metrics (geometry engine running — may take a minute)...")
    m = metrics.compute_all(data, c_min=args.c_min,
                            t_min=args.t_min, ngrid=args.ngrid)

    # ── 4. Fit exponential decays ─────────────────────────────────────────
    coh = cohesion.analyse(data, c_min=args.c_min, n_boot=0)
    fit2 = coh['exp']
    fit3 = fitting.fit_decay(m['years'], m['omega3'])

    print("\n" + "=" * 65)
    print("RESULTS SUMMARY")
    print("=" * 65)

    print(f"\nΓ₂(t)  — pairwise cohesion, fixed core set "
          f"({coh['n_pairs']} pairs valid at start {coh['start']}; {coh['n_epochs']} epochs)")
    pf, pl = coh['pl_free'], coh['pl_fixed']
    if pf:
        print(f"  β (free origin)      = {fmt(pf['beta'], 3)}   t0 = {fmt(pf['t0'], 1)}   R² = {fmt(pf['r2'], 3)}")
    print(f"  β (origin {pl['origin']})    = {fmt(pl['beta'], 3)}   R² = {fmt(pl['r2'], 3)}")
    print(f"  τ₂ (window-dependent) = {fmt(fit2['tau'])} yr   c∞ = {fmt(fit2['c_inf'], 4)}   R² = {fmt(fit2['r2'], 3)}")
    print(f"  [Paper: β = 0.31 (free), 0.40 (origin 1995); τ₂ = 6.95 yr for the PN morphology set]")
    print(f"  (all-valid-pairs series in the CSV is for reference; fits use the fixed core set)")

    if fit3:
        print(f"\nΩ₃(t)  — triple mean-overlap attenuation  (units: 1/area)")
        print(f"  τ₃ (point estimate)  = {fmt(fit3['tau'])} yr")
        print(f"  c∞                   = {fmt(fit3['c_inf'], 4)}")
        print(f"  R²                   = {fmt(fit3['r2'], 3)}")
        print(f"  [Paper parametric-bootstrap value: τ₃ = 15.3 yr, CI [8.2, 27.5]]")
    else:
        print("\nΩ₃(t): fit failed (insufficient data)")

    # Mean normalised quad residual (structural 2D embedding limit)
    valid_res = [r for r in m['norm_resid_quad'] if not math.isnan(r)]
    if valid_res:
        print(f"\nΓ₄(t)  — quadruple cohesion (exploratory)")
        print(f"  Mean normalised LS residual = {np.mean(valid_res):.3f} "
              f"(range {min(valid_res):.3f}–{max(valid_res):.3f})")
        print(f"  [Norm over three distance residuals (RMS = norm/√3); depends on which circle is placed last — see --diagnostics]")

    # Soker & Livio (1994) centrality check
    s_l94 = '1994ApJ...421..219S'
    if s_l94 in seeds:
        final_kappa = {s: m['centrality'][s][-1] for s in seeds
                       if not math.isnan(m['centrality'][s][-1])}
        if final_kappa:
            highest = max(final_kappa, key=lambda s: final_kappa[s])
            print(f"\nGeometric centrality at {m['years'][-1]}:")
            for s in sorted(final_kappa, key=lambda s: -final_kappa[s]):
                label = next((x['notes'].split(';')[0] for x in seed_meta
                              if x['bibcode'] == s), s)
                marker = ' ← highest' if s == highest else ''
                print(f"  {s}  κ={fmt(final_kappa[s], 4)}{marker}")
            if highest == s_l94:
                print("  ✓ Soker & Livio (1994) is most central — matches paper")

    # ── 5. Parametric bootstrap for τ₃ ───────────────────────────────────
    print("\nRunning parametric bootstrap for τ₃ (n=2000)...")
    bs3 = fitting.parametric_bootstrap_tau3(m['omega3'], m['years'],
                                             n_resamples=2000)
    if bs3['n_resamples'] > 0:
        print(f"  τ₃ = {fmt(fit3['tau'] if fit3 else math.nan)} yr  "
              f"95% CI [{fmt(bs3['ci_95'][0])}, {fmt(bs3['ci_95'][1])}]")
        print(f"  [Paper: τ₃ = 15.3 yr, CI [8.2, 27.5]]")

    # ── 6. Optional: citing-document bootstrap ───────────────────────────
    boot = None
    if args.bootstrap:
        print(f"\nRunning citing-document bootstrap (n={args.n_boot}) — slow...")
        boot = {}
        for name, rc in (('recomputed_core', True), ('fixed_core', False)):
            r = bootstrap.citing_bootstrap(args.citation_tsv, seeds, data['years'], c_min=args.c_min,
                                           n_boot=args.n_boot, recompute_core=rc, origin=coh['pl_fixed']['origin'])
            boot[name] = r
            print(f"  [{name}] usable {r['usable']} of {r['n']}")
            for k in ('tau', 'beta_origin', 'beta_free', 'beta_norm', 'frac_scale'):
                print(f"    {k:12s} median {fmt(r[k][1], 3)}  95% CI [{fmt(r[k][0], 3)}, {fmt(r[k][2], 3)}]")
    else:
        print("\n(Skipping bootstrap; add --bootstrap to run)")

    # ── 6b. Optional: v3 diagnostics ─────────────────────────────────────
    diag = None
    if args.diagnostics:
        print("\nScale-confound, baseline and quad diagnostics...")
        core = sorted(cohesion.core_set(data, coh['start'], args.c_min))
        ysc, raw, nrm, rsum = scale.normalized_cohesion(data, core, coh['start'], args.c_min)
        ref = scale.scale_only_reference(data, core, coh['start'], args.c_min)
        om = scale.fixed_support_omega3(data, args.c_min, args.t_min, args.ngrid)
        diag = dict(
            years=ysc.tolist(), raw=raw.tolist(), normalized=nrm.tolist(), radius_sum=rsum.tolist(), scale_only=ref.tolist(),
            exponents_raw=scale.exponents(ysc, raw), exponents_normalized=scale.exponents(ysc, nrm),
            exponents_scale_only=scale.exponents(ysc, ref),
            decomposition=scale.decomposition(data, core, coh['start'], args.c_min),
            frac_decline_from_scale=float(math.log(rsum[-1] / rsum[0]) / math.log(raw[0] / raw[-1])),
            omega3_fixed=dict(start=om['start'], n_triples=om['n_triples'], years=om['years'].tolist(),
                              raw=om['raw'].tolist(), norm=om['norm'].tolist(),
                              exponents_raw=scale.exponents(om['years'], om['raw']),
                              exponents_norm=scale.exponents(om['years'], om['norm'])))
        print(f"  normalized cohesion: {nrm[0]:.3f} -> {nrm[-1]:.3f}; exponent (origin) = {diag['exponents_normalized']['beta_origin']:.3f}")
        print(f"  share of raw log-decline carried by radius growth: {diag['frac_decline_from_scale']:.2f}")
        print(f"  fixed-support Ω₃: {om['n_triples']} triples from {om['start']}; raw exponent (origin) = {diag['omega3_fixed']['exponents_raw']['beta_origin']:.3f}")
        # tri-citation reconstruction at the last epoch vs baselines
        Y = data['years'][-1]
        Dl = geo.distance_matrix(data, Y, c_min=args.c_min)
        N = sum(data['n_citing_papers'].values())
        cc = lambda a, b: data['cum_cocit'][(min(a, b), max(a, b))][Y]
        rows = []
        for t in itertools.combinations(sorted(seeds), 3):
            i, j, k = t
            pr = [(min(a, b), max(a, b)) for a, b in itertools.combinations(t, 2)]
            if any(p not in Dl for p in pr):
                continue
            dij, dik, djk = (Dl[p] for p in pr)
            if dij + dik < djk or dij + djk < dik or dik + djk < dij:
                continue
            c = [data['cum_cit'][s][Y] for s in t]
            args6 = (*c, cc(i, j), cc(i, k), cc(j, k))
            lo, hi = baselines.frechet_bounds(*args6, N)
            me, info = baselines.maxent(*args6, N, return_info=True)
            rows.append(dict(triple=t, observed=data['cum_tricit'][t][Y],
                             circle=geo.triple_overlap(dij, dik, djk, *[math.sqrt(x / math.pi) for x in c], ngrid=args.ngrid),
                             bounds_mid=(lo + hi) / 2, maxent=me, lo=lo, hi=hi, ipf_err=info['max_margin_error'], ipf_conv=info['converged'],
                             kirkwood=baselines.kirkwood(*args6, N), independence=baselines.independence(*c, N)))
        obs = np.array([r['observed'] for r in rows], float)
        tri = {}
        for name in ('circle', 'bounds_mid', 'maxent', 'kirkwood', 'independence'):
            p = np.array([r[name] for r in rows], float)
            tri[name] = dict(pearson=float(np.corrcoef(obs, p)[0, 1]),
                             r2_identity=float(1 - ((obs - p) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()),
                             rmse=float(np.sqrt(((obs - p) ** 2).mean())), mae=float(np.abs(obs - p).mean()))
            tri[name]['bias'] = float((p - obs).mean())                      # prediction minus observed
            tri[name]['n'] = len(rows)
            lo_a = np.array([r['lo'] for r in rows], float); hi_a = np.array([r['hi'] for r in rows], float)
            tri[name]['n_outside_bounds'] = int(((p < lo_a - 1e-6) | (p > hi_a + 1e-6)).sum())
            a, b0 = np.polyfit(p, obs, 1); tri[name]['calib_slope_obs_on_pred'] = float(a); tri[name]['calib_intercept'] = float(b0)
            print(f"  tri-citation {name:12s} r={tri[name]['pearson']:.3f}  R2(y=x)={tri[name]['r2_identity']:.3f}  RMSE={tri[name]['rmse']:.2f}")
        diag['tricitation'] = dict(year=Y, n=len(rows), N=N, metrics=tri, rows=rows,
                                   observed_outside_bounds=int(((obs < np.array([r['lo'] for r in rows])) | (obs > np.array([r['hi'] for r in rows]))).sum()),
                                   ipf_max_margin_error=float(max(r['ipf_err'] for r in rows)), ipf_all_converged=bool(all(r['ipf_conv'] for r in rows)))
        diag['quads'] = [quads.quad_summary(data, y, args.c_min, args.ngrid, with_observed=(y == Y)) for y in data['years']]
        qd = diag['quads'][-1]
        diag['quad_prediction'] = {k: qd[k] for k in qd if k.startswith(('pearson', 'spearman'))}
        diag['quad_residual_last_epoch'] = dict(n_quads=qd['n_eligible'], norm_median=qd['norm_mean_median'],
                                                norm_iqr=qd['norm_iqr'], rms_median=qd['norm_mean_median'] / math.sqrt(3),
                                                gram_off_plane_median=qd['gram_off_median'],
                                                frac_negative_gram_eigenvalue=qd['frac_negative_eig'])
        print(f"  quads at {Y}: residual norm median {qd['norm_mean_median']:.2f} (RMS {qd['norm_mean_median']/math.sqrt(3):.2f}); positive overlap by anchor {qd['n_pos_by_last']} of {qd['n_eligible']}")

    # ── 7. Optional: sensitivity grid ────────────────────────────────────
    if args.sensitivity:
        print("\nRunning 3×3 sensitivity grid (c_min × Y₀) — slow...")
        grid = fitting.sensitivity_grid(
            args.citation_tsv, seeds,
            c_min_values=[3, 5, 10],
            year_starts=[1996, 1998, 2000],
            year_end=args.year_end,
            ngrid=args.ngrid, t_min=args.t_min)
        print(f"\n  {'c_min':>6}  {'Y₀':>6}  {'τ₂':>8}  {'τ₃':>8}")
        print("  " + "-" * 35)
        for (c, y0), res in sorted(grid.items()):
            print(f"  {c:>6}  {y0:>6}  {fmt(res['tau2']):>8}  {fmt(res['tau3']):>8}")
        print(f"  [Paper: τ₂ range 4.0–8.9 yr]")

    # ── 8. Save outputs ───────────────────────────────────────────────────
    specialty = Path(args.seed_file).stem.replace('seed_set_', '').replace('seed_set', 'output')

    # Cohesion time series
    rows = []
    for idx, yr in enumerate(m['years']):
        row = {'year': yr,
               'gamma2': m['gamma2'][idx],
               'omega3': m['omega3'][idx],
               'gamma4': m['gamma4'][idx],
               'n_valid_pairs': m['n_valid_pairs'][idx],
               'n_valid_triples': m['n_valid_triples'][idx],
               'n_valid_quads': m['n_valid_quads'][idx],
               'norm_resid_quad': m['norm_resid_quad'][idx]}
        rows.append(row)
    out_ts = out_dir / f'{specialty}_cohesion_timeseries.csv'
    with open(out_ts, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)

    # Centrality time series
    rows_c = []
    for idx, yr in enumerate(m['years']):
        row = {'year': yr}
        for s in seeds:
            row[s] = m['centrality'][s][idx]
        row['n_valid_pairs_total'] = m['n_valid_pairs'][idx]
        rows_c.append(row)
    out_c = out_dir / f'{specialty}_centrality.csv'
    with open(out_c, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows_c[0].keys())
        writer.writeheader(); writer.writerows(rows_c)

    # Fit parameters
    fit_summary = {
        'seed_file': args.seed_file,
        'citation_tsv': args.citation_tsv,
        'year_start': args.year_start,
        'year_end': args.year_end,
        'c_min': args.c_min,
        't_min': args.t_min,
        'ngrid': args.ngrid,
        'cohesion': {k: v for k, v in coh.items() if k not in ('years', 'gamma2')},
        'cohesion_series': {'years': coh['years'], 'gamma2': coh['gamma2']},
        'omega3_fit': fit3,
        'bootstrap': boot,
        'diagnostics': diag,
        'tau3_bootstrap': {
            'ci_95': bs3['ci_95'],
            'n_resamples': bs3['n_resamples']
        },
    }
    out_fit = out_dir / f'{specialty}_fit_parameters.json'
    with open(out_fit, 'w') as f:
        json.dump(fit_summary, f, indent=2)

    print(f"\nOutputs written to {out_dir}/")
    print(f"  {out_ts.name}")
    print(f"  {out_c.name}")
    print(f"  {out_fit.name}")
    print("=" * 65)


if __name__ == '__main__':
    main()
