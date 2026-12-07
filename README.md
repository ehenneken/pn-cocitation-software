# Co-citation geometry pipeline

Code for *The Planetary Nebulae Morphology Literature: Temporal Co-citation Geometry, Higher-Order Structure* (E. A. Henneken). It computes the Small (1974) circle model at annual epochs from a set of seed
papers, extends it to tri- and quad-citation, and fits the decay of cohesion. Data: see the companion Zenodo data deposit.
Paper section numbers below refer to the manuscript.

## What it does

1. **Filter** the ADS bulk citation file to edges whose cited paper is a seed paper (`filter_citations.py`).
2. **Count** annual and cumulative citations, co-citations, tri- and quad-citations in one pass over citing papers
   (`counts.py`, Algorithm A).
3. **Geometry** (`geometry.py`): circle radii r = sqrt(C/pi); pairwise distance from the lens-area equation by Brent's
   method; triple overlap by grid integration; quad placement by exact triangulation of circles 1-3 and least-squares
   trilateration of the fourth.
4. **Metrics** (`metrics.py`): geometric centrality, pairwise cohesion over all valid pairs, triple attenuation
   Omega3 = 1/mean(T_ijk), quad cohesion Gamma4 and the normalized placement residual.
5. **Cohesion fits** (`cohesion.py`, Sections 2.8-2.9): pairwise cohesion Gamma2 on a **fixed core set of pairs**, an
   exponential fit (tau2) and power-law fits (beta, free and fixed origin), all by nonlinear least squares.
   **Scale diagnostics** (`scale.py`): normalized cohesion, scale-only reference, fixed-support Omega3.
   **Baselines** (`baselines.py`): Frechet-bounds, maximum-entropy, Kirkwood and independence predictors for tri-citation.
   **Bootstrap** (`bootstrap.py`): year-stratified citing-document bootstrap. **Quads** (`quads.py`): placement-order
   dependence, Gram-matrix planarity test, residual norm and RMS.
6. **Other fits** (`fitting.py`): exponential fit for Omega3 (all valid epochs), approximate residual-resampling bootstrap for tau3 (the function name `parametric_bootstrap_tau3` is kept for compatibility; it resamples residuals of the fitted curve and is conditional on it), and the
   3x3 c_min x start-year sensitivity grid.

`run.py` runs steps 2-6 and writes the results.

## Install

Python >= 3.8, `numpy>=1.21`, `scipy>=1.7`:

    pip install -r pipeline/requirements.txt

## Usage

Filter the bulk file once (the June 2026 snapshot has about 365 million rows; one streaming pass, roughly 5-15 minutes).
Skip this step if you use the filtered edge file from the data deposit:

    python pipeline/filter_citations.py seed_set_pn_morphology.txt <ads_bulk_citations> --out filtered_citations_pn_v2.tsv

Run the analysis:

    python pipeline/run.py seed_set_pn_morphology.txt filtered_citations_pn_v2.tsv --out-dir out --bootstrap --diagnostics

| Option | Default | Meaning |
|---|---|---|
| `--year-start`, `--year-end` | 1996, 2025 | Analysis window (citing years) |
| `--c-min` | 5 | Minimum co-citation count for a valid pair |
| `--t-min` | 0.1 | Minimum predicted triple area |
| `--ngrid` | 500 | Grid resolution for overlap integration |
| `--bootstrap` | off | Year-stratified citing-document bootstrap (core recomputed, and core fixed) |
| `--diagnostics` | off | Scale-free cohesion, fixed-support Omega3, tri-citation baselines, quad diagnostics |
| `--n-boot` | 1000 | Bootstrap resamples |
| `--sensitivity` | off | 3x3 sensitivity grid (slow) |
| `--out-dir` | `.` | Output directory |

### Inputs

* **Seed set file:** one seed per line, `bibcode | sub-theme | notes`; `#` comments and blank lines are ignored.
* **Filtered edge file:** tab-separated with header `citing_bibcode  cited_bibcode  year`. The filter keeps rows whose cited
  paper is a seed and whose citing year (characters 0-3 of the bibcode) is within the window. It does not restrict the
  type of the citing record (refereed articles, proceedings, theses and preprints are all kept).

### Outputs (in `--out-dir`)

Files are prefixed with the specialty name taken from the seed file name (`seed_set_pn_morphology.txt` gives `pn_morphology_`).

* `<specialty>_cohesion_timeseries.csv`: per year, Gamma2 (all valid pairs), Omega3, Gamma4, numbers of valid pairs, triples
  and quads, and the mean normalized quad residual. Column names correspond to `table05_fig12a_cohesion_hierarchy.csv` (a file name carried over from the data deposit; the number is not the manuscript figure number) in the
  data deposit.
* `<specialty>_centrality.csv`: geometric centrality kappa_i(t) for each seed paper.
* `<specialty>_fit_parameters.json`: fixed-core Gamma2 fits (exponential and power law, bootstrap CIs, usable-resample
  count), Omega3 fit, tau3 bootstrap, and the run settings.

## The fixed core set (important)

The mean distance over all pairs valid at each epoch changes composition as pairs cross the threshold, which mixes a
change in membership with a change in distance. `cohesion.py` therefore fixes the pair set:

* start year s = first epoch with at least floor(max valid pairs / 2) valid pairs (half-coverage rule; 2000 with 14 of 28
  pairs for the PN set);
* core set S = pairs valid at s (they stay valid, since cumulative counts do not decrease);
* Gamma2(t) = 1 / mean over S of d_ij(t), for t >= s.

tau2 depends on the start year and is a window-dependent descriptor; the power-law exponent beta is the headline.
beta also depends on the assumed time origin, so both the free-origin value and the value at origin 1995 are reported.
The headline bootstrap (`bootstrap.py`) resamples citing papers within each calendar year. `cohesion.py` also contains the legacy year-block bootstrap, in which whole years are resampled and re-sorted before the cumulative sums; it is retained for comparison and is not the headline method. Resamples in which a core pair falls below
`c_min` cannot be fitted and are counted as unusable, so the confidence intervals are conditional on the usable resamples.
The triple geometry (`geometry.py`) does not use the core set.

## Expected results (PN morphology seed set, `seed_set_pn_morphology.txt`)

| Quantity | Value |
|---|---|
| Core set | start 2000, 14 pairs, 26 epochs |
| beta (free origin) | 0.309, 95% CI [0.26, 0.33]; t0 = 1997.4, R2 = 0.998 |
| beta (origin 1995, nonlinear least squares) | 0.403, 95% CI [0.38, 0.45] |
| tau2 | 6.95 yr, 95% CI [5.5, 8.0] (citing-document bootstrap, 1000 usable resamples, start year and core recomputed) |
| Share of endpoint log-decline of Gamma2 associated with mean radius growth | 0.92 (exact decomposition; scale-only reference 0.94) |
| Normalized cohesion | change -5.2%, 95% CI -9.7 to -0.9%; exponent 0.030, CI [0.002, 0.054] |
| tau3 | 15.3 yr, approximate residual-resampling CI about [8.3, 27.8] |
| Tri-citation reconstruction (56 triples, 2025) | circle model r = 0.955, RMSE 4.2; local max-ent RMSE 10.5; global eight-seed max-ent r = 0.957, RMSE 3.5 |
| Quads (2025) | 70 eligible; positive overlap by last-placed circle 54/48/53/44; residual norm 0.39 (RMS 0.22) |
| Conditional bootstrap (1996-2000 held fixed) | tau2 [6.5, 7.4], beta_free [0.29, 0.33], normalized change -7.0 to -3.3% |

The bootstraps are seeded (42), so repeated runs give identical intervals. `results/` holds the JSON outputs behind the
paper's numbers.

## Module map

| File | Role |
|---|---|
| `run.py` | Entry point (`--diagnostics`, `--bootstrap`) |
| `filter_citations.py` | Bulk file to filtered edge file |
| `seed_set.py` | Seed file parser |
| `counts.py` | Annual and cumulative citation, co-citation, tri- and quad-citation counts |
| `geometry.py` | Lens area, pairwise distance, circle placement (reflected starts, triangle check), grid overlap |
| `analytic.py` | Closed-form lens and n-circle intersection areas (Green's theorem); cross-check of the grid integration (Appendix B) |
| `metrics.py` | Centrality, Gamma2 (all valid pairs), Omega3, Gamma4, residuals |
| `cohesion.py` | Fixed-core Gamma2, exponential and power-law fits (legacy year-block bootstrap kept for comparison only) |
| `scale.py` | Scale-free cohesion, scale-only reference, exact log-decomposition |
| `bootstrap.py` | Year-stratified citing-document bootstrap |
| `bootstrap_conditional.py` | Bootstrap conditional on the initial state (1996-2000 held fixed) |
| `baselines.py` | Fréchet bounds, local max-ent (IPF), Kirkwood, independence |
| `maxent_global.py` | Global eight-seed max-ent model (IPF on the 2^8 table, all single and pairwise counts) |
| `centrality.py` | Raw and size-normalized geometric centrality |
| `quads.py` | Quad placement diagnostics: eligible set, all four anchors, Gram eigenvalues |
| `checks.py` | Appendix B.3 convergence of the grid integral against `analytic.py`, optimizer convergence flags, Gamma4 placement ratio, scale-only feasibility, quad upper-bound check (`python -m pipeline.checks`) |
| `fitting.py` | Omega3 fit, tau3 residual bootstrap, sensitivity grid |

## Known limitations

* Gamma4 and the quad residual are exploratory. The six pairwise distances of four circles generally cannot be embedded in the plane (a planar four-point configuration has five degrees of freedom); the
  placement depends on which circle is placed last.
* tau3 is sensitive to `c_min` (roughly 4 to more than 50 yr over the 3x3 grid).
* Bootstrap intervals describe a hypothetical citing process given the eight seeds, not measurement error in the
  citation snapshot and not the choice of seeds.
* Seed papers with only a few valid pairs in the early years give a small core set; compare tau2 across fields only at
  equal window lengths, and compare beta.

## Citation and licence

Cite the paper and the Zenodo code deposit. See `LICENSE`.

## Tests

    python test_pipeline.py seed_set_pn_morphology.txt filtered_citations_pn_v2.tsv

Checks the analytic intersection area for degenerate configurations, scale invariance (counts x4 -> distances x2, normalized separations unchanged), the published PN numbers, the exact
log-decomposition, the 2025 quad counts, the global max-ent comparator, centrality invariance and the conditional bootstrap.

## Changes

v2.0.2: `analytic.py` now handles degenerate configurations (disjoint and externally tangent discs give area 0; a disc containing another, internal tangency and coincident discs are reduced before the arcs are summed), with unit tests; `checks.py` added; README descriptions aligned with the final manuscript.

v2.0.1: exact endpoint log-decomposition; one quad convention (sorted seeds, eligible set, all four anchors, grid 500, zeros
retained, reflected starts, triangle check); baseline convergence checks and bias/calibration; global max-ent, normalized
centrality and conditional bootstrap modules; analytic area cross-check; `results/`.
v2.0.0: nonlinear least squares for all power laws; citing-document bootstrap; scale-free diagnostics; baselines.
