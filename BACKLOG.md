# Backlog

Legend: `[ ]` todo · `[x]` done · `[!]` blocked (reason) · `[?]` waiting for maintainer ·
`[-]` dropped (reason). Sizes: **S** < 1 h of focused work, **M** one session,
**L** must be split before starting (split it into M tasks first — that *is* the task).

Rules: work milestone by milestone, first unblocked `[ ]` task first. See `CLAUDE.md`.

---

## M0 — Foundations (done by the maintainer at project setup)

- [x] **M0.1** Packaging (`pyproject.toml`, src layout, `py.typed`), CI, `scripts/check.sh`.
- [x] **M0.2** `_validation.py` helpers: `as_returns_array`, `as_returns_matrix`, `check_seed`.
- [x] **M0.3** `stats/sharpe.py`: `sharpe_ratio`, `annualize_sharpe`, `probabilistic_sharpe_ratio` + tests.
- [x] **M0.4** `data/synthetic.py`: `gaussian_returns`, `noise_strategies` + tests.

## M1 — Sharpe ratio statistics

- [x] **M1.1** `sharpe_std_error(returns)` — METHODS §3. size: S. deps: M0.3.
  Accept: Gaussian closed form test; Monte Carlo test that the empirical std of SR̂ over
  2 000 Gaussian samples matches within 10 %; refactor PSR to use it (no behavior change).
- [x] **M1.2** `minimum_track_record_length(returns, sr_benchmark=0.0, alpha=0.05)` — METHODS §5.
  size: S. deps: M1.1. Accept: consistency test — PSR computed at T = MinTRL equals 1 − α
  (to 1e-9, using the same moments); decision for SR̂ ≤ SR* recorded in DECISIONS.md.
- [x] **M1.3** `annualize_sharpe_lo(returns, periods_per_year, max_lag=None)` — METHODS §2.
  size: M. deps: M0.3. Accept: equals `sqrt(q)·SR` on white noise in expectation
  (closed-form test with ρ_k = 0 injected via a helper `_eta(q, rho)`); AR(1) with ρ > 0
  gives a smaller annualized SR than IID; reproduce Lo (2002) Table/example if available.
- [x] **M1.8** `sharpe_ratio`: robust zero-volatility check. size: S. deps: M0.3.
  `np.std` of a constant series such as `[0.01] * 20` is ~1.8e-18, not 0, so `sharpe_ratio`
  returns ~5.6e15 instead of raising (found during M1.3). Accept: treat
  `std <= eps * max(|mean|, tiny)` (tolerance justified in a comment) as zero volatility;
  test on `[0.01] * 20` and other non-representable constants for every public function that
  calls `sharpe_ratio`; no change on regular data.
- [x] **M1.4** `data/synthetic.py`: add `student_t_returns`, `ar1_returns`,
  `skewed_returns` (e.g. via a mixture) with target mean/vol. size: S. deps: M0.4.
  Accept: sample moments within tolerance on large samples; seeds reproducible.
- [x] **M1.5** `stats/deflated.py`: `expected_max_sharpe(n_trials, sr_variance)` — METHODS §6.
  size: S. deps: M0.3. Accept: Monte Carlo — mean of max of N standard normals within 2 %
  of formula for N ∈ {10, 100, 1000}; N = 1 handled explicitly (return 0, documented).
  (Done with per-N tolerances: the formula itself is +2.3 % off at N = 10, see D7.)
- [x] **M1.6** `deflated_sharpe_ratio(returns, n_trials, sr_variance)` and a convenience
  `deflated_sharpe_ratio_from_trials(trial_returns: (T, N) matrix)` that selects the best
  column. METHODS §7. size: M. deps: M1.5, M1.1. Accept: reproduces the numerical example
  in Bailey & López de Prado (2014) if available (else document the hand-computed example);
  calibration test on noise strategies (P(DSR > 0.95) ≈ 5 %, tolerance justified).
  (Done; the ≈ 5 % calibration only holds for N = 1 — for N ≥ 10 the DSR is conservative,
  see D8.)
- [x] **M1.7** Top-level API review for M1: `__all__`, docstrings examples run as doctests
  (`pytest --doctest-modules src`), README "Quickstart" updated with PSR/DSR. size: S.
  deps: M1.1–M1.6.

## M2 — Multiple testing

- [x] **M2.1** `stats/multiple_testing.py`: `adjust_pvalues(pvalues, method)` with
  `"bonferroni" | "holm" | "bh" | "bhy"`. METHODS §9. size: M. deps: M0.
  Accept: matches `scipy.stats.false_discovery_control` for bh/by; hand-computed Holm and
  Bonferroni; monotonicity property tests with hypothesis; output clipped to [0, 1].
  (Done; property tests use 200 seeded random p-value vectors because hypothesis is not
  installable in the agent sandbox — M6.3 covers the hypothesis pass.)
- [x] **M2.2** `sharpe_to_tstat`, `tstat_to_pvalue`, and `haircut_sharpe(sr_annual, years,
  n_tests, method)` returning a dataclass with adjusted SR and haircut. size: M. deps: M2.1.
  Accept: reproduce at least one worked example from Harvey & Liu (2015) to stated precision
  or document the deviation; haircut increases with n_tests (property test).
  (Done; optional `other_pvalues`; without them a conservative upper bound replaces the
  paper's HLZ simulation — D9, Q1.)

## M3 — Leakage-free cross-validation

- [x] **M3.1** `cv/purged.py`: `PurgedKFold(n_splits, t1=None, embargo=0.0)`.
  METHODS §10. size: M. deps: M0. Accept: no train index overlaps any test label span
  (property test over random spans); embargo removes exactly ceil(embargo·T) following
  obs; with `t1=None, embargo=0` equals contiguous `KFold(shuffle=False)` splits;
  works with DatetimeIndex and RangeIndex; sklearn `cross_val_score` integration test
  (skipped cleanly if scikit-learn missing via `pytest.importorskip` — allowed).
  (Done; `split(x, ...)` uses a lowercase `x` — D10; purging helper already private,
  `_purged_train_indices`, ready for M3.2/M3.3.)
- [x] **M3.2** `cv/walk_forward.py`: `WalkForwardSplit(n_splits, train_size=None,
  test_size=None, gap=0, expanding=True, t1=None)`. METHODS §12. size: M. deps: M3.1.
  Accept: matches `TimeSeriesSplit` when expanding with gap; rolling mode keeps a fixed
  train size; purging by t1 reuses the helper from M3.1 (extract `_purge` into a shared
  private function).
  (Done; shared helpers in `cv/_purging.py`; `train_size` only with `expanding=False` — D11.)
- [x] **M3.3** `cv/combinatorial.py`: `CombinatorialPurgedCV(n_groups, n_test_groups,
  t1=None, embargo=0.0)` with `split` and `get_n_splits`. METHODS §11. size: M. deps: M3.1.
  Accept: C(N, k) splits; every group appears in test exactly C(N−1, k−1) times; purging
  invariants hold.
  (Done; purging/embargo per test group, `k = 1` equals `PurgedKFold` — D12.)
- [x] **M3.4** CPCV path reconstruction: `paths()` / `assemble_paths(predictions)` that
  stitches out-of-sample predictions into φ full-length paths. size: M. deps: M3.3.
  Accept: φ = C(N−1, k−1) paths, each covering every observation exactly once.
  (Done; methods of `CombinatorialPurgedCV` plus `get_n_paths()`, output `(T, φ)` — D13.)
- [x] **M3.5** Leakage demonstration test (statistical): on synthetic data with
  overlapping labels (forward-looking rolling target on an AR process with no true
  predictability), a model's accuracy under plain shuffled KFold is inflated while
  PurgedKFold gives ≈ chance. Uses scikit-learn (optional extra). size: M. deps: M3.1, M1.4.
  (Done; `tests/cv/test_leakage.py`, 1-NN on persistent AR(1) features, also checks CPCV.)

## M4 — Backtest overfitting

- [x] **M4.1** `overfitting/pbo.py`: `probability_of_backtest_overfitting(perf_matrix,
  n_blocks=16, metric="sharpe")` returning `PBOResult` (pbo, logits, is/oos perf of the
  selected strategy, prob_loss). METHODS §8. size: M. deps: M0.
  Accept: noise ⇒ PBO in [0.35, 0.65] for a fixed seed; strong single edge ⇒ PBO < 0.05;
  number of combinations = C(S, S/2); invalid S (odd, > T) raises.
  (Done; `metric` also accepts `"mean"`; ties: first IS best, average OOS rank — D14.)
- [x] **M4.2** Performance degradation: `degradation_regression(result)` → slope, intercept,
  R² of OOS vs IS performance of the selected strategies (Bailey et al. 2017, §
  "performance degradation"). size: S. deps: M4.1.
  (Done; returns `DegradationResult`; constant IS/OOS series raise — D15.)
- [x] **M4.3** Allow a custom metric callable in PBO (`metric: str | Callable[[ndarray],
  ndarray]`), vectorized over columns. size: S. deps: M4.1.
  (Done; receives a copy of the block in time order, output shape/finiteness checked — D16.)
- [x] **M4.4** Performance: PBO on a 2 000 × 200 matrix with S = 16 runs in < 5 s on CI
  (vectorize; precompute block statistics where the metric allows). Add a
  `@pytest.mark.slow`-free timing-insensitive test (assert result equality vs a naive
  reference implementation on a small matrix instead of timing). size: M. deps: M4.1.
  (Done; per-block statistics + parallel variance decomposition, chunked — D17.)

## M5 — Minimal backtester and experiments

- [x] **M5.1** `backtest/vectorized.py`: `backtest(positions, asset_returns,
  cost_bps=0.0)` → dataclass with gross/net returns, turnover. Positions are applied with a
  one-period lag (document it). size: M. deps: M0.
  Accept: hand-computed small example; zero positions ⇒ zero returns; costs proportional
  to turnover; no look-ahead property test (shuffling future returns doesn't change past
  P&L).
  (Done; named `vectorized_backtest` to avoid shadowing the sub-package, costs charged in
  the trade period, `w[−1] = 0` — D18.)
- [x] **M5.2** `data/synthetic.py`: `random_signal_strategies(asset_returns, n_strategies,
  seed)` — e.g. moving-average crossovers with random windows — returning a (T, N) matrix
  of strategy returns. size: S. deps: M5.1.
  (Done; long/short MA crossovers, window pairs without replacement — D19.)
- [x] **M5.3** Experiment `experiments/mining_noise.py`: generate pure-noise markets, search
  over N ∈ {1, 10, 100, 1000} strategies, report best in-sample Sharpe vs. DSR vs. PBO, and
  out-of-sample Sharpe. Writes `experiments/results/mining_noise.md` and two PNG figures.
  Runs < 2 min on CPU. size: M. deps: M1.6, M4.1, M5.2. Uses matplotlib (plot extra).
  (Done; 50 markets, nested search spaces, PBO on the IS block, ≈ 90 s; tested from
  `tests/experiments/` — D20.)
- [x] **M5.4** Experiment `experiments/dsr_calibration.py`: Monte Carlo study of PSR/DSR
  calibration under Gaussian vs. fat-tailed vs. autocorrelated returns (false positive
  rate at 5 % level). Results table in markdown. size: M. deps: M1.6, M1.4.
  (Done; 4 null models × T ∈ {250, 1000}, PSR and DSR (N = 10, 100), Wilson intervals,
  closed-form PSR size under AR(1) — D21.)
- [x] **M5.5** Experiment `experiments/cv_leakage.py`: CV estimate bias of KFold vs.
  PurgedKFold vs. CPCV vs. walk-forward on synthetic overlapping-label data. size: M.
  deps: M3.4, M3.5.
  (Done; 6 CV schemes × H ∈ {1, 5, 20}, 100 replications, 1-NN — D22.)
- [x] **M5.6** README: "Why quantskeptic" section with the mining-noise figure, quickstart
  for each module, link to experiments. size: S. deps: M5.3.
  (Done; "Why quantskeptic" with the mining-noise figure, CV and PBO/backtest quickstarts,
  experiments table; every code block executed and its output pasted.)

## M6 — Documentation and release readiness

- [x] **R2026-49.1** PBO tie handling on rounded data. size: M. deps: M4.4.
  The tie rule of D14 (first IS best, average OOS rank) only sees bit-identical floats:
  on returns rounded to 0.001 (160 × 6, S = 8), built-in `"mean"` and the equivalent
  callable disagree in 41 of 200 matrices, and both differ from an exact integer reference.
  Accept: decide (DECISIONS) between documenting the limitation and a relative tolerance in
  the argmax and ranking; test on grid-valued data against an exact reference; built-in and
  callable metrics give the same PBO on that data.
  (Done; relative tie tolerance 1e-9 · max|score| per set, D23; exact integer reference test
  for mean and Sharpe, 0 mismatches.)
- [x] **R2026-49.2** Bias-corrected vs plug-in moments in the Sharpe SE, PSR and MinTRL.
  size: M. deps: M1.2. `_sharpe_moments` uses `bias=False` skewness/kurtosis, a choice
  recorded nowhere; the corrected kurtosis can fall below `1 + skew²`, which is the only way
  the "non-positive variance term" error fires (0.4 % of samples at T = 4, 0.8 % of t(3)
  samples at T = 6; impossible with plug-in moments). Accept: Monte Carlo comparison of SE
  accuracy and PSR size at small T for both estimators; decision in DECISIONS and METHODS
  §3; if switching, hard-coded test values updated with a written justification.
  (Done; kept bias-corrected moments — PSR size closer to nominal in all 30 Monte Carlo
  cells — D24, METHODS §3, docstrings, clearer error; no numerical change.)
- [x] **R2026-49.3** Experiment smoke runs must not overwrite published results. size: S.
  deps: M5.5. `--quick` in the three `experiments/*.py` writes to `experiments/results/`,
  whose `.md` and `.png` files are committed. Accept: `--quick` writes to a temporary
  directory unless `--out-dir` is given; test that a quick run leaves `experiments/results/`
  untouched.
  (Done; `_output_dir` in the three scripts, `--out-dir` default `None`; one test per script.)
- [x] **R2026-49.4** Independent check of the minimum track record length. size: S.
  deps: M1.2. Every MinTRL test goes through the module's own PSR. Accept: Monte Carlo
  test with known population moments (e.g. skewed or t returns, true SR > SR*): at
  T = MinTRL computed from those moments, the share of samples with `SR̂ ≤ SR*` is ≈ α
  (tolerance justified by the Monte Carlo SE), i.e. SR* lies z_α standard errors below SR.
  (Done; two skewed Gamma cases: long-sample estimate vs population MinTRL, std of SR̂ at
  T = ⌈MinTRL⌉ vs the moment SE, tail share vs α; a flipped-skew mutation fails the test.)
- [x] **M6.1** `examples/`: one short runnable script per module (`examples/deflated_sharpe.py`,
  `examples/purged_cv_sklearn.py`, `examples/pbo.py`). Each < 80 lines, no network. size: M.
  deps: M5.
  (Done; 47–58 lines each, PSR/DSR/haircut/MinTRL, CV + CPCV paths, backtester + PBO on a
  noise vs momentum market; smoke-tested from `tests/examples/`.)
- [-] **M6.2** `docs/report/report.md`: technical report (≈ 6–10 pages in markdown):
  problem, methods (with equations), the three Monte Carlo studies, limitations,
  references. size: L (split into: outline + methods; experiments section; discussion).
  deps: M5.3–M5.5. (Split into M6.2a–M6.2c below, 2026-12-05.)
- [x] **M6.2a** Report outline, introduction (the problem) and methods section with the
  equations of METHODS §1–§13, each with its reference; placeholders for later sections.
  size: M. deps: M5.3–M5.5. Accept: every equation matches METHODS.md symbol by symbol
  (units, `T − 1`, non-excess kurtosis); every method cites its paper.
  (Done; `docs/report/report.md` §1–§2, sections 3–5 are placeholders.)
- [x] **M6.2b** Report section "Monte Carlo validation": the three experiments (setup,
  table, figure, interpretation), numbers copied from `experiments/results/*.md`.
  size: M. deps: M6.2a.
  (Done; tables cross-checked by script against the three result files.)
- [x] **M6.2c** Report sections "Limitations and discussion", "Conclusion", reference
  list; final read-through for consistency and length (6–10 pages). size: M. deps: M6.2b.
  (Done; ≈ 3 800 words, 15 references, linked from the README.)
- [x] **M6.3** Hypothesis-based fuzzing pass on all public functions for input validation
  (NaN, inf, empty, wrong shapes). size: M. deps: M1–M4.
  (Blocked 2026-12-07 for lack of `hypothesis`; unblocked 2026-12-09, when the session could
  install the dev extras. Done: `tests/test_fuzz.py`, 24 derandomized property tests; 9
  defects fixed, each with a deterministic regression test — D26.)
- [x] **M6.5** `check_seed` rejects booleans. size: S. deps: none. Found in retro 2026-W49:
  `bool` is an `int` subclass, so `seed=True` silently meant `seed=1` in every synthetic
  generator. Accept: `True`/`False` raise `ValueError` in `check_seed` and the generators;
  numpy integers still accepted; tests fail on the old code.
  (Done; same rule as `check_finite_float`.)
- [x] **M6.3a** Deterministic input-validation sweep of the public API (split from M6.3,
  which needs `hypothesis`). size: M. deps: M1–M5. Accept: every public function called
  with a fixed catalog of bad values per argument (NaN, ±inf, None, bool, str, complex,
  empty, wrong shape, float64-overflow) raises `ValueError` with no warning; defects found
  are fixed with a test that fails on the old code; valid numpy scalars / pandas inputs
  still accepted.
  (Done; `tests/test_input_validation.py`, 238 cases; fixes in D25.)
- [x] **M6.6** Pre-release API consistency audit. size: S. deps: none. Found in retro
  2026-W49 (argument names of `haircut_sharpe` differ from `sharpe_to_tstat`). Accept: every
  name in `quantskeptic.__all__` checked for argument naming, units, docstring sections
  (Parameters, References, Examples) and sub-package re-exports; renames of public arguments
  are put to the maintainer before v0.1.0, with the call sites they touch.
  (Done; one naming inconsistency, the Sharpe argument of `annualize_sharpe` and
  `haircut_sharpe` → Q3; no other defect.)
- [x] **M6.4** Release checklist for v0.1.0 in `docs/RELEASE.md` (version bump, changelog,
  build `python -m build` locally works) — **do not tag or publish**; add a `[?]` question
  asking the maintainer to release. size: S. deps: all above.
  (Done; build verified, wheel tested on 3.11–3.13, version consistency test; release
  question Q4, not tagged.)

## M7 — Extensions (only after M6)

- [x] **R2026-50.1** API consistency audit of the 17 public names added after M6.6 (M7.1–M7.6,
  P1–P7). size: S. deps: none. M6.6 audited 31 names; `__all__` now has 48. Seen in retro
  2026-W50: `n_bootstrap` defaults to 2000 in `sharpe_ratio_confidence_interval` but 1000 in
  `stationary_bootstrap`, `reality_check`, `superior_predictive_ability`, `stepm`; `seed` is
  keyword-only only in `effective_number_of_trials`; interval level is `confidence` while
  `stepm` and `minimum_track_record_length` take `alpha`; result fields `statistic` /
  `statistics` / `zstat`. Accept: the M6.6 checklist applied to every new name; each
  inconsistency either justified in DECISIONS or listed in a question to the maintainer (with
  the call sites a rename touches), added to Q3/Q4 since renames are cheapest before v0.1.0.
  (Done; one rename, `n_obs` → `n_observations` in the five generators, folded into Q3;
  the other differences justified; `tests/test_api.py` now discovers modules and covers
  `stats.data_snooping` — D39.)
- [x] **M7.7** Apply the Q3 renames before v0.1.0. size: S. deps: R2026-50.1. Q3 answer C
  plus D39: `annualize_sharpe(sharpe)` and `haircut_sharpe(sr_annual)` → `sharpe_ratio`;
  `n_obs` → `n_observations` in `gaussian_returns`, `student_t_returns`, `skewed_returns`,
  `ar1_returns`, `noise_strategies`. Accept: signatures, docstrings, error messages, keyword
  call sites (src, tests, examples, experiments, README, docs) updated; a test asserts the
  new keyword names; CHANGELOG `Changed` entry; no behavior change otherwise.
  (Done; `tests/test_api.py` asserts the seven first-argument names; error messages name
  the new arguments.)
- [x] **R2026-50.2** One shared integer-argument validator. size: S. deps: none. About a dozen
  copies of `isinstance(x, bool) or not isinstance(x, int | np.integer)` (`stats/bootstrap.py`
  `_check_count`, `deflated.py`, `sharpe.py` ×2, `multiple_testing.py`, `data/synthetic.py` ×2,
  `cv/walk_forward.py` ×2, `cv/combinatorial.py`, `cv/purged.py`, `cv/uniqueness.py`,
  `overfitting/pbo.py`) with different range rules and messages; `data_snooping.py` imports
  the private `_check_count` and `_check_block_length` from `bootstrap.py`. Accept: a
  `check_int(value, name, minimum, maximum=intp max)` in `_validation.py` used by all of them;
  error messages keep "must be an integer"; the input-validation sweep and fuzz tests pass
  unchanged; no public behavior change except messages.
  (Done; `check_int` (bounds optional; default cap `intp` max, `maximum=None` where the old
  check had no cap) and `check_mean_block_length` in `_validation.py`; 13 copies replaced;
  `data_snooping.py` no longer imports private helpers from `bootstrap.py`.)
- [x] **R2026-50.3** Runnable example for the M7 / P tools. size: S. deps: none. `examples/`
  only covers M1–M5; nothing shows the bootstrap interval, the test of equal Sharpe ratios or
  the data-snooping tests together. Accept: `examples/data_snooping.py` (< 80 lines, no
  network): N noise strategies plus one with an edge against a benchmark →
  `reality_check`, `superior_predictive_ability`, `stepm` (with adjusted p-values),
  `sharpe_ratio_confidence_interval` with `optimal_block_length`, and
  `sharpe_ratio_difference_test` of the best two; smoke test in `tests/examples/`; README
  usage section links it.
  (Done; `examples/data_snooping.py`, 71 lines, ~1 s; smoke test asserts the noise / edge
  verdicts.)

- [x] **M7.1** Sample uniqueness and sequential bootstrap (AFML ch. 4) for overlapping
  labels. size: M.
  (Done; `cv/uniqueness.py`: `num_concurrent_events`, `average_uniqueness`,
  `sequential_bootstrap`, prefix sums instead of the indicator matrix — D27, METHODS §14.)
- [x] **M7.2** Bootstrapped confidence intervals for Sharpe (stationary block bootstrap).
  size: M.
  (Done; `stats/bootstrap.py`: `stationary_bootstrap`, `sharpe_ratio_confidence_interval`
  → `SharpeConfidenceInterval`, percentile interval, default block length `T^{1/3}` — D28,
  METHODS §15.)
- [x] **M7.3** Sharpe ratio difference test between two strategies (Jobson–Korkie with
  Memmel correction; Ledoit–Wolf 2008 HAC version). size: M.
  (Done; `stats/sharpe_difference.py`: `sharpe_ratio_difference_test` →
  `SharpeDifferenceResult`, `method="hac"` (default) or `"memmel"` — D29, METHODS §16.)
- [x] **M7.4** Effective number of independent trials from a correlation matrix of trial
  returns (e.g. via clustering), to feed DSR. size: M.
  (Done; `effective_number_of_trials` in `stats/deflated.py`, eigenvalue rules of Galwey
  (default), Li & Ji and Nyholt — D30, METHODS §17. Clustering split out as M7.6.)
- [x] **M7.5** Explicit size limit for combinatorial requests. size: S. deps: M6.3.
  Found by the fuzzing pass (D26): `probability_of_backtest_overfitting` with `n_blocks` ~ 40
  and `CombinatorialPurgedCV` with `n_groups` ~ 40 build C(S, S/2) ~ 1e11 combinations and
  die with `MemoryError` (or are killed). Accept: decide (DECISIONS) a documented limit on the
  number of combinations (e.g. 10**7, far above the papers' S = 16 → 12 870) raising an
  actionable `ValueError` before any allocation; tests at and just above the limit; no
  change below it.
  (Done; `C(S, S/2)` / `C(N, k)` ≤ 10⁶, checked before any enumeration — D31.)

- [x] **M7.6** Effective number of trials by clustering: Optimal Number of Clusters (ONC,
  López de Prado & Lewis 2019) on the angular distance of the trials' correlations, as a
  `method="onc"` of `effective_number_of_trials`. size: M. deps: M7.4. Accept: recovers `b`
  on block-correlated trials; seeded k-means; compared with Galwey on the factor model of
  the M7.4 tests; decision on cost (ONC is O(M^2) per k-means run).
  (Done; `method="onc"` and keyword `seed` in `effective_number_of_trials`, private
  `stats/_clustering.py`; ~2.5 s for M = 100, ~11 s for M = 200 — D32, METHODS §17.)

- [x] **M7.8** Release preparation for v0.1.0 (Q4 answer B, `docs/RELEASE.md` steps 3–7) in
  one `chore(release)` commit. size: S. deps: M7.7, R2026-50.2, R2026-50.3. Accept: version
  0.1.0 in `pyproject.toml` and `__init__.py`; CHANGELOG `[Unreleased]` → `[0.1.0]`; sdist
  excludes `CLAUDE.md`, `.claude/`, `PROGRESS.md`, `QUESTIONS.md`, `BACKLOG.md`,
  `DECISIONS.md`, `reviews/` (checked by building it); no `vqlentinn/quantskeptic` URL left;
  no tag, no publish (the maintainer does both).
  (Done; built and checked, wheel tested on 3.11–3.13, `docs/RELEASE.md` §5. Not tagged.)

## M8 — After v0.1.0

- [?] **M8.1** `method="sidak"` (`1 − (1 − p)^N`, Harvey & Liu 2015 independence case) for
  `haircut_sharpe` / `adjust_pvalues`. size: S. deps: M7.8. Approved by the maintainer (Q1
  answer) as a follow-up **after the v0.1.0 release**: start only once the tag exists.
  Accept: reproduces the paper's independence example; monotone in N; CHANGELOG `Added`.

---

## Proposed (agent suggestions — implement only after M5 is complete)

- [x] **P1** HAC standard error of the Sharpe ratio (Lo 2002, GMM under serial
  correlation) as `sharpe_std_error(..., method="hac")`, reusing the Ledoit–Wolf
  prewhitened QS estimator. size: M. deps: M7.3. VISION in scope: "standard errors under
  non-normality and autocorrelation"; only the IID form existed. Accept: Gaussian AR(1)
  closed form; agrees with Mertens on IID skewed returns; coverage Monte Carlo under
  autocorrelation; default behavior unchanged.
  (Done; private `stats/_hac.py` shared with the difference test — D33, METHODS §3.)
- [x] **P2** Data-snooping test of the best of N strategies: White's (2000) Reality Check
  and Hansen's (2005) Superior Predictive Ability test (consistent `SPA_c`, plus the
  lower/upper bounds), stationary bootstrap of the performance differentials against a
  benchmark. size: M. deps: M7.2. VISION in scope: multiple-testing corrections. Accept:
  frozen result dataclass (statistic, p-values, n_bootstrap, block length); seeded;
  reuses `stationary_bootstrap`; size Monte Carlo under the least-favourable null (all
  differentials mean 0) within tolerance and power when one strategy beats the benchmark;
  SPA p-value ≤ RC p-value when poor strategies are added (Hansen's point); reference
  implementation check against a direct loop.
  (Done; `stats/data_snooping.py`: `reality_check`, `superior_predictive_ability`; p-value 1
  when `T_SPA = 0` — D34, METHODS §18.)
- [x] **P3** Romano & Wolf (2005) StepM: stepwise multiple testing that identifies *which*
  of N strategies beat the benchmark with familywise error control, on the same bootstrap
  as P2. size: M. deps: P2. Accept: FWER Monte Carlo ≤ α under a partial null; rejects at
  least what a single-step Reality Check rejects; deterministic for a fixed seed.
  (Done; `stepm` → `StepMResult` in `stats/data_snooping.py`, studentized by `ω̂_k` or
  basic; decisions match the RC / SPA_u p-value convention exactly — D35, METHODS §18.)
- [x] **P4** Minimum Backtest Length (Bailey, Borwein, López de Prado & Zhu 2014):
  `minimum_backtest_length(n_trials, sharpe_ratio)`, the years of data below which the best
  of `N` no-skill configurations is expected to reach an annualized Sharpe ratio
  `sharpe_ratio` by luck. size: S. deps: M1.5. VISION in scope: "expected maximum Sharpe
  under multiple trials" (the backtest-length side of the same result). Accept: the paper's
  "45 configurations ↔ 5 years at SR 1" example; below the `2 ln N / SR²` bound; Monte
  Carlo: the mean best annualized Sharpe of `N` noise strategies over `MinBTL` years is
  close to `sharpe_ratio`; `N = 1` → 0.
  (Done; in `stats/deflated.py`, as `expected_max_sharpe(N, 1)² / SR²` — D36, METHODS §6.)
- [x] **P5** Data-driven mean block length for the stationary bootstrap (Politis & White
  2004 with the Patton, Politis & White 2009 correction): `optimal_block_length(returns)`,
  flat-top lag window and the automatic bandwidth rule. size: M. deps: M7.2. VISION in
  scope: supports the bootstrap tools (§15, §18), which today default to `T^{1/3}`.
  Accept: Gaussian AR(1) closed form `(2φ/(1−φ²))^{2/3} T^{1/3}` approached on long
  series; ≈ 1 on IID data; capped at the paper's `b_max`; default behavior of the existing
  bootstrap functions unchanged.
  (Done; `optimal_block_length` in `stats/bootstrap.py`, floored at 1 — D37, METHODS §15.)
- [x] **P6** Fuzz harness: `test_sharpe_ratio_confidence_interval` in `tests/test_fuzz.py`
  draws `n_bootstrap` from `scalar` (integers up to 2**70), so a valid-but-huge count can
  allocate gigabytes (seen with P3's tests, D35 notes). size: S. deps: M6.3. Accept: the
  test uses the `bootstrap_count` strategy like the P2/P3 fuzz tests; invalid counts are
  still exercised.
  (Done; the test now draws `n_bootstrap` from `bootstrap_count`.)
- [x] **P7** Romano & Wolf (2016) step-down adjusted p-values for StepM, on the same
  resamples. size: S. deps: P3. VISION in scope: multiple-testing corrections (StepM only
  gave decisions at one `α`). Accept: `rejected == adjusted_pvalues <= alpha` for every
  `alpha`; equals the smallest level at which a direct-loop StepM rejects; the best
  strategy's value is the RC / SPA_u p-value; 1 for non-positive statistics; ties equal.
  (Done; `StepMResult.adjusted_pvalues`; also fixed the `alpha * B` rounding of the StepM
  critical value — D38, METHODS §18.)
