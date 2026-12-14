# Progress log

Newest entry first. One entry per agent session (or maintainer session).

Template:

```
## YYYY-MM-DD HH:MM UTC — <task ID> <short title> — <done | partial | blocked>
- What: 1–3 bullets on what changed (modules, functions, tests).
- Validation: how correctness was established (known values, Monte Carlo, paper ref).
- Notes: surprises, deviations from METHODS.md, follow-up tasks created (IDs).
- Next: the task the next session should pick.
```

---

## 2026-12-14 UTC — M7.8 Release preparation for v0.1.0 — done
- What: `docs/RELEASE.md` steps 3–7 (Q4 answer B): version 0.1.0 in `pyproject.toml` and
  `__init__.py`, classifier `3 - Alpha`; CHANGELOG `[0.1.0] - 2026-12-14` (with a note that
  `Changed` / `Fixed` record pre-release development) and an empty `[Unreleased]`;
  `[tool.hatch.build.targets.sdist]` excludes the seven agent-workflow paths; RELEASE.md §4
  and new §5 record what was done. No tag, no publish.
- Validation: sdist and wheel built with `pyproject-build`; sdist listing has none of the
  excluded paths, wheel only `quantskeptic/` + license; wheel installed in fresh 3.11 /
  3.12 / 3.13 venvs passes the 1 617 tests of `tests/`; gate green; no
  `vqlentinn/quantskeptic` URL outside history files.
- Notes: Self-review: the sdist section sits with the wheel build section, above the
  "quality settings" marker (no quality setting touched); tests only mention excluded files
  in comments, so the sdist's tests run. Maintainer: check CI, tag `v0.1.0`, publish; if the
  tag is cut later, update the CHANGELOG date. Session-start pitfall: local `main` was
  3 commits behind with a detached HEAD; fixed by fast-forwarding `main` before pushing.
- Next: maintainer tags v0.1.0; then M8.1 (`sidak`). Until the tag exists there is no
  unblocked task (Proposed paused by Q4).

---

## 2026-12-14 UTC — R2026-50.3 Runnable example for the M7 / P tools — done
- What: `examples/data_snooping.py` (71 lines, ~1 s): 50 variants = benchmark + tracking
  noise, variant 0 with an 8 bp/day edge; `reality_check`, `superior_predictive_ability`,
  `stepm` (with adjusted p-values) on the noise-only market and with the edge, then the
  winner's `sharpe_ratio_confidence_interval` with `optimal_block_length` and
  `sharpe_ratio_difference_test` against the runner-up. Smoke test in
  `tests/examples/test_examples.py`; README and CHANGELOG link it.
- Validation: the verdicts follow from the construction (RC 0.47 / SPA 0.52 / StepM 0 on
  noise; 0.000 / 0.000 / exactly variant 0 with the edge); the test checks those and that
  the interval contains the point estimate. Gate green.
- Notes: Self-review: replaced an unreadable starred-tuple split in the smoke test; checked
  the stated information ratio (0.0008 / 0.005 · √252 ≈ 2.5). Remote CI green on the last 3
  runs at session start. Gate must run after `source .venv/bin/activate`.
- Next: M7.8 (release preparation).

## 2026-12-14 UTC — R2026-50.2 One shared integer-argument validator — done
- What: `check_int(value, name, minimum=None, maximum=INTP_MAX)` and
  `check_mean_block_length` in `_validation.py`; 13 hand-written checks replaced in `stats/`
  (bootstrap, data_snooping, deflated, sharpe ×2, multiple_testing), `data/synthetic.py` ×4,
  `cv/` (walk_forward ×2, purged, combinatorial, uniqueness) and `overfitting/pbo.py`.
  Relational ranges (windows, `max_lag`, even `n_blocks`) keep their own messages after a
  type-only check. New `tests/test_validation_helpers.py` (17 cases).
- Validation: existing input-validation sweep, fuzz tests and every `match=` unchanged and
  green; accepted ranges preserved (`maximum=None` where there was no cap, so e.g.
  `n_trials = 2**70` still works); gate green, 1672 tests, coverage 100 %; strict mypy also
  clean in an unlocked Python 3.11 venv (numpy 2.4 stubs).
- Notes: Self-review: removed a `type: ignore` from my new test (typed the invalid list as
  `Any` instead); `train_size` / `test_size` messages lose "None or" (the docstrings say
  `None` is allowed). Float checks (`embargo`, `cost_bps`) are out of scope.
- Next: R2026-50.3, then M7.8 (release prep).

## 2026-12-14 UTC — M7.7 Apply the Q3 renames — done
- What: `annualize_sharpe(sharpe)` and `haircut_sharpe(sr_annual)` → `sharpe_ratio`;
  `n_obs` → `n_observations` in the five generators (D39). Signatures, docstrings, error
  messages, the keyword test tables, the DSR example and CHANGELOG (`Changed`, and the two
  `Added`/`Fixed` lines that quoted the old names) updated.
- Validation: new `test_argument_names_follow_the_api_vocabulary` (7 cases); all keyword
  validation tables pass with the new names; gate green, 1653 tests, coverage 100 %.
- Notes: Self-review: renamed the private `_check_n_obs_and_vol` too and wrapped a docstring
  line; checked `sharpe_ratio` as a parameter in `stats/sharpe.py` shadows the module's
  function only inside `annualize_sharpe`, which does not call it. Experiment configs keep
  their own `n_obs` fields (not public API).
- Next: R2026-50.2.

## 2026-12-14 UTC — R2026-50.1 API audit of the 17 post-M6.6 names — done
- What: M6.6 checklist on the 17 names of M7.1–M7.6 and P1–P7 (D39). One rename found,
  folded into Q3 under its answer: `n_obs` → `n_observations` in the five generators. Other
  differences (`n_bootstrap` 2000 vs 1000, `confidence` vs `alpha`, `statistic(s)`/`zstat`,
  keyword-only `seed`) justified. `tests/test_api.py` discovered no `stats.data_snooping`
  (hand-written module list): modules are now found with `pkgutil`, guarded by a count.
  New tasks: M7.7 (apply Q3), M7.8 (release prep, Q4), M8.1 (`sidak`, Q1, after release).
- Validation: signatures and docstrings dumped for all 48 names; `test_api` 102 → 105 cases.
- Notes: remote CI readable again under `valentinproux/quantskeptic`, last 3 runs green.
  Self-review: removed a garbled clause in D39; checked the discovered list (13 modules)
  is a superset of the old hand-written one (12).
- Next: M7.7.

## 2026-12-14 UTC — Repair remote CI on Python 3.11 — done
- What: CI installs the latest dependencies with pip (no lock file); on Python 3.11 that is
  numpy 2.4, whose stubs gave 2 strict-mypy errors (`cv/uniqueness.py`, `stats/deflated.py`).
  Explicit `np.asarray(..., dtype=np.float64)`, no `type: ignore`. CI on 3.11 has likely been
  red since M7.1 (2026-12-09); 3.12 and 3.13 were green.
- Validation: reproduced CI's install (`uv pip install -e ".[dev,sklearn,plot]"`, unlocked) in
  fresh 3.11 / 3.12 / 3.13 venvs: failure on 3.11 before, `check.sh` green on all three after.
- Notes: the local `.venv` (locked, numpy 2.5, Python 3.13) cannot see version-specific stub
  errors. Until the API can read the moved repository, sessions should run the gate in an
  unlocked 3.11 venv too before pushing typing-sensitive code.
- Next: R2026-50.1.

## 2026-12-13 UTC — Weekly retro 2026-W50 — done
- What: audited the 29 commits of the last 7 days (22 tasks); review in
  `reviews/2026-W50.md`. Fixed: data-snooping tests paired a misaligned pandas benchmark by
  position (shared `_validation.check_same_index`, regression test); stale "All three" in
  the `effective_number_of_trials` docstring. Created R2026-50.1–50.3 at the top of M7.
- Validation: formulas of §14–§18 and P1–P7 checked against METHODS and the papers; edge
  cases probed by script (T tiny, N = 1, B = 1, misaligned pandas). Full gate green on every
  pushed commit except `16a2b06` (one E501, masked by piping `check.sh` into `tail`; fixed in
  `04dec16`).
- Notes: remote CI still unreadable (repository moved to `valentinproux/quantskeptic`);
  `git push` works through the redirect. Gate on `check.sh`'s own exit status, never through
  a pipe.
- Next: R2026-50.1 (API audit of the 17 new names, feeds Q3).

## 2026-12-12 UTC — P7 Romano–Wolf step-down adjusted p-values — done
- What: all milestones and P1–P6 were done, so I groomed `Proposed` (P7). `StepMResult`
  gains `adjusted_pvalues` (Romano & Wolf 2016) from the same resamples as `stepm`;
  `rejected == adjusted_pvalues <= alpha` for every `alpha`. Fixed `_critical_value`
  comparing the exceedance count with the rounded `alpha * B` (StepM did not reject at
  `α = 0.29`, `B = 100` a strategy with RC p-value 0.29). D38, METHODS §18, README,
  CHANGELOG (Added + Fixed); fuzz test checks the new invariant.
- Validation: exact equality with a brute force = smallest level `m/B` at which the
  direct-loop StepM rejects (basic and studentized); equivalence over 7 levels × 20 markets;
  best strategy's value = RC p-value / SPA `p_u`; exact bootstrap tie; 6 mutants killed;
  3 000 local fuzz examples clean. Gate green, 1641 tests, coverage 100 %.
- Notes: Self-review: removed a redundant tie-group index (the monotone pass already equalizes
  ties; its mutant survived for that reason), added an exact bootstrap-tie case to kill the
  `≥` mutant, fixed a float-grid assertion in my test, dropped a page range I could not
  verify. Remote CI still unreadable (GitHub API refuses the moved repository); `git push`
  works. Local gate needs `source .venv/bin/activate` (system `mypy` has no stubs).
- Next: groom `Proposed` again (candidate: opt-in `mean_block_length="auto"` using
  `optimal_block_length` for the univariate Sharpe CI) or apply answers to Q1–Q4.

## 2026-12-12 UTC — P6 Fuzz harness bootstrap counts — done
- What: `test_sharpe_ratio_confidence_interval` in `tests/test_fuzz.py` draws `n_bootstrap`
  from `bootstrap_count` (as the P2/P3 fuzz tests) instead of `scalar`, whose valid integers
  up to 2**70 could allocate gigabytes. No other fuzz test draws a count from `scalar`.
- Validation: invalid counts still exercised (negatives, 0, 2**63, 2**70, `True`, floats,
  non-numbers); 3 000 local fuzz examples clean; gate green.
- Notes: Self-review: test-only change, no tolerance or coverage change; no CHANGELOG line
  (not user-visible). Proposed is empty again; this session also shipped P4 and P5.
- Next: groom `Proposed` again (candidates: an opt-in `mean_block_length="auto"` for the
  bootstrap functions — needs a maintainer decision on defaults; Romano–Wolf step-down
  adjusted p-values, D35) or apply answers to Q1–Q4 once the maintainer replies.

## 2026-12-12 UTC — P5 Politis–White automatic block length — done
- What: `optimal_block_length(returns)` in `stats/bootstrap.py` (flat-top window, automatic
  bandwidth, PPW 2009 `D_SB = 2 ĝ(0)²`, capped at `b_max`, floored at 1); opt-in, existing
  bootstrap defaults unchanged; exported; fuzz test added. D37, METHODS §15, ARCHITECTURE,
  README, CHANGELOG.
- Validation: MA(1) closed form within 0.2 % and AR(1) within 1.8 % (T = 200 000, 10 series
  each); direct two-sided transcription of the paper matches to 1e-10; IID → 1; cap on
  over-differenced noise; scale/shift invariance. Gate green, 1617 tests, coverage 100 %.
- Notes: Self-review: an operator-precedence bug (`x ** 2 ** (1/3)`) caught before the first
  run; a wide fuzz run with warnings as errors showed the mean overflowing near the float64
  limit (misreported as "constant") → rescale before centring, tested; removed an
  unreachable guard; floor at 1 documented as a deviation (D37). Could not cross-check
  against `arch` (install not permitted in this sandbox).
- Next: P6 (fuzz harness bootstrap counts). Q1–Q4 still await the maintainer.

## 2026-12-12 UTC — P4 Minimum Backtest Length — done
- What: all milestones and P1–P3 were done, so I groomed `Proposed` (P4–P6). P4:
  `minimum_backtest_length(n_trials, sharpe_ratio)` (years) in `stats/deflated.py`, as
  `expected_max_sharpe(N, 1)² / SR²`; exported; fuzz and float-validation tables extended.
  D36, METHODS §6, ARCHITECTURE, README, CHANGELOG.
- Validation: paper example 45 configurations ↔ 5 years at SR 1 (4.998); stdlib-only
  reference; `< 2 ln N / SR²` for N up to 2**60; Monte Carlo (N = 45, 2 000 replications)
  mean best annualized SR 0.989 vs predicted 0.9875 (`exact/approx`). Gate green, 1593
  tests, coverage 100 %.
- Notes: Self-review: `(Z / SR) ** 2` raised `OverflowError` (not `ValueError`) for a
  subnormal target → `ratio * ratio` plus an explicit overflow `ValueError`, tested. Remote CI
  still unreadable (repository moved to `valentinproux/quantskeptic`, outside session scope);
  `git push` works. The local `main` branch was stale behind a detached HEAD at session start.
- Next: P5 (Politis–White optimal block length). Q1–Q4 still await the maintainer.

## 2026-12-11 UTC — P3 Romano–Wolf StepM — done
- What: `stepm(returns, benchmark=None, alpha=0.05, studentize=True, ...)` → `StepMResult`
  in `stats/data_snooping.py`, on the P2 bootstrap core (`ω̂` helper factored out of the
  SPA function, no behavior change); studentized by Hansen's `ω̂_k` or basic. D35, METHODS
  §18, ARCHITECTURE, README, CHANGELOG; added to the fuzz suite.
- Validation: direct-loop reference with numpy's `inverted_cdf` quantile (exact, 4 configs,
  3-step market); step 1 equals the RC (basic) / SPA_u (studentized) decision on 30 markets;
  FWER under a partial null 0.028–0.048 (≤ 0.075 tested), power 0.79; complete-null
  rejections identical market by market to SPA_u / RC over 2 800 markets. Gate green, 1546
  tests, coverage 100 %.
- Notes: Self-review: `>` vs `≥` and the `s_k > 0` guard survived mutation → added an exact
  tie case (T = 2 integer data) and an `α = 0.95` case; 7/7 mutants killed. A wide local
  fuzz run was OOM-killed: valid-but-huge `n_bootstrap` (fuzz `scalar` draws integers up to
  2**70; 4e8 resamples = 8.7 GiB) → the three new fuzz tests use a `bootstrap_count`
  strategy without valid-but-huge counts, as the harness already does for PBO blocks; the
  existing `test_sharpe_ratio_confidence_interval` fuzz test has the same latent issue
  (not hit by the 60 derandomized examples) — left for the retro. 9 000 fuzz examples clean.
  Remote CI still unreadable.
- Next: all milestones and Proposed tasks are done; Q1, Q3, Q4 await the maintainer. The
  next session should groom `Proposed` (max 3 tasks) or apply answered questions.

## 2026-12-11 UTC — P2 White Reality Check and Hansen SPA test — done
- What: new `stats/data_snooping.py`: `reality_check` → `RealityCheckResult` and
  `superior_predictive_ability` → `SPAResult` (consistent p-value plus lower/upper bounds),
  on the existing stationary bootstrap of whole rows of the differentials (resample means as
  `counts @ d / T`), `ω̂²` as the exact bootstrap variance by FFT. D34, METHODS §18,
  ARCHITECTURE, README, CHANGELOG; both added to the hypothesis fuzz suite.
- Validation: direct-loop reference written from Hansen's `g` functions (all p-values
  equal, 3 block lengths); `ω̂²` vs Hansen's κ form (1e-11) and vs 200 000 resamples (2 %);
  `N = 1` IID bootstrap vs `1 − Φ(t)`; size at the least favourable null (RC 0.05–0.06,
  SPA_c 0.05–0.07 at T = 500, → 0.05 as T grows); power 0.87; 100 poor strategies raise the
  mean RC p-value 0.11 → 0.40 with SPA_c unchanged. 9 formula mutants killed, 5 000 local
  fuzz examples clean. Gate green, 1499 tests, coverage 100 %.
- Notes: Self-review: found that the paper's strict `#{T* > T_SPA}` rejects the null when
  every strategy is clearly worse (T_SPA = 0 with recentered bootstrap maxima below 0; size
  0.11 for N = 1) → p-value 1 at that atom (D34); removed two `# type: ignore` I had put in
  a test helper; softened section/lemma citations I could not check (papers implemented
  from memory, D34 caveat); made the reference case non-degenerate (p-values were at the
  floor). Remote CI still unreadable (GitHub API refuses the moved repository); `git push`
  works. Local gate needs the project venv (`source .venv/bin/activate`): the system `mypy`
  has no stubs.
- Next: P3 (Romano–Wolf StepM on the same bootstrap). Q1, Q3, Q4 still await the maintainer.

## 2026-12-11 UTC — P1 HAC standard error of the Sharpe ratio — done
- What: all milestones were complete and `Proposed` empty, so I groomed it (P1–P3, within
  VISION "In scope"). P1: `sharpe_std_error(returns, method="mertens" | "hac")`, Lo (2002)
  GMM delta method with the Ledoit–Wolf prewhitened QS estimator; HAC helpers moved
  unchanged to private `stats/_hac.py` (tests moved to `tests/stats/test_hac.py`). D33,
  METHODS §3, ARCHITECTURE, README, CHANGELOG; fuzz and subnormal-scale tests extended.
- Validation: Gaussian AR(1) closed form `(1+φ)/(1−φ) + SR²(1+φ²)/(2(1−φ²))` derived
  independently and checked by Monte Carlo of `SR̂`; mean HAC SE within 0.55 % of it over 10
  seeds (tested at 1.2 %); within 0.7 % of the Mertens population value on IID exponential
  returns; 95 % coverage 0.95 vs 0.74 for the IID formula under AR(0.5); conventions test
  on a short series; 5 mutants killed; 5 000 local fuzz examples clean. Gate green, 1462
  tests, coverage 100 %.
- Notes: Self-review: the two O(1/T) mutants (`T/(T−2)` dropped, `/(T−1)`) survived the
  Monte Carlo tests → added a short-series conventions test; added a guard against a
  non-positive variance (PSD estimator, rounding only) with a test; removed a
  `# type: ignore` I had put in a test; softened a citation to a Lo (2002) section title I
  could not check. Remote CI still unreadable (repository moved, not in session scope);
  `git push` works.
- Next: P2 (White Reality Check / Hansen SPA). Q1, Q3, Q4 still await the maintainer.

## 2026-12-10 UTC — M7.6 Effective number of trials by ONC clustering — done
- What: `effective_number_of_trials(..., method="onc", *, seed=None)`; new private
  `stats/_clustering.py` (ONC base + top-level recursion of MLAM snippets 4.1–4.2, NumPy
  greedy-k-means++/Lloyd k-means, silhouette). D32, METHODS §17, ARCHITECTURE, README,
  CHANGELOG; "onc" added to the hypothesis fuzz test.
- Validation: silhouette equals scikit-learn's `silhouette_samples` and a textbook double
  loop (1e-12, singletons included); ONC recovers `b` on block factor models (2–8 blocks,
  unequal sizes, within-block ρ down to 0.5; 3 seeds each; 35/35 in the prototype sweep up
  to M = 100); 6 on the M7.4 factor model where Galwey gives ≈ 24 (population 23.99);
  identical trials → 1; recursion accept / reject / singleton guard by stubbed base
  partitions with asserted t-stat preconditions. Gate green, 1452 tests, coverage 100 %.
- Notes: Self-review: plain k-means++ merged blocks (10 × 10 at ρ = 0.5 → 7) → greedy
  seeding as scikit-learn; Lloyd cycled to the 300-iteration cap on near-duplicate rows →
  centre-shift tolerance + relocation guard; identical trials produced a single-cluster
  silhouette warning → defined as 0 and `D²` rounding clamp; a precondition I assumed for
  the "reject" test was false (the snippet compares the mean over all new clusters with the
  mean of the redone ones) → configuration found by exhaustive search; a test comment
  claimed Galwey ≈ 9.5 → measured 23.99 and corrected; removed a `# type: ignore` from a
  test. Snippets implemented from knowledge of the book, not checked against its text this
  session (D32 caveat). Remote CI still unreadable (repository moved).
- Next: M7 is complete; Proposed is empty. Q3/Q4 (renames, release) await the maintainer.

## 2026-12-10 UTC — M7.5 Explicit size limit for combinatorial requests — done
- What: shared `check_n_combinations` / `MAX_COMBINATIONS = 10⁶` in `_validation.py`;
  `probability_of_backtest_overfitting` (after the `n_blocks` checks, so `S ≤ 22`) and the
  `CombinatorialPurgedCV` constructor raise an actionable `ValueError` naming `C(n, k)` and
  the fix, before any enumeration. D31, METHODS §8/§11, CHANGELOG.
- Validation: limit chosen from measurements (PBO, 10 configs: S = 22 → 0.4 GB, 4.5 s;
  S = 24 → 1.3 GB, 19 s); binomials checked against independent values (C(22, 11) = 705 432,
  C(24, 12) = 2 704 156, C(1415, 2) = 1 000 405, C(40, 20) = 137 846 528 820); exact-limit
  cases (CPCV C(10⁶, 1) accepted, C(10⁶ + 1, 1) refused; PBO with the limit patched to 70:
  S = 8 unchanged bit for bit, S = 10 refused); tracemalloc peak < 1 MB on refusal. The
  mutant `>` → `>=` fails 3 tests. Gate green, 1428 tests, coverage 100 %.
- Notes: Self-review: chose 10⁶ instead of the backlog's example 10⁷ (which admits S = 24,
  1.3 GB) and documented why in D31; checked NumPy integer `n_blocks` / `n_groups` still
  pass through `math.comb`; reflowed two docstrings. Remote CI still unreadable: the API
  refuses `vqlentinn/quantskeptic` (repository moved to `valentinproux/quantskeptic`, not in
  this session's scope); `git push` works.
- Next: M7.6 (ONC clustering for the effective number of trials).

## 2026-12-09 UTC — M7.4 Effective number of independent trials — done
- What: `effective_number_of_trials(trial_returns, method="galwey" | "li_ji" | "nyholt")`
  in `stats/deflated.py` (eigenvalues of the trials' correlation matrix), exported; METHODS
  §17, D30, README, CHANGELOG, fuzz test. Q5 answered by the maintainer (keep standardized
  columns) and moved to Answered. Clustering (ONC) split out as M7.6.
- Validation: closed forms on exact correlation structures built from Hadamard columns
  (identity → M, identical → 1, 4 blocks of 5 → 4 / 4 / 16) and on equicorrelation by hand
  (6, 7.75, 7.585); factor model vs population eigenvalues with tolerances measured over 20
  seeds (Galwey < 0.8 %, Nyholt < 0.1 %, Li & Ji up to 17 %); invariance to column order,
  sign and scale (2⁻⁹⁰⁰ to 1e150); rank bound for T < M; DSR increases with fewer effective
  trials. 5 mutants killed; 15 000 fuzz examples clean. Gate green, 1413 tests, 100 %.
- Notes: Self-review: Li & Ji counted an all-ones matrix as ~2 trials (eigenvalue 4 computed
  as 3.9999999999999996 and its f discontinuous at integers) → integer tolerance; its
  sampling instability then made me switch the default to Galwey (D30); a test comment
  claimed tolerances "from 20 seeds" before I had measured them — measured, then rewritten;
  corrected a false docstring claim (rank bound holds for Galwey, not Li & Ji); did not
  implement an average-correlation formula I could not source.
- Next: M7.5 (combinatorial size limit) or M7.6 (ONC); Q3/Q4 still open.

## 2026-12-09 UTC — M7.3 Test of equal Sharpe ratios (Memmel; Ledoit–Wolf HAC) — done
- What: new `stats/sharpe_difference.py`: `sharpe_ratio_difference_test(returns_a, returns_b,
  method="hac" | "memmel")` → `SharpeDifferenceResult`; HAC = Ledoit & Wolf (2008) delta
  method with prewhitened QS kernel, Andrews (1991) bandwidth, `T/(T − 4)`, all lags by FFT.
  Exported in `stats` and top level; METHODS §16, D29, Q5, ARCHITECTURE, README, CHANGELOG;
  hypothesis fuzz test. Started on the maintainer's request in a live session.
- Validation: Memmel by two hand-computed examples (Walsh patterns, exact moments, ρ = 0 and
  ρ ≠ 0) and a 4 000-sample Monte Carlo of the dispersion of SR̂_a − SR̂_b; HAC long-run
  covariance vs the VAR(1) closed form (max error 4.8 % over 20 seeds, tested at 8 %); QS
  kernel constants (∫k² = 1, k₂ = 18π²/125, k(5/6) = 3/π²); FFT lag sum vs a direct loop
  (1e-12); Andrews bandwidth on AR(1); size Monte Carlo: IID 5.8 % / 5.5 %, AR(1) φ = 0.4
  HAC 5.5 % vs Memmel 23 %; HAC ≈ Memmel SE on IID normal data. 5 formula mutants all
  killed. Wide fuzz runs (15 000 examples) clean. Gate green, 1392 tests, coverage 100 %.
- Notes: Self-review: the per-series scale-invariance test failed on the first draft (cap
  and bandwidth weights depend on units) → standardized columns, D29 (4), Q5; a Memmel
  mutant (ρ² → ρ) survived → second hand example with ρ ≠ 0; `1 − k(x)` lost digits near 0
  → Taylor branch to z < 1e-2 with the z⁴ term; |r| ~ 1e150 overflowed the HAC moments →
  exact power-of-two normalization of each series; removed `# type: ignore` from the tests.
  Measured the paper's bandwidth bias on MA(1) (+9 %, +25 %) and documented it (D29).
- Next: M7.4 (effective number of independent trials), or Q3/Q4/Q5 if answered.

## 2026-12-09 UTC — M7.2 Stationary bootstrap confidence interval for the Sharpe ratio — done
- What: new `stats/bootstrap.py`: `stationary_bootstrap` (Politis & Romano 1994 index matrix,
  vectorized) and `sharpe_ratio_confidence_interval` → `SharpeConfidenceInterval` (percentile
  interval, bootstrap SE, default block length `T^{1/3}`, chunked for bounded memory);
  exported in `stats` and top level. METHODS §15, D28, ARCHITECTURE, README, CHANGELOG.
- Validation: exact bootstrap variance of the resampled sum (formula derived from the block
  structure, circular autocovariances) vs 40 000 resamples for ρ ∈ {0, 0.6, −0.4}; block
  continuation probability `(1 − p) + p/T` and uniform marginals; IID bootstrap SE vs the
  closed form `sqrt((1 + SR²/2)/(T − 1))`; coverage Monte Carlo (300 × T = 500): 0.96 on IID
  returns, ≥ 0.88 under AR(0.5) with blocks vs ≤ 0.80 for the IID bootstrap (theory 0.74);
  exact scale invariance incl. 2**−600; two hypothesis fuzz tests and a 6 000-call local
  sweep (no failure). Mutation of the block probability fails 6 tests. Gate green, 1356
  tests, coverage 100 %.
- Notes: Self-review: documented that Hall et al. (1995) give `T^{1/5}` for two-sided
  intervals and why `T^{1/3}` is kept (D28, METHODS, docstring); zero-volatility rule taken
  at each resample's own scale (as `sharpe_ratio`); dropped a `pragma: no cover` branch and a
  `pytest.importorskip("pandas")` (pandas is a runtime dependency).
- Next: M7.3 (Sharpe ratio difference test: Jobson–Korkie/Memmel, Ledoit–Wolf 2008).

## 2026-12-09 UTC — M7.1 Sample uniqueness and sequential bootstrap — done
- What: new `cv/uniqueness.py` with `num_concurrent_events` (c_t), `average_uniqueness` (ū_i)
  and `sequential_bootstrap` (AFML ch. 4), same `t1` convention as the splitters, optional
  `bar_index` grid (default: distinct label starts); exported in `cv` and top level. Prefix
  sums over contiguous bar ranges replace the dense indicator matrix (O(n_bars + I) per draw).
  METHODS §14, D27, ARCHITECTURE layout, README feature table, CHANGELOG.
- Validation: AFML §4.5.3 worked example by hand (c_t, ū = 5/6, 3/4, 1; δ = 5/14, 3/14, 6/14
  then 5/11, 3/11, 3/11); Monte Carlo of the sampler's draw frequencies (6 000 samples, 4 SE
  tolerance); transcription of snippets 4.3–4.5 on a dense indicator matrix as reference
  (5 random span sets, every step of a 40-draw path, rtol 1e-12); AFML §4.5.4 Monte Carlo
  (sequential bootstrap more unique than standard, medians in the book's ranges); new
  hypothesis fuzz test plus a 60 000-call local random sweep, no failure. A mutation that
  ignores repeated draws fails 6 tests. Full gate green, 1304 tests, coverage 100 %.
- Notes: Self-review: corrected a false claim (docstring, METHODS) that the sequential
  bootstrap reduces to the standard one without overlaps — repeats are still penalised;
  rejected ragged / scalar `bar_index` with a clear message; removed `# type: ignore` from a
  draft of the fuzz test (forbidden, and mypy does not check tests). Remote CI still
  unreadable: the API refuses `vqlentinn/quantskeptic` (renamed repository); git push works.
- Next: M7.2 (stationary block bootstrap CI for Sharpe), unless Q3/Q4 are answered first.

## 2026-12-09 UTC — M6.4 Release checklist for v0.1.0 — done
- What: `docs/RELEASE.md` (readiness table against the VISION "done" criteria, decisions to
  take, 10 release steps, known points); `test_version_matches_the_package_metadata` in
  `tests/test_api.py` guards the two-place version bump; release question Q4. Not tagged,
  nothing published, version still 0.0.1.
- Validation: `python -m build` (via `uvx --from build pyproject-build`) builds the sdist
  and the wheel; the wheel installed in fresh environments passes the 1 204 tests on Python
  3.11.18, 3.12.3 and 3.13.18; full `check.sh` also on 3.11 (editable install, as CI). The
  version test fails when only `__version__` is bumped (mutation check).
- Notes: Self-review: corrected the sdist size statement (277 kB is the whole sdist);
  moved the changelog line from "Changed" to "Added". Found: the sdist ships the agent
  workflow files and the URLs still name the old repository → Q4 (packaging decisions, not
  changed). Remote CI still unreadable.
- Next: M7.1 (sample uniqueness and sequential bootstrap) unless Q3/Q4 are answered first —
  applying Q3 and the release preparation should then come before M7.

## 2026-12-09 UTC — M6.3 Hypothesis fuzzing pass on the public API — done
- What: this session could install the dev extras, so M6.3 is unblocked and the full
  `check.sh` ran for the first time in an agent session (strict mypy with stubs, coverage).
  New `tests/test_fuzz.py`: 24 derandomized hypothesis tests, one per public function or
  splitter, asserting "ValueError with a message, or a well-formed result" (finite values,
  probabilities in [0, 1], shapes, CV split invariants), no warning. Fixed 9 defects (D26):
  `expected_max_sharpe` NaN/inf for N > 2**53 (`isf`); BHY `c(m)` allocating m floats
  (Euler–Maclaurin beyond 1e6); underflow for tiny returns in `sharpe_ratio`, the moments and
  the Lo autocorrelations (exact power-of-two rescaling; wrong Sharpe, false zero
  volatility, `ZeroDivisionError`); overflow in `vectorized_backtest`, PBO built-in metrics,
  `random_signal_strategies` prices (also underflow) and `haircut_sharpe` log p.
- Validation: wide local runs (1 500–2 500 random examples per test, 7 seeds) until clean;
  each defect has a deterministic regression test in `test_input_validation.py` that fails
  on the old code (14 cases); references independent of the code: Newton/erfc normal
  quantiles for `expected_max_sharpe` at N up to 1e30, `math.fsum` and the published
  H(10^6) for `c(m)`, bit-exact scale invariance for the Sharpe statistics. Full gate green,
  1244 tests, coverage 100 %.
- Notes: Self-review: added the new errors to four `Raises` sections; extended the
  rescaling to `sharpe_ratio` and the Lo autocorrelations after checking accuracy, not only
  absence of errors, at 2**-520; pinned `seed=0` in the pre-existing "gaussian_returns vol
  overflow" case, which failed at random (~9 % of runs, no seed); capped PBO blocks / CPCV
  groups at 16 in the strategies (C(40, 20) exhausts memory) and opened M7.5 for an explicit
  limit. Remote CI unreadable (API refuses the renamed repository); Q2 updated.
- Next: M6.4 (release checklist), now unblocked.

## 2026-12-08 UTC — M6.6 Pre-release API consistency audit — done
- What: no backlog task was eligible (M6.4 depends on the blocked M6.3, see Q2; M7 waits
  for M6), so I added M6.6 for the API review the 2026-W49 retro left open. Checked all 31
  names in `quantskeptic.__all__`: signatures, units, docstring sections, sub-package
  `__all__` vs top level. One inconsistency: the Sharpe argument is `sharpe` in
  `annualize_sharpe` and `sr_annual` in `haircut_sharpe` vs `sharpe_ratio` elsewhere →
  Q3 (rename before v0.1.0, with the call sites it touches). No code change.
- Validation: introspection script over `__all__` (every function and class documents all
  its parameters and has References and Examples; sub-package exports ⊆ top level); grep of
  keyword call sites. The `haircut_sharpe` p-value underflow from the retro is already
  handled (log-space bound since M6.3a). Partial gate: ruff, `mypy
  --ignore-missing-imports`, 1202 tests + doctests without coverage.
- Notes: Self-review: corrected two citations in Q3 to what the code cites (Lo 2002
  "Time aggregation", AFML §7.4) and the list of call sites a rename touches (a keyword
  test table). Remote CI still unreadable: the API refuses `vqlentinn/quantskeptic` after
  the rename and this session cannot attach `valentinproux/quantskeptic`; same sandbox
  limits (no network, no stubs / pytest-cov / hypothesis).
- Next: nothing is unblocked until Q2 (M6.3 / M6.4) is answered; Q3 can be applied in one
  small task once answered.

## 2026-12-08 UTC — M6.3a Deterministic input-validation sweep — done
- What: split M6.3 (needs `hypothesis`) into M6.3a. Probed every public function with a
  catalog of bad values per argument; fixed the ~60 inputs that did not raise `ValueError`:
  new `as_float_array` (complex / non-numeric arrays), `check_bool`, strings rejected by
  `check_finite_float`, `mean`/`df`/`rho`/`skew`/`jump_prob` checks and overflow detection
  in the generators, overflow checks in `sharpe_ratio`, moments, `annualize_sharpe`,
  `sharpe_to_tstat` (now also used by `haircut_sharpe`); MinTRL uses `norm.isf(alpha)`. D25.
- Validation: `tests/test_input_validation.py` (238 cases): 105 fail on the old code; MinTRL
  tiny-alpha test checks the z² scaling against quantiles from an independent Newton solve
  on `math.erfc`; generator streams equal the raw NumPy draws. Partial gate: ruff, `mypy
  --ignore-missing-imports`, 1202 tests + doctests without coverage (no stubs, pytest-cov,
  hypothesis; no network). `tests/stats/test_multiple_testing.py` does not import hypothesis
  and now runs locally too (earlier sessions skipped it).
- Notes: Self-review: `check_finite_float("0.05")` parsed the string (found by the
  message test) → rejected strings, with a `cast` for mypy's unreachable check; removed
  `# type: ignore` comments from the test file; replaced an unverified A&S citation with an
  independent erfc computation. Remote CI unchecked (API refuses the renamed repo).
- Next: M6.4 still waits on M6.3 (hypothesis); M7 waits for M6.

## 2026-12-07 UTC — M6.5 `check_seed` rejects booleans (M6.3 blocked) — done
- What: M6.3 marked `[!]` (no `hypothesis` in the sandbox, no network); M6.4 depends on it,
  so I split the known input-validation defect from retro 2026-W49 into M6.5 and fixed it:
  `check_seed` (used by all six synthetic generators) now rejects `bool` / `numpy.bool_`.
- Validation: new tests (`True`, `False`, `np.bool_`) on `check_seed` and
  `gaussian_returns`; the `True`/`False` cases fail on the old code; `np.int64(7)` gives the
  same stream as `7`. Partial gate as above: ruff, mypy `--ignore-missing-imports`, full
  tests + doctests without coverage.
- Notes: Self-review: `np.bool_` was already rejected (not an `int` subclass), kept as a
  regression case. Remaining retro items (`haircut_sharpe` p-value underflow, argument
  names) left for M6.3 / the pre-release API review. Remote CI unchecked.
- Next: unblock M6.3 (enable package installs), then M6.4; M7 waits for M6.

## 2026-12-07 UTC — R2026-49.4 Independent Monte Carlo check of MinTRL — done
- What: `test_mintrl_monte_carlo_with_known_population_moments` (tests/stats/test_sharpe.py),
  two standardized-Gamma cases (skew −1, kurt 4.5, SR 0.1, SR* 0, α 5 %; skew +√2, kurt 6,
  SR 0.15, SR* 0.05, α 10 %) with MinTRL from the population moments, no PSR involved.
  METHODS §5 records the measured finite-sample size. Test-only: no CHANGELOG line.
- Validation: library MinTRL on 4e6 draws within 1.1 % of the population value; at
  T = ⌈MinTRL⌉ (20 000 reps) std(SR̂) within 0.8 % / 2.0 % of the moment SE (Gaussian SE
  would be 4.8 % / 11.3 % off); share SR̂ ≤ SR* 4.24 % vs 5 % and 11.4 % vs 9.9 %, an
  O(1/√T) normal-approximation error that shrinks with T (4.6 % at T = 1 140, 4.9 % at
  4 441). Mutation check: flipping the sign of g3 in the variance term fails the test.
- Notes: same sandbox limits (no stubs/pytest-cov/hypothesis: ruff, `mypy
  --ignore-missing-imports`, 958 tests + doctests without coverage); remote CI unchecked
  (repo moved to `valentinproux/quantskeptic`, API refused). Self-review: missing
  `numpy.typing` import in the test (caught at collection); checked margins at the
  committed seed rather than only pass/fail; tolerances justified from MC SE and 5 seeds.
- Next: M6.4 (release checklist); M6.3 still needs `hypothesis`.

## 2026-12-07 UTC — R2026-49.3 Quick experiment runs keep published results — done
- What: `experiments/{mining_noise,cv_leakage,dsr_calibration}.py`: `--out-dir` defaults to
  `None`; `_output_dir` picks `--out-dir`, else a new `tempfile.mkdtemp` for `--quick`, else
  `experiments/results/`. Docstrings and `--help` say so.
- Validation: one test per script runs `main(["--quick"])` with `RESULTS_DIR` redirected to a
  stand-in holding a "published" report and temp dirs under `tmp_path`: the stand-in is
  unchanged and the report lands in the temp dir; the three tests fail on the old scripts.
  Full local gate: 956 tests + doctests (same sandbox limits as above, CI unchecked).
- Notes: Self-review: my first scripted import insertion dropped the `from ...` import lines
  (caught by ruff F821) → re-inserted against the committed import blocks; tests redirect
  `RESULTS_DIR` rather than writing near the real results (ARCHITECTURE: tests stay in
  `tmp_path`). The three `_output_dir` copies are deliberate: the scripts are standalone.
- Next: R2026-49.4.

## 2026-12-07 UTC — R2026-49.2 Bias-corrected vs plug-in Sharpe moments — done
- What: decision D24 keeps the bias-corrected skewness/kurtosis; METHODS §3, docstrings of
  PSR / SE / MinTRL / DSR state it; the non-positive-variance error now names its cause.
  Tests: moments equal Joanes–Gill G1/G2 computed by hand; at T = 4 the error fires iff the
  term is ≤ 0, only when corrected g4 < 1 + g3², never for plug-in moments.
- Validation: Monte Carlo, 20 000 reps × 30 cells (Gaussian, t(5), skewed; T 6–250; SR 0.1,
  0.3): corrected moments give PSR size closer to 5 % in every cell (e.g. 11.2 % vs 13.2 %
  skewed T = 6), plug-in slightly lower SE RMSE; identical at T = 250. No output changes.
- Notes: same sandbox limits (no stubs/pytest-cov/hypothesis, CI unchecked). Self-review:
  the test comment claimed "a few tenths of a percent" failures at T = 4 — measured 3.7 % →
  corrected; removed an unverified claim about the authors' reference code from D24;
  rewrote the try/except test with `pytest.raises` (ruff PT017).
- Next: R2026-49.3.

## 2026-12-07 UTC — R2026-49.1 PBO tie handling on rounded data — done
- What: `probability_of_backtest_overfitting` treats scores within `1e-9 · max|score|` of an
  IS/OOS set as tied (new helper `_select_and_rank`); D23, METHODS §8, docstring, CHANGELOG.
- Validation: new exact-arithmetic CSCV reference (integer sums, Sharpe ranked by the
  rational `sign(s) s²/(nq − s²)`) on 0.001-grid returns: built-in and callable mean and
  Sharpe match it exactly on 25 matrices each (both tests fail on the old code); before the
  fix 41/200 mismatches for the mean. Same PBO and no slowdown on continuous data.
- Notes: remote CI unchecked (GitHub API refuses the renamed repo, no add_repo tool);
  sandbox still lacks stubs/pytest-cov/hypothesis → ruff, `mypy --ignore-missing-imports`,
  951 tests + doctests without coverage. Self-review: the first tie-count assertion tested
  the wrong parity of `2(N+1)w` and the Sharpe case had too few ties at 160 × 6 → fixed the
  parity, coarser grid (64 × 10) for Sharpe; added unit tests of the tolerance and of an
  all-zero set.
- Next: R2026-49.2.

## 2026-12-06 UTC — Weekly retro 2026-W49 — done
- What: audited the week's 30 commits (M1.1–M6.2c) with the 4b checklist; fixed four small
  issues in separate commits: datetime-unit mismatch in CV label times (`fix(cv)`),
  non-finite `sr_benchmark` / `annualize_sharpe` inputs (`fix(stats)`), input checks of
  `gaussian_returns` / `noise_strategies` (`fix(data)`), degradation-slope wording and
  report/README details (`docs`). New retro tasks R2026-49.1–4 at the top of M6.
- Validation: each fix has tests that fail on the old code; brute-force references for
  purging/CPCV/CSCV and a rerun of the mining-noise study reproduced the published numbers.
- Notes: review in `reviews/2026-W49.md`. The repository moved to
  `valentinproux/quantskeptic`; push works via redirect but the GitHub API (CI status) is
  refused for both names → remote CI unchecked again. Sandbox lacks pandas-/scipy-stubs,
  pytest-cov, hypothesis (no network): ran ruff, `mypy --ignore-missing-imports`, and
  pytest + doctests (947 passed) without coverage.
- Next: R2026-49.3, then R2026-49.4.

## 2026-12-05 UTC (session 2, on maintainer request) — M6.2c Report discussion and references — done
- What: `docs/report/report.md` §4 limitations (independent trials, DSR as probability,
  serial correlation, haircut bound, PBO in practice, label spans, synthetic scope), §5
  conclusion, 15 references; header and contents finalized; README link. ≈ 3 800 words.
- Validation: every number in §4–§5 traced to `experiments/results/*.md` (66 %, 0.727,
  8–10 %, PBO 5–95 % range 0.12–0.88); references checked against the docstrings and
  METHODS (no page numbers, as elsewhere in the repo).
- Notes: done on the maintainer's live request. Self-review: I first wrote the PBO range as
  "0.15 to 0.85" from memory → replaced with the table's 5 %–95 % bounds; fixed a dangling
  "§3 of this report" cross-reference.
- Next: M6.3 (hypothesis fuzzing pass) — needs `hypothesis`, not installable in this
  sandbox (no network); otherwise M6.4 (release checklist).

## 2026-12-05 UTC (session 2, on maintainer request) — M6.2b Report Monte Carlo section — done
- What: `docs/report/report.md` §3 "Monte Carlo validation": setup, table, figures and
  findings of the mining-noise, PSR/DSR calibration and CV-leakage studies.
- Validation: every number of the three report tables parsed and compared by script with
  `experiments/results/*.md` (all equal); DSR median range 0.47–0.53 checked by hand.
- Notes: done on the maintainer's live request. Self-review: a sentence said SR₀ "largely
  offsets" the correlation of the trials — SR₀ is in fact above the realized best Sharpe
  ratio at every N ≥ 100 → restated with the numbers and the consequence (conservative DSR).
- Next: M6.2c (limitations, conclusion, references).

## 2026-12-05 UTC (session 2, on maintainer request) — M6.2 split + M6.2a Report methods — done
- What: M6.2 (size L) split into M6.2a (intro + methods), M6.2b (Monte Carlo section),
  M6.2c (limitations, conclusion, references), M6.2 marked `[-]`. New
  `docs/report/report.md`: abstract, contents, §1 the problem, §2 methods (Sharpe
  inference, DSR, multiple testing, CSCV/PBO, purged CV, backtest convention); §3–§5
  placeholders.
- Validation: every equation compared symbol by symbol with METHODS §1–§13 (`T − 1`,
  non-excess kurtosis, per-period units, two-sided p-value, embargo rounding up).
- Notes: done on the maintainer's live request. Self-review: "best of N expected near
  σ√(2 ln N)" was wrong as a value (2.5σ exact vs 3.0σ for N = 100) → stated as the growth
  rate with the N = 100 value.
- Next: M6.2b (Monte Carlo section of the report).

## 2026-12-05 UTC (session 2, on maintainer request) — M6.1 Examples — done
- What: `examples/deflated_sharpe.py` (best of 100 noise variants vs one skilled strategy:
  same SR ≈ 1.4 and PSR ≈ 0.99, DSR 0.48 vs —, BHY haircut, MinTRL), `purged_cv_sklearn.py`
  (shuffled KFold 0.75 vs purged schemes ≈ 0.5, 5 CPCV paths), `pbo.py` (toy backtest; PBO
  0.62 on an IID market vs 0.18 on an AR(1) ρ = 0.2 market built from the same shocks).
  `tests/examples/test_examples.py` runs each script and checks its key numbers. README link.
- Validation: scripts run in < 2 s each; toy backtest numbers match the hand computation of
  METHODS §13 (turnover 0,1,0,2,1; net 0, −0.001, 0.02, −0.012, −0.031).
- Notes: sandbox limits as before; done on the maintainer's live request. Self-review: the
  first PBO example used ρ = 0.1, windows up to 100 and the same seed — both markets gave
  PBO ≈ 0.87, demonstrating nothing → windows 2..30 and ρ = 0.2 (seed 1 kept, not searched);
  added a comment that the OOS-on-IS slope is negative in both markets by construction.
- Next: M6.2 (technical report; size L → first split it into M tasks).

## 2026-12-05 UTC (session 2, on maintainer request) — M5.6 README "Why quantskeptic" — done
- What: README "Why quantskeptic" section (mining-noise figure and headline numbers),
  quickstarts "Leakage-free cross-validation" and "Backtest overfitting", "Experiments" table
  linking the three result files. Fourth task of the session, done because the maintainer
  asked live for more work to be pushed.
- Validation: every Python block of the README extracted and executed; printed outputs pasted
  verbatim (PSR/DSR block unchanged).
- Notes: same sandbox limits as M5.3. Self-review: my first CV snippet used `cv=5`, which is
  *unshuffled* K-fold in scikit-learn (accuracy 0.48, no visible leak) → explicit
  `KFold(5, shuffle=True)`; the single-market PBO (0.79) could read as a typical noise value
  → added the 50-market average (≈ 0.5) next to it.
- Next: M6.1 (`examples/` scripts). M5 is complete.

## 2026-12-05 ~night UTC (session 2) — M5.5 CV leakage experiment — done
- What: `experiments/cv_leakage.py` (`LeakageConfig`, `default_splitters`, `no_skill_data`,
  `run`, `summarize`, `main`); published table in `experiments/results/cv_leakage.md`;
  METHODS §12 paragraph, D22, CHANGELOG, README experiments row ✅.
  `tests/experiments/test_cv_leakage.py` (5 tests, `importorskip("sklearn")`).
- Validation: labels recomputed with an explicit loop over the same random stream; one cell
  recomputed with a direct `cross_val_score(PurgedKFold)`; reproducibility. Results (100
  reps, T = 2 000): shuffled KFold bias +0.000 (H = 1), +0.132 (H = 5), +0.227 (H = 20, matches
  the 0.729 of the M3.5 test study); all purged / contiguous / walk-forward schemes within
  ±0.003 (SE 0.001–0.003). Runtime 42 s.
- Notes: same sandbox limits as M5.3. Self-review: my draft reading claimed a "small but
  positive" bias for contiguous K-fold and unpurged walk-forward; 100 replications show none
  measurable → reworded (the leak is real but too small at this fold size), recorded in D22;
  raised replications 30 → 100 (cheap) so that SEs are ≤ 0.003.
- Next: M5.6 (README "Why quantskeptic" section with the mining-noise figure).

## 2026-12-05 ~night UTC (session 2) — M5.4 DSR calibration experiment — done
- What: `experiments/dsr_calibration.py` (`Scenario`, `CalibrationConfig`, `simulate`,
  `expected_psr_rate`, `wilson_interval`, `run`, `summarize`, `main`); published table in
  `experiments/results/dsr_calibration.md`; METHODS §7 paragraph, D21, CHANGELOG.
  `tests/experiments/test_dsr_calibration.py` (10 tests).
- Validation: Wilson interval against Newcombe (1998) Table I (0/10, 81/263); AR(1) Sharpe
  variance factor (1 + ρ)/(1 − ρ) = 3 at ρ = 0.5 by Monte Carlo (±12 %, 4 SE); PSR size
  Gaussian 5 % and AR(1) ρ = 0.5 17.1 % by Monte Carlo (2 000 reps). Results: PSR size
  4.1–5.3 % under IID Gaussian / t(5) / skewed, 8.0–10.1 % under AR(1) ρ = 0.2 (theory
  9.0 %); DSR > 0.95 in 0–0.4 % of cases for N = 10, 100, median ≈ 0.5. Runtime 73 s.
- Notes: same sandbox limits as M5.3. Self-review: Gaussian PSR cells came out at 4.1–4.3 %
  (CI excluding 5 % at T = 1000) → checked the library independently on 2 × 20 000 reps
  (5.0 %, 5.4 %): sampling noise, documented in the report instead of re-seeding; the Wilson
  upper bound at p = 1 was 0.99999… (test caught it) → clamped; normal-approximation
  intervals were degenerate at 0 → switched to Wilson.
- Next: M5.5 (CV leakage experiment).

## 2026-12-05 ~night UTC (session 2) — M5.3 Mining-noise experiment — done
- What: `experiments/mining_noise.py` (`MiningNoiseConfig`, `run`, `summarize`, `plot`,
  `main`, `--quick`); published run in `experiments/results/mining_noise.md` +
  `mining_noise_sharpe.png` + `mining_noise_diagnostics.png`; METHODS §13 paragraph, D20,
  CHANGELOG. New `tests/experiments/test_mining_noise.py` (11 tests, script loaded by path).
- Validation: one market recomputed independently with the library calls (argmax, PSR, DSR,
  PBO); nested-search invariant (best IS Sharpe non-decreasing in N), DSR = PSR at N = 1;
  seeds per market independent of the number of markets. Results (50 markets): best IS
  annualized SR 0.53 → 0.99 for N = 10 → 1000, OOS ≈ 0 (−0.09..0.02), naive PSR > 0.95 in
  4 % (N = 1, ≈ α as expected) → 66 % (N = 1000), DSR > 0.95 in 0 % for N ≥ 10, PBO 0.48–0.53.
  Runtime 82–88 s (< 2 min).
- Notes: same sandbox limits as M4.4 (no network: local gate = ruff + format + mypy strict
  `--ignore-missing-imports` + pytest/doctests with `PYTHONPATH=src`; GitHub API refuses the
  repository, remote CI unchecked; `git push` works). Self-review: a hard-coded reading of
  the table ("SR₀ exceeds the best IS Sharpe") was not guaranteed by the data → reworded;
  "-0.00" printed for tiny negatives → fixed and tested; legend overlapped the boxes →
  moved; removed `type: ignore` comments from the new tests.
- Next: M5.4 (DSR calibration experiment).

## 2026-12-05 ~night UTC — M5.2 Random signal strategies — done
- What: `random_signal_strategies(asset_returns, n_strategies, min_window=2, max_window=100,
  cost_bps=0.0, seed=None)` in `data/synthetic.py` (MA crossovers on the compounded price,
  window pairs without replacement, run through `vectorized_backtest`); exported at
  `quantskeptic.data` and top level; METHODS §13 paragraph + D19. 21 new tests.
- Validation: hand-computed crossover (windows 2/3, with and without costs); closed form on
  a constant +1 % market (0 until `slow`, then exactly 1 %); with all 10 pairs of windows
  2..6 the columns are exactly the 10 strategies of an independent pandas `rolling`
  reference; no look-ahead (returns after `t` replaced, 4 cut points); zero-mean market:
  t-statistic of the average return over 40 IID markets |t| < 4; costs only lower returns.
  Line coverage 100 % (`trace`). 1 000 strategies × 2 000 periods in 0.03 s.
- Notes: same sandbox limits as M4.4. Self-review: my uniqueness assertion was wrong —
  distinct window pairs can trade identically (80/100 unique columns on T = 250) → removed
  and documented in the docstring/D19 (relevant for PBO ties, which use average ranks);
  fixed a wrong pair count (C(8, 2) = 28) in the invalid-input test.
- Next: M5.3 (mining-noise experiment).

## 2026-12-05 ~night UTC — M5.1 Vectorized backtester — done
- What: new module `backtest/vectorized.py` with `vectorized_backtest(positions,
  asset_returns, cost_bps=0.0)` → frozen `BacktestResult(gross_returns, net_returns,
  turnover, costs)`; exported at `quantskeptic.backtest` and top level; `test_api` covers the
  module; METHODS §13 (new) + D18; README backtesting row ✅. 34 new tests.
- Validation: two hand-computed examples (1 and 2 assets, with costs); equals an
  independent pandas `shift`/`diff` formulation on a 250 × 4 random panel (rtol 1e-12);
  properties: zero positions ⇒ zero, costs = bps·1e-4·turnover and net = gross − costs,
  replacing/shuffling returns after `t` leaves P&L up to `t` unchanged (4 cut points),
  moving the position at `t` changes gross from `t + 1` only and turnover at `t`, `t + 1`
  only, portfolio = sum of single-asset backtests, linear in positions. Line coverage 100 %.
- Notes: same sandbox limits as M4.4. Deviation from the backlog name: `backtest` shadowed
  the `quantskeptic.backtest` sub-package (`import quantskeptic.backtest as bt` gave the
  function) → `vectorized_backtest` (D18). Self-review: found and fixed that name clash;
  a doctest printed `np.float64(...)` reprs; dropped unnecessary `type: ignore` comments from
  the new tests (mypy does not check `tests/`).
- Next: M5.2 (`random_signal_strategies`).

## 2026-12-05 ~night UTC — M4.4 Vectorized PBO — done
- What: `probability_of_backtest_overfitting` computes the built-in metrics from per-block
  statistics (parallel variance decomposition, block max|r| for the zero-volatility rule)
  over bounded-memory chunks of combinations, with vectorized ranking; callable metrics keep
  the row-wise call. METHODS §8 + D17, CHANGELOG. 17 new tests; 2 M4.3 tests adapted (D17).
- Validation: 2 000 × 200, S = 16: 22.4 s → 0.36 s (Sharpe), 6.7 s → 0.05 s (mean) locally;
  plain-loop reference equality kept on the 10 existing configurations plus S = 12 with
  remainder rows, duplicated columns (exact ties, integer average ranks) and |mean|/std ~ 1e6
  (rel. error 6e-11 vs 1e-4 for a one-pass formula); results independent of the chunk size
  (1 combination per chunk, uneven chunks) for all 3 metric kinds. `pbo.py` line coverage
  100 % (`trace`).
- Notes: sandbox has no network: no `uv sync`, no pytest-cov/hypothesis/stubs (local gate =
  ruff + mypy strict `--ignore-missing-imports` + pytest/doctests, all green); GitHub API
  still refuses the repository (renamed/transferred redirect), remote CI unchecked; `git
  push` works. Self-review: a new test caught that my first version (sums of squares
  centred by the global column mean) did not detect a column flat on one half at a level
  far from the global mean → switched to the per-block decomposition and added a test over
  4 levels; documented the built-in-vs-callable speed in the docstring; tolerance of the
  stress test justified by measurement.
- Next: M5.1 (`backtest/vectorized.py`). M4 is complete.

## 2026-12-04 ~night UTC — M4.3 Custom metric callable in PBO — done
- What: `probability_of_backtest_overfitting(..., metric=callable)` alongside `"sharpe"` /
  `"mean"`: the callable gets a copy of the `(rows, N)` IS/OOS block in time order and
  returns `N` finite scores (shape and finiteness validated); docstring example; METHODS §8
  + D16. 19 new tests.
- Validation: callable mean / Sharpe reproduce the built-in metrics (identical / rel
  1e-12); a column-by-column reference (callable applied to one column at a time) agrees for
  a path-dependent max-drawdown metric, a quantile and the total return on 2 configurations
  each; recorded calls show 2 calls per combination, rows strictly in time order, IS ∪ OOS =
  kept rows; a mutating metric leaves results unchanged; total-return metric with a fixed
  selection gives the closed-form degradation slope −1. Module line coverage 100 % (`trace`).
- Notes: same sandbox limits as the previous entries. Self-review: an equality assertion on
  dataclasses holding arrays would have raised instead of comparing → explicit field
  checks; a confusing docstring example replaced by a doctest; documented that `prob_loss`
  is a loss probability only for metrics with break-even 0.
- Next: M4.4 (vectorized PBO performance vs naive reference).

## 2026-12-04 ~night UTC — M4.2 Performance degradation regression — done
- What: `degradation_regression(result: PBOResult)` → frozen `DegradationResult(slope,
  intercept, r_squared, n_points)` in `overfitting/pbo.py`, exported at
  `quantskeptic.overfitting` and top level; METHODS §8 degradation paragraph + D15; README
  overfitting row ✅. 12 new tests.
- Validation: hand example (β = 0.5, α = 1, R² = 0.25); equals `scipy.stats.linregress` on
  3 PBO results (rel 1e-10); closed form β = −1, α = 2 μ_full, R² = 1 for the mean metric
  with a fixed selection; under noise the 40-seed mean β < −0.3 (measured mean −0.64,
  sd 0.33 over 300 seeds). Module line coverage 100 % (`trace`).
- Notes: same sandbox limits as the previous entry. Self-review: my first noise test
  asserted β < 0 for every matrix and failed (one seed gave +0.02) — the degradation holds
  only on average, so the test now checks a 40-seed mean and METHODS says β is a diagnostic,
  not a test; replaced unverifiable paper section numbers in the PBO docstrings by section
  titles.
- Next: M4.3 (custom metric callable in PBO).

## 2026-12-04 ~night UTC — M4.1 Probability of Backtest Overfitting — done
- What: new module `overfitting/pbo.py` with `probability_of_backtest_overfitting(perf_matrix,
  n_blocks=16, metric="sharpe" | "mean")` → frozen `PBOResult` (pbo, logits, relative ranks,
  selected column, IS/OOS performance of `n*`, prob_loss, n_blocks, n_dropped,
  `n_combinations`); exported at `quantskeptic.overfitting` and top level; `test_api` covers
  the module; METHODS §8 details + D14. 42 new tests.
- Validation: two hand-computed examples (mean and Sharpe metrics); equals a plain-loop
  reference written from the paper (hand-counted average ranks) on 10 configurations incl.
  remainder rows; closed-form null expectation `E[PBO] = ⌊(N+1)/2⌋/N` checked by Monte
  Carlo for N = 2..5 (300 seeds each, observed deviation ≤ 0.028, se ≤ 0.020); chi-square
  test that the OOS rank of `n*` is uniform under noise; acceptance: noise PBO = 0.44
  (S = 16, 12 870 combinations), strong single edge PBO = 0.00. Module line coverage 100 %
  (`trace`). Slowest test 2.4 s (naive loop; M4.4 will vectorize).
- Notes: same sandbox limits — no PyPI/stubs/pytest-cov (local gate = ruff + mypy strict
  `--ignore-missing-imports` + pytest/doctests), GitHub API still refuses the repository
  (renamed/transferred redirect), remote CI unchecked; `git push` works. Self-review: replaced
  per-combination `scipy.stats.rankdata` by a direct count (same average rank, 40 % faster);
  test-comment Monte Carlo numbers re-measured on the exact setting instead of a pilot guess;
  removed an unneeded `type: ignore` by typing the parametrized metric.
- Next: M4.2 (`degradation_regression`).

## 2026-12-04 ~night UTC — M3.5 Leakage demonstration test — done
- What: `tests/cv/test_leakage.py`: three persistent AR(1) features (ρ = 0.99), labels =
  sign of the forward 20-bar sum of an independent white-noise series (true accuracy 50 %,
  labels overlapping by 19 bars), 1-nearest-neighbour classifier, 4 fixed seeds × T = 2 000.
  Shuffled `KFold` > 0.65 (got 0.736); `PurgedKFold` (embargo 1 %) and
  `CombinatorialPurgedCV(6, 2)` in (0.42, 0.58) (got 0.517, 0.519); gap > 0.15. README
  cross-validation row marked ✅ (M3 complete).
- Validation: bands justified by a 30-seed Monte Carlo study of the exact setting (shuffled
  mean 0.729 / sd 0.020; purged 0.495 / 0.036; CPCV 0.496 / 0.028): every band is ≥ 4 sd of
  the 4-seed average. Runtime ≈ 2 s. scikit-learn via `pytest.importorskip` (allowed).
- Notes: a first design (2 features ρ = 0.99, 10-bar labels) only inflated to ≈ 0.57, too
  close to chance for a robust test, so persistence/overlap were increased. Same sandbox
  limits (no PyPI, GitHub API refused). Self-review: fixed a wrong comment on t1 clipping;
  added the CPCV case and its own MC numbers to the tolerance comment.
- Next: M4.1 (`probability_of_backtest_overfitting`). M3 is complete.

## 2026-12-04 ~night UTC — M3.4 CPCV path reconstruction — done
- What: `CombinatorialPurgedCV.get_n_paths()`, `.paths()` (`(N, φ)` split indices) and
  `.assemble_paths(predictions)` (`(T, φ, ...)` array, T inferred and every entry's length
  checked); METHODS §11 + D13. 33 new tests.
- Validation: AFML fig. 12.2 assignment for N = 6, k = 2 (S1..S15, 5 paths); every
  (split, test group) pair used on exactly one path for 6 (N, k); identity predictions (test
  positions) reassemble to `arange(T)` on every path for 5 configs incl. N = 10, k = 5
  (252 splits); assembled values come from the assigned split and from a split that did not
  train on the observation (with purging + embargo); end-to-end sklearn LinearRegression on a
  noiseless target reproduces `y` on all 5 paths. Module line coverage 100 % (`trace`).
- Notes: same sandbox limits (no PyPI, GitHub API refused — repository renamed/transferred?).
  Self-review: an inconsistent total row count was reported against split 0 (misleading) →
  separate total check; `np.result_type(*arrays)` is capped at 32 args on NumPy 1.x
  (supported, `numpy>=1.26`) → pairwise `np.promote_types`, tested with 252 splits.
- Next: M3.5 (leakage demonstration test).

## 2026-12-04 ~night UTC — M3.3 CombinatorialPurgedCV — done
- What: new module `cv/combinatorial.py` with `CombinatorialPurgedCV(n_groups=6,
  n_test_groups=2, t1=None, embargo=0.0)` (`split`, `get_n_splits`), reusing the private
  purging helpers of `cv/_purging.py`; exported at `quantskeptic.cv` and top level;
  `tests/test_api.py` covers the module; METHODS §11 details + D12. 107 new tests.
- Validation: AFML §12.4.1 example (N = 6, k = 2 → 15 splits, every observation tested
  φ = 5 times); C(N, k) splits and C(N−1, k−1) tests per group on 6 (N, k); equals a
  brute-force loop reference written from METHODS §10–11 on 30 random configurations
  (random N, k, spans, embargo); `k = 1` equals `PurgedKFold`; adjacent test groups equal
  purging the merged block; no train/test span overlap; two hand examples (with and without
  embargo); tz-aware DatetimeIndex agrees with integer index; `cross_val_score` /
  `GridSearchCV` integration. Line coverage of the new module 100 % (stdlib `trace`).
- Notes: purging/embargo per test group (not one span over all test groups, which would
  purge the training groups lying between them) — D12. Same sandbox limits: no PyPI (local
  gate = ruff + mypy strict `--ignore-missing-imports` + pytest/doctests, no pytest-cov /
  hypothesis); the GitHub API now answers that the repository was **renamed or
  transferred** (numeric-ID redirect refused by the proxy), so remote CI is again unchecked
  — please check the Actions tab and whether the repository name changed. Self-review:
  rewrote a garbled hand-example test into two explicit ones (with/without embargo); fixed a
  test comparing NumPy arrays to lists; no code issue found.
- Next: M3.4 (CPCV path reconstruction).

## 2026-12-03 ~night UTC — M3.2 WalkForwardSplit — done
- What: new module `cv/walk_forward.py` with `WalkForwardSplit(n_splits, train_size=None,
  test_size=None, gap=0, expanding=True, t1=None)`; purging helpers moved from `purged.py`
  to private `cv/_purging.py` (+ `_check_x_matches_t1`), no behaviour change for
  `PurgedKFold`; exported; ARCHITECTURE layout updated. 70 new tests.
- Validation: equals sklearn `TimeSeriesSplit` (expanding, 6 configs incl. gap) and
  `TimeSeriesSplit(max_train_size=...)` (rolling, 3 configs); equals a brute-force loop
  reference on 30 random configs with random label spans (incl. folds emptied by purging);
  hand examples (expanding + gap, rolling, 3-bar labels); purging agrees with
  `PurgedKFold` on tz-aware business days; `cross_val_score` integration.
- Notes: `train_size` only for rolling windows and never larger than the first fold's past
  (D11). Same sandbox limits (no PyPI, no GitHub API → remote CI unchecked; please check
  the Actions tab). Self-review: fixed two test configurations that asked for impossible
  window sizes; no code issue found.
- Next: M3.3 (`CombinatorialPurgedCV`).

## 2026-12-03 ~night UTC — M3.1 PurgedKFold — done
- What: new module `cv/purged.py` with `PurgedKFold(n_splits, t1=None, embargo=0.0)`
  (`split`, `get_n_splits`) and private `_label_times` / `_purged_train_indices` (reusable by
  M3.2/M3.3); exported at `quantskeptic.cv` and top level; `tests/test_api.py` now covers
  `quantskeptic.cv`. 123 new tests.
- Validation: hand-computed 10-observation example (2-bar labels, 10 % embargo); equality
  with a brute-force loop reference written from METHODS §10 on 40 random span sets (+ tied
  start times); no train/test span overlap (40 random cases); embargo removes exactly
  `ceil(embargo·T)` following observations; equals `np.array_split` and sklearn
  `KFold(shuffle=False)` without t1/embargo; DatetimeIndex (naive, tz-aware, irregular)
  agrees with integer index; `cross_val_score` and `GridSearchCV` integration.
- Notes: argument named `x` (ruff N803), ceil vs AFML's truncation, empty training fold
  raises (D10). Same sandbox limits as M2.2 (no PyPI, no GitHub API → remote CI unchecked).
  Self-review: tests caught integers silently read as datetimes (now rejected by dtype);
  removed an unreachable duplicate type check; added the tied-`t0` case.
- Next: M3.2 (`WalkForwardSplit`).

## 2026-12-03 ~night UTC — M2.2 Sharpe haircut (Harvey & Liu 2015) — done
- What: `sharpe_to_tstat`, `tstat_to_pvalue`, `haircut_sharpe(sr_annual, years, n_tests,
  method, other_pvalues=None)` → frozen `HaircutSharpeResult` in `stats/multiple_testing.py`;
  exported. 79 new tests (incl. the paper's six-p-value example for `adjust_pvalues`).
- Validation: paper example (SR 0.75, 20 y → p 0.0008; independence p_M 0.15 → HSR 0.32)
  reproduced; Bonferroni pipeline equals an independent stdlib `NormalDist` pipeline (rel
  1e-9) for 4 methods × 5 cases; joint adjustment with `other_pvalues` equals
  `adjust_pvalues` and never exceeds the no-information bound (200 random cases); Monte
  Carlo FWER of the Bonferroni haircut on 20 noise strategies (2 000 reps) ≈ 4.88 %;
  log-space path checked against the Mills-ratio asymptote for t = 54.8.
- Notes: paper's Holm/BHY use an HLZ-model simulation of the other tests → not implemented;
  conservative bound instead (D9, question Q1). Paper's BHY example leaves the largest
  p-value unadjusted, we keep BY/scipy (D9). Sandbox: no PyPI and the GitHub API refused
  this repo (proxy: "numeric-ID path / renamed repo"), so remote CI could not be checked;
  local gate = ruff + mypy strict `--ignore-missing-imports` + pytest/doctests with
  `PYTHONPATH=src` (no coverage measurement). Self-review: removed `# noqa`/`# type: ignore`
  from the first test draft (typed method list instead), fixed a wrong hand value (BHY rank
  5), avoided `1 − p/2` cancellation in the stdlib reference, `years` errors now name
  `years`.
- Next: M3.1 (`PurgedKFold`).

## 2026-12-02 ~06:35 UTC — M2.1 Multiple-testing p-value adjustment — done
- What: new module `stats/multiple_testing.py` with `adjust_pvalues(pvalues, method)`,
  methods `"bonferroni" | "holm" | "bh" | "bhy"`; exported; added to `tests/test_api.py`.
  38 new tests.
- Validation: BH/BHY equal `scipy.stats.false_discovery_control` (bh/by) to 1e-12 on 200
  random vectors (ties, 0/1 bounds, m = 1..39); all four methods reproduce the papers'
  rejection procedures (sequential Holm, BH step-up) at 5 alpha levels; hand-computed
  values; Monte Carlo under the global null (m = 20, 4 000 reps): Bonferroni/Holm FWER
  4.88 %, BH 5 %, BHY 5 %/c(20). Mutation check: breaking Holm's running max or c(m)
  fails 13 tests.
- Notes: property tests use seeded random vectors instead of hypothesis (not installable
  locally; M6.3 will add hypothesis). `method` has no default (explicit FWER vs FDR
  choice; matches the backlog signature). Self-review: removed the initial default
  `method="holm"`, dropped a vacuous test, fixed a mypy `no-any-return`.
- Next: M2.2 (`sharpe_to_tstat`, `tstat_to_pvalue`, `haircut_sharpe`).

## 2026-12-02 ~06:15 UTC — M1.7 Top-level API review for M1 — done
- What: new `tests/test_api.py` (40 tests): top-level `__all__` = union of sub-package
  `__all__`; every module export reaches its sub-package and the top level as the same
  object; no private/acronym exports; every public function has Parameters / Returns /
  References / Examples sections, a `>>>` example and full annotations; public classes
  document their Attributes. Added the missing References to `gaussian_returns` and
  `noise_strategies`. README quickstart rewritten (SE, PSR, MinTRL, DSR on 200 noise
  strategies) with its real output.
- Validation: the quickstart was run as-is and its printed output pasted; doctests already
  run in the gate (`--doctest-modules src`).
- Notes: `gaussian_returns` / `noise_strategies` validate `n_obs` less strictly than the
  M1.4 generators (no integer check) — left unchanged (behavior change), covered by M6.3.
  Self-review: dropped a home-made `__all__` sort check that duplicated ruff RUF022.
- Next: M2.1 (`adjust_pvalues`).

## 2026-12-02 ~05:55 UTC — M1.6 Deflated Sharpe Ratio — done
- What: `deflated_sharpe_ratio(returns, n_trials, sr_variance)`,
  `deflated_sharpe_ratio_from_trials(trial_returns)` → frozen `DeflatedSharpeResult`
  (+ private `_deflated_sharpe_from_moments`) in `stats/deflated.py`; exported. 29 new tests.
- Validation: paper example (N = 100, V = 1/2 ann., SR = 2.5 ann., T = 1250, skew −3,
  kurt 10) reproduces G. Marti's public implementation to 1e-16 (0.89967234849777633,
  252 days) and the paper's ~0.9004 (250 days, value as cited — PDF not reachable);
  hand formula with stdlib `NormalDist` + NumPy moments (rel 1e-9); Monte Carlo: N = 1
  calibrated at 5 % (2 000 reps), N = 100 conservative (P(DSR > 0.95) ≤ 2 %, median ≈ 0.5)
  while the undeflated PSR of the best trial exceeds 0.95 in most reps; edge detection
  among 49 noise columns.
- Notes: METHODS §7's "P(DSR > 0.95) ≈ 5 % on noise" was wrong for N > 1 (DSR benchmarks
  against E[max], so it is conservative) → corrected spec, DECISIONS D8 (also: dataclass
  result, `ddof = 1` for V). README feature table updated (M1.1–M1.6 rows were stale).
  Same sandbox limits (no PyPI): local gate = ruff + mypy strict `--ignore-missing-imports`
  + pytest/doctests with `PYTHONPATH=src`; remote CI authoritative. Self-review: replaced a
  `# type: ignore` in the frozen-dataclass test, fixed a doctest using an unimported name.
- Next: M1.7 (top-level API review for M1).

## 2026-12-02 ~00:45 UTC — M1.5 Expected maximum Sharpe ratio — done
- What: new module `stats/deflated.py` with `expected_max_sharpe(n_trials, sr_variance)`;
  exported at `quantskeptic.stats` and top level. 24 new tests.
- Validation: exact `E[max of N normals]` by numerical integration (reference checked
  against 1/sqrt(pi) and 3/(2 sqrt(pi)) for N = 2, 3); Monte Carlo with 4 000 replications;
  hand value for N = 100 recomputed with `statistics.NormalDist` (independent of scipy);
  end-to-end check on the best Sharpe of 50 noise strategies (300 reps, within 5 %).
- Notes: the formula is +2.33 % above the exact value at N = 10, so the backlog's 2 %
  acceptance is unattainable → per-N tolerances, DECISIONS D7, METHODS §6 note. Integer
  `n_trials` only for now (fractional effective N → M7.4). Self-review: corrected a wrong
  hand-computed quantile in a test (2.679782 → 2.680210), removed a `# type: ignore`.
- Next: M1.6 (DSR).

## 2026-12-02 ~00:25 UTC — M1.4 Synthetic fat-tailed, autocorrelated and skewed returns — done
- What: `student_t_returns(n_obs, df, mean, vol)`, `ar1_returns(n_obs, rho, mean, vol)`,
  `skewed_returns(n_obs, skew, mean, vol, jump_prob=0.05)` in `data/synthetic.py` (+ private
  `_check_n_obs_and_vol`, `_skew_mixture_parameters`); exported. 45 new tests.
- Validation: t — standardized to unit variance, sample excess kurtosis vs scipy's
  `t.stats(10, moments="k") = 1` (tol 0.2 ≈ 5 MC sigma at n = 500k); AR(1) — bit-for-bit vs
  the explicit recursion, rho^1 / rho^2 autocorrelations on 400k obs, stationary start checked
  over 20k two-point paths; mixture — closed-form (mean, vol, skew) recovered by numerical
  integration of the density (rel 1e-6) over 13 (skew, p) cases, plus sample moments on 1e6 obs.
- Notes: skewness via a jump mixture (not a skew-normal) because its moments are closed form
  and it models crash risk; kurtosis is then implied by (skew, jump_prob) — documented.
  Attainable |skew| < (1 − 2p)/sqrt(p(1 − p)) (~4.13 at p = 0.05). `ar1_returns` uses
  `scipy.signal.lfilter` (runtime dep already). No hypothesis locally (same sandbox limits).
  Self-review: replaced a `pytest.skip` (forbidden) by a filtered parametrization and a
  `# type: ignore` by `dict[str, Any]`; added NaN-parameter cases.
- Next: M1.5.

## 2026-12-02 ~00:00 UTC — M1.8 Robust zero-volatility check — done
- What: `sharpe_ratio` treats `std <= 1000 * eps * max|r|` as zero volatility (private
  `_is_zero_volatility`, constant `_ZERO_VOLATILITY_RTOL`); all Sharpe functions inherit it.
  27 new tests (6 constants × 6 functions incl. PSR, SE, MinTRL, Lo; scale invariance;
  tiny-but-real volatility unaffected).
- Validation: measured the floating-point std of constant series directly with NumPy
  (n = 2..1e6, |c| in [1e-8, 1e2]): worst case ~2.9 eps · |c|, so 1000 eps is a ~300x
  margin; the new tests fail on the previous code (25 failures) and pass now; regular data
  gives bit-identical results.
- Notes: same sandbox limits as before (no PyPI, empty `.venv`): local gate = ruff + mypy
  strict `--ignore-missing-imports` + pytest/doctests with `PYTHONPATH=src` (no hypothesis,
  no pytest-cov); remote CI is the authoritative gate. Self-review: replaced a
  `# type: ignore` in the new test with a proper `Callable` annotation; fixed docstring mood.
- Next: M1.4.

## 2026-12-01 ~01:35 UTC — M1.3 Lo (2002) annualization — done
- What: `annualize_sharpe_lo(returns, periods_per_year, max_lag=None)` with private `_eta`
  and `_autocorrelations` in `stats/sharpe.py`; exported. 20 new tests.
- Validation: `_eta(q, 0) = sqrt(q)`; `_eta` vs the AR(1) geometric-sum closed form
  (rel 1e-12); Monte Carlo: Lo estimate vs the realized Sharpe of non-overlapping 12-period
  sums of a 240k-obs AR(1) (rho = 0.4) agree within ~0.2 % across 4 seeds (test tol 6 %),
  while the IID rule is ~48 % too high; sign of the adjustment for rho = ±0.3.
- Notes: Lo (2002) table values not reproduced (paper not accessible in the sandbox); the
  AR(1) closed form stands in. `periods_per_year` must be an integer here (unlike
  `annualize_sharpe`). Found a pre-existing bug: `sharpe_ratio([0.01] * 20)` returns ~5.6e15
  (floating-point std ~1.8e-18 is not exactly 0) → new task **M1.8**, placed next.
  Self-review: added truncation and bool/float-argument tests, justified tolerances.
- Next: M1.8, then M1.4.

## 2026-12-01 ~01:10 UTC — M1.2 Minimum Track Record Length — done
- What: `minimum_track_record_length(returns, sr_benchmark, alpha)` in `stats/sharpe.py`;
  PSR now delegates to private `_psr_from_moments` (reused for the MinTRL check and later DSR).
- Validation: closed form from sample moments; hand-computed Gaussian value (272.9071 for
  SR = 0.1, alpha = 5 %); PSR at T = MinTRL equals 1 − alpha to 1e-9 for three
  (SR*, alpha) pairs on skewed data; agreement with a `brentq` root of PSR(T) = 0.95.
- Notes: decision D6 (SR̂ ≤ SR* → `inf`). Equation numbers of the 2012 paper not
  verified (no paper access in the sandbox), so the docstring cites the section only.
  Same sandbox limits as M1.1 (no PyPI); remote CI checked after push.
  Self-review: fixed a wrong hand-computed constant in a test; added NaN-alpha case.
- Next: M1.3.

## 2026-12-01 ~00:50 UTC — M1.1 Sharpe standard error — done
- What: `sharpe_std_error` in `stats/sharpe.py` (+ private `_sharpe_moments`,
  `_sharpe_variance_term`); PSR refactored to `Phi((SR - SR*) / sharpe_std_error)`;
  exported at `quantskeptic.stats` and top level. 10 new tests.
- Validation: hand formula from sample moments (rel 1e-12); Lo (2002) Gaussian closed form
  on 50k obs; Monte Carlo on 2 000 Gaussian samples (mean SE vs empirical std of SR-hat,
  ~3 % apart, tol 10 %) and on shifted-exponential returns (skew 2, kurt 9: Mertens SE within
  5 % of empirical and closer than the Gaussian formula).
- Notes: sandbox could not reach PyPI (proxy 403), so `pandas-stubs`, `scipy-stubs`,
  `pytest-cov`, `hypothesis` were not installable locally: local gate = ruff + mypy
  (`--ignore-missing-imports` for the stub errors only) + pytest without coverage, line
  coverage checked with stdlib `trace`; remote CI is the authoritative full gate and was
  checked after push. Degenerate check now `not term > 0` (also rejects NaN).
  Self-review: fixed an unverifiable equation-number citation; added PSR identity test.
- Next: M1.2.

## 2026-11-30 — M0 Project setup — done
- What: packaging, CI, quality gate (`scripts/check.sh`), validation helpers,
  `sharpe_ratio`, `annualize_sharpe`, `probabilistic_sharpe_ratio`, synthetic Gaussian
  returns and noise strategies, with tests. Framing docs: VISION, ARCHITECTURE, METHODS,
  BACKLOG, CLAUDE.md.
- Validation: PSR checked against the closed form; synthetic moments on large samples.
- Notes: autonomous sessions start with M1.1.
- Next: M1.1.
