"""Selection-bias-adjusted Sharpe ratio statistics (Bailey & López de Prado 2014)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

from quantskeptic._validation import (
    ReturnsLike,
    ReturnsMatrixLike,
    SeedLike,
    as_returns_array,
    as_returns_matrix,
    check_finite_float,
    check_int,
    check_seed,
)
from quantskeptic.stats._clustering import optimal_number_of_clusters
from quantskeptic.stats.sharpe import (
    _STD_ERROR_MIN_OBS,
    _ZERO_VOLATILITY_RTOL,
    SharpeStdErrorMethod,
    _check_std_error_method,
    _psr_of_returns,
    sharpe_ratio,
)

__all__ = [
    "DeflatedSharpeResult",
    "deflated_sharpe_ratio",
    "deflated_sharpe_ratio_from_trials",
    "effective_number_of_trials",
    "expected_max_sharpe",
    "minimum_backtest_length",
]

EffectiveTrialsMethod = Literal["galwey", "li_ji", "nyholt", "onc"]
_EFFECTIVE_METHODS: tuple[str, ...] = ("galwey", "li_ji", "nyholt", "onc")
# Eigenvalues of a correlation matrix carry rounding errors of order M * eps; 1e-9 * M is a
# ~1e6 margin while far below any meaningful fractional part.
_LI_JI_INTEGER_TOL = 1e-9


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Compute the expected maximum Sharpe ratio over ``n_trials`` no-skill trials.

    Approximation used by the Deflated Sharpe Ratio for the expected maximum of
    ``N`` independent estimated Sharpe ratios whose true value is 0 and whose variance
    across trials is ``V``:

    ``SR_0 = sqrt(V) * ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)))``

    with ``gamma`` the Euler–Mascheroni constant and ``Phi^-1`` the standard normal
    quantile function. ``SR_0`` is the benchmark the best of ``N`` trials must beat to
    show skill beyond selection bias (it is the ``SR*`` of the DSR).

    The formula is an asymptotic (extreme-value) approximation of ``E[max of N
    normals]``. Against the exact value it is about +2.5 % high for ``N`` in 5–10,
    +0.9 % at ``N = 100``, +0.4 % at ``N = 1000``, and -7.9 % at ``N = 2``;
    it is returned as published so that DSR values match the paper.

    Parameters
    ----------
    n_trials : int
        Number of (effectively) independent trials ``N`` (>= 1). For ``N = 1`` there is
        no selection, and 0 (the mean of a single no-skill trial) is returned.
    sr_variance : float
        Variance ``V`` of the estimated Sharpe ratios across trials (>= 0), in squared
        Sharpe units. The result is in the same (per-period or annualized) units as
        ``sqrt(V)``.

    Returns
    -------
    float
        Expected maximum Sharpe ratio ``SR_0`` (>= 0).

    Raises
    ------
    ValueError
        If ``n_trials`` is not an integer >= 1 or ``sr_variance`` is negative or not
        finite.

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality. Journal of Portfolio
    Management 40(5), expected maximum Sharpe ratio under multiple trials.

    Examples
    --------
    >>> round(expected_max_sharpe(100, 1.0), 4)
    2.5306
    >>> expected_max_sharpe(1, 0.04)
    0.0

    """
    n = check_int(n_trials, "n_trials", 1, maximum=None)
    variance = check_finite_float(sr_variance, "sr_variance")
    if not variance >= 0.0:
        raise ValueError(f"sr_variance must be finite and non-negative, got {sr_variance}.")
    if n == 1:
        # Phi^-1(1 - 1/1) = -inf: the formula is undefined, while the expected best of a
        # single no-skill trial is its mean, 0.
        return 0.0
    gamma = float(np.euler_gamma)
    # Upper-tail quantiles Phi^-1(1 - q) = isf(q): ``1 - 1/N`` rounds to 1.0 (ppf = inf)
    # once N > 2**53, while isf(1/N) stays accurate for any N.
    z_mode = float(stats.norm.isf(1.0 / n))
    z_tail = float(stats.norm.isf(1.0 / (n * math.e)))
    return math.sqrt(variance) * ((1.0 - gamma) * z_mode + gamma * z_tail)


def minimum_backtest_length(n_trials: int, sharpe_ratio: float) -> float:
    """Minimum Backtest Length (MinBTL), in years, for ``n_trials`` tried configurations.

    If ``N`` independent strategy configurations with no skill (true Sharpe ratio 0) are
    backtested on ``y`` years of IID normal returns, each annualized Sharpe ratio estimate
    has variance ``1 / y``, so the best of them is expected to reach
    ``expected_max_sharpe(N, 1 / y)``. MinBTL is the number of years at which that
    expected maximum equals the annualized ``sharpe_ratio``:

    ``MinBTL = ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)))^2 / SR^2``

    A backtest shorter than MinBTL lets the researcher find, by luck alone, a
    configuration whose in-sample annualized Sharpe ratio is at least ``sharpe_ratio``
    on average. The bound ``MinBTL < 2 ln(N) / SR^2`` of the paper always holds.

    Parameters
    ----------
    n_trials : int
        Number of (effectively) independent configurations ``N`` tried (>= 1). For
        ``N = 1`` there is no selection and 0 is returned.
    sharpe_ratio : float
        Annualized Sharpe ratio (> 0) that the best configuration should not be expected
        to reach by luck (``E[max_N]`` in the paper).

    Returns
    -------
    float
        Minimum backtest length in years (>= 0).

    Raises
    ------
    ValueError
        If ``n_trials`` is not an integer >= 1 or ``sharpe_ratio`` is not a finite
        positive number.

    References
    ----------
    Bailey, D. H., Borwein, J. M., López de Prado, M. & Zhu, Q. J. (2014).
    Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on
    Out-of-Sample Performance. Notices of the American Mathematical Society 61(5),
    Minimum Backtest Length.

    Examples
    --------
    With 5 years of data, about 45 configurations are enough to expect an annualized
    Sharpe ratio of 1 from noise alone:

    >>> round(minimum_backtest_length(45, 1.0), 2)
    5.0
    >>> minimum_backtest_length(1, 1.0)
    0.0

    """
    target = check_finite_float(sharpe_ratio, "sharpe_ratio")
    if not target > 0.0:
        raise ValueError(f"sharpe_ratio must be finite and positive, got {sharpe_ratio}.")
    # E[max_N] = sqrt(1 / y) * Z(N) with Z(N) = expected_max_sharpe(N, 1); solve for y.
    ratio = expected_max_sharpe(n_trials, 1.0) / target
    # ``ratio * ratio`` (not ``** 2``, which raises OverflowError on Python floats) so that
    # an overflow surfaces as inf and is reported as a ValueError below.
    years = ratio * ratio
    if not math.isfinite(years):
        raise ValueError(
            f"sharpe_ratio={sharpe_ratio!r} is too small: the minimum backtest length "
            "overflows float64."
        )
    return years


def deflated_sharpe_ratio(
    returns: ReturnsLike,
    n_trials: int,
    sr_variance: float,
    method: SharpeStdErrorMethod = "mertens",
) -> float:
    """Deflated Sharpe Ratio (DSR) of a strategy selected among ``n_trials`` trials.

    The DSR is the Probabilistic Sharpe Ratio of the selected strategy measured against
    the Sharpe ratio that the best of ``n_trials`` no-skill trials would reach by luck
    alone, ``SR_0 = expected_max_sharpe(n_trials, sr_variance)``:

    ``DSR = Phi((SR - SR_0) * sqrt(T - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2))``

    where ``SR``, ``g3`` (skewness) and ``g4`` (non-excess kurtosis) are the sample
    statistics of ``returns`` (bias-corrected moments) and ``T`` its
    length. It thus corrects the PSR for
    selection bias (multiple trials) as well as for non-normality and sample length.

    Because ``SR_0`` is the *expected* maximum, under the null (all trials without
    skill) the DSR of the best trial is centred near 0.5 and exceeds 0.95 far less
    often than 5 % when ``n_trials >= 10``: the test is conservative.
    With ``n_trials = 1``, ``SR_0 = 0`` and the DSR equals the PSR against 0.

    ``method="hac"`` replaces the IID standard error of the PSR by the one robust to serial
    correlation, ``DSR = Phi((SR - SR_0) / sigma_HAC(SR))``. The benchmark ``SR_0`` is
    unchanged: ``sr_variance`` is measured across trials, so it already reflects the larger
    dispersion of Sharpe ratios under autocorrelation.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period excess returns of the selected strategy. At least 3 observations
        (``"mertens"``) or 4 (``"hac"``).
    n_trials : int
        Number of (effectively) independent trials ``N`` the strategy was selected from
        (>= 1).
    sr_variance : float
        Variance ``V`` of the per-period Sharpe ratios across the trials (>= 0), in the
        same per-period units as the Sharpe ratio of ``returns``. Annualized variances
        must be divided by ``periods_per_year`` first.
    method : {"mertens", "hac"}, default "mertens"
        Standard error of the Sharpe ratio, as in :func:`sharpe_std_error`; see
        :func:`probabilistic_sharpe_ratio` for its size on short samples.

    Returns
    -------
    float
        DSR in [0, 1]: the probability that the true Sharpe ratio of the selected
        strategy exceeds the expected maximum of ``n_trials`` no-skill trials.

    Raises
    ------
    ValueError
        On invalid returns, invalid ``n_trials`` / ``sr_variance``, an unknown ``method``,
        or if the estimated variance of the Sharpe ratio is not positive.

    See Also
    --------
    deflated_sharpe_ratio_from_trials : select the best column of a trial matrix and
        estimate ``n_trials`` and ``sr_variance`` from it.

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality. Journal of Portfolio
    Management 40(5), definition of the DSR and its numerical example.

    Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4),
    36-52. Standard error for non-IID returns (``method="hac"``).

    Examples
    --------
    >>> import numpy as np
    >>> from quantskeptic import probabilistic_sharpe_ratio
    >>> r = np.random.default_rng(0).normal(0.001, 0.01, 1000)
    >>> dsr = deflated_sharpe_ratio(r, n_trials=50, sr_variance=0.001)
    >>> 0.0 <= dsr <= probabilistic_sharpe_ratio(r)
    True

    """
    _check_std_error_method(method)
    r = as_returns_array(returns, min_obs=_STD_ERROR_MIN_OBS[method])
    return _psr_of_returns(r, expected_max_sharpe(n_trials, sr_variance), method)


@dataclass(frozen=True)
class DeflatedSharpeResult:
    """Result of :func:`deflated_sharpe_ratio_from_trials`.

    Attributes
    ----------
    deflated_sharpe_ratio : float
        DSR of the selected (best in-sample) trial, in [0, 1].
    best_index : int
        Column index of the selected trial (first one in case of ties).
    sharpe_ratio : float
        Per-period Sharpe ratio of the selected trial.
    expected_max_sharpe : float
        Benchmark ``SR_0``: expected maximum per-period Sharpe ratio of ``n_trials``
        no-skill trials.
    n_trials : int
        Number of trials ``N`` (columns of the input).
    sr_variance : float
        Sample variance (``ddof=1``) of the per-period Sharpe ratios across trials;
        0 when there is a single trial.

    """

    deflated_sharpe_ratio: float
    best_index: int
    sharpe_ratio: float
    expected_max_sharpe: float
    n_trials: int
    sr_variance: float


def deflated_sharpe_ratio_from_trials(
    trial_returns: ReturnsMatrixLike, method: SharpeStdErrorMethod = "mertens"
) -> DeflatedSharpeResult:
    """Deflated Sharpe Ratio of the best of several backtested trials.

    Convenience wrapper around :func:`deflated_sharpe_ratio`: computes the per-period
    Sharpe ratio of every column, selects the highest one, and deflates it using
    ``N`` = number of columns and ``V`` = sample variance (``ddof=1``) of the column
    Sharpe ratios.

    Using the number of columns as ``N`` suits uncorrelated and equicorrelated trials:
    ``V`` is measured across the same trials, so a common component shared by all of
    them is already absent from it. When the trials form distinct groups of near-copies,
    the column count overstates ``N`` (and makes the DSR more conservative); pass an
    estimate from :func:`effective_number_of_trials` (rounded up) to
    :func:`deflated_sharpe_ratio` instead. See ``experiments/results/effective_trials.md``.

    Parameters
    ----------
    trial_returns : array-like of shape (n_observations, n_trials)
        Per-period excess returns, one column per trial (strategy configuration).
        At least 3 rows (4 with ``method="hac"``) and 1 column; every column must have
        non-zero volatility.
    method : {"mertens", "hac"}, default "mertens"
        Standard error of the Sharpe ratio of the selected trial, as in
        :func:`deflated_sharpe_ratio`. The selection, ``N``, ``V`` and ``SR_0`` do not
        depend on it.

    Returns
    -------
    DeflatedSharpeResult
        DSR, index and Sharpe ratio of the selected trial, ``SR_0``, ``N`` and ``V``.

    Raises
    ------
    ValueError
        On invalid input (not 2-D, too few rows, NaN/inf, a constant column), an unknown
        ``method``, or if the estimated variance of the Sharpe ratio of the selected trial
        is not positive.

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality. Journal of Portfolio
    Management 40(5).

    Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4),
    36-52. Standard error for non-IID returns (``method="hac"``).

    Examples
    --------
    >>> from quantskeptic.data import noise_strategies
    >>> res = deflated_sharpe_ratio_from_trials(noise_strategies(1000, 100, seed=0))
    >>> res.n_trials
    100
    >>> res.deflated_sharpe_ratio < 0.95  # the best of 100 noise strategies is not skill
    True

    """
    _check_std_error_method(method)
    m = as_returns_matrix(trial_returns, min_obs=_STD_ERROR_MIN_OBS[method], min_cols=1)
    sharpes = np.array([sharpe_ratio(m[:, j]) for j in range(m.shape[1])])
    n_trials = int(m.shape[1])
    # Cross-sectional variance of the trials' Sharpe ratios (Bailey & López de Prado
    # 2014, V[SR_n]); ddof=1 for an unbiased estimate. Undefined for one trial, where
    # SR_0 = 0 regardless, so 0 is used.
    sr_variance = float(np.var(sharpes, ddof=1)) if n_trials > 1 else 0.0
    best = int(np.argmax(sharpes))
    sr0 = expected_max_sharpe(n_trials, sr_variance)
    return DeflatedSharpeResult(
        deflated_sharpe_ratio=_psr_of_returns(m[:, best], sr0, method),
        best_index=best,
        sharpe_ratio=float(sharpes[best]),
        expected_max_sharpe=sr0,
        n_trials=n_trials,
        sr_variance=sr_variance,
    )


def effective_number_of_trials(
    trial_returns: ReturnsMatrixLike,
    method: EffectiveTrialsMethod = "galwey",
    *,
    seed: SeedLike = None,
) -> float:
    """Estimate the effective number of independent trials from the trials' correlations.

    The Deflated Sharpe Ratio needs the number ``N`` of *independent* trials. Correlated
    trials (variants of one strategy) count for less than one each; this function maps the
    eigenvalues ``lambda_1..lambda_M`` of the sample correlation matrix of the ``M`` trials
    to an effective count ``M_eff`` in ``[1, M]``:

    - ``"galwey"`` (default, Galwey 2009): ``M_eff = (sum_i sqrt(lambda_i^+))^2 /
      sum_i lambda_i^+``, ``lambda^+ = max(lambda, 0)``;
    - ``"li_ji"`` (Li & Ji 2005): ``M_eff = sum_i f(|lambda_i|)`` with
      ``f(x) = 1{x >= 1} + (x - floor(x))``;
    - ``"nyholt"`` (Nyholt 2004): ``M_eff = 1 + (M - 1) (1 - Var(lambda) / M)``, with the
      sample variance (``ddof = 1``) of the eigenvalues;
    - ``"onc"`` (López de Prado & Lewis 2019): the number of clusters found by the
      Optimal Number of Clusters algorithm, an integer in ``[2, M - 1]``, or 1 when all
      trials are perfectly correlated (see Notes).

    The three eigenvalue rules give ``M`` for uncorrelated trials and 1 for perfectly
    correlated ones. They differ in between: for ``b`` blocks of ``s`` perfectly
    correlated trials (``M = b s``) Li & Ji give ``b``, Galwey ``b``, Nyholt ``M - s + 1``
    (much larger: Nyholt's rule is known to overstate ``M_eff`` for block structures).
    Li & Ji's ``f`` jumps from ~2 to 1 at every integer >= 2, so its estimate moves by up
    to 1 per large eigenvalue with sampling noise (up to 17 % across samples of one factor
    model, against < 1 % for Galwey); Galwey's rule is continuous, hence the default.
    The result is not rounded: :func:`deflated_sharpe_ratio` takes an integer, and rounding
    up (``math.ceil``) keeps the deflation conservative.

    With ``V`` measured across the same trials, as in
    :func:`deflated_sharpe_ratio_from_trials`, a correlation shared by all trials is
    already absent from ``V``: the raw count ``M`` then gives the right benchmark and these
    rules make the DSR less conservative. They help when the trials form distinct groups
    (Galwey closest in ``experiments/results/effective_trials.md``).

    Parameters
    ----------
    trial_returns : array-like of shape (n_observations, n_trials)
        Returns of the ``M`` trials over the same periods (the matrix passed to
        :func:`deflated_sharpe_ratio_from_trials`).
    method : {"galwey", "li_ji", "nyholt", "onc"}, default "galwey"
        Eigenvalue rule, or ``"onc"`` for clustering.
    seed : int, numpy.random.Generator or None, default None
        Seed of the k-means initializations of ``"onc"`` (keyword-only); validated but
        unused by the eigenvalue rules, which are deterministic.

    Returns
    -------
    float
        Effective number of independent trials, in ``[1, M]``.

    Raises
    ------
    ValueError
        If the matrix is invalid (not 2-D, NaN/inf, fewer than 2 rows), a column has zero
        volatility (its correlations are undefined), ``method`` is unknown, ``seed`` is
        invalid, or ``method="onc"`` with exactly 2 trials (the silhouette cannot compare
        one cluster with two).

    Notes
    -----
    These rules come from genetics (correlated tests of linked markers); López de Prado &
    Lewis (2019) estimate ``N`` instead as a number of clusters of the trials.

    ONC (López de Prado 2020, snippets 4.1-4.2) runs k-means on the rows of the angular
    distance matrix ``sqrt((1 - rho) / 2)`` for every ``k`` in ``2..M - 1``, 10 seeded
    initializations each, keeps the partition with the highest ``mean / std`` of the
    silhouette coefficients, then re-clusters the clusters whose own silhouette t-stat is
    below the average, keeping the result only if it improves. It recovers ``b`` on ``b``
    clearly separated groups, where Galwey's value also counts the within-group noise
    (example below). It is stochastic (fixed by ``seed``), cannot return ``M`` (nor 1
    unless all trials are perfectly positively correlated), and is arbitrary for
    uncorrelated trials (any ``k`` fits noise equally badly). Its cost grows like ``M^3``
    per k-means sweep: about 0.6 s for ``M = 50``, 2.5 s for ``M = 100`` and 11 s for
    ``M = 200``.

    With few observations (``T <= M``) the sample correlation matrix has at least
    ``M - T + 1`` zero eigenvalues, which lowers ``M_eff`` (Galwey's value cannot exceed the
    rank ``T - 1``, Li & Ji's ``2 (T - 1)``): use ``T`` well above ``M``.

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio. Journal of
    Portfolio Management 40(5), 94-107 (N is the number of independent trials).
    Li, J. & Ji, L. (2005). Adjusting multiple testing in multilocus analyses using the
    eigenvalues of a correlation matrix. Heredity 95(3), 221-227.
    Nyholt, D. R. (2004). A Simple Correction for Multiple Testing for Single-Nucleotide
    Polymorphisms in Linkage Disequilibrium with Each Other. American Journal of Human
    Genetics 74(4), 765-769.
    Galwey, N. W. (2009). A new measure of the effective number of tests, a practical tool
    for comparing families of non-independent significance tests. Genetic Epidemiology
    33(7), 559-568.
    López de Prado, M. & Lewis, M. J. (2019). Detection of False Investment Strategies
    Using Unsupervised Learning Methods. Quantitative Finance 19(9), 1555-1565.
    López de Prado, M. (2020). Machine Learning for Asset Managers. Cambridge University
    Press, ch. 4, snippets 4.1-4.2 (ONC).
    Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and
    validation of cluster analysis. Journal of Computational and Applied Mathematics 20,
    53-65.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> factors = rng.normal(0.0, 0.01, (1000, 5))
    >>> trials = np.repeat(factors, 20, axis=1) + rng.normal(0.0, 0.001, (1000, 100))
    >>> round(effective_number_of_trials(trials), 1)  # 5 groups of 20 near-copies
    10.0

    The 95 small noise eigenvalues add about 5 to the 5 groups. For the DSR, round up:

    >>> import math
    >>> math.ceil(effective_number_of_trials(trials, method="galwey"))
    10

    Clustering finds the 5 groups themselves:

    >>> effective_number_of_trials(trials[:, ::4], method="onc", seed=0)  # 5 groups of 5
    5.0

    """
    if method not in _EFFECTIVE_METHODS:
        raise ValueError(f"method must be one of {_EFFECTIVE_METHODS}, got {method!r}.")
    rng = check_seed(seed)
    matrix = as_returns_matrix(trial_returns, min_obs=2, min_cols=1)
    if method == "onc":
        return _onc_number_of_clusters(_correlation_matrix(matrix), rng)
    # dtype: numpy 2.4's stubs (the last numpy for Python 3.11) return floating[Any] here.
    eigenvalues = np.asarray(np.linalg.eigvalsh(_correlation_matrix(matrix)), dtype=np.float64)
    return _effective_number_from_eigenvalues(eigenvalues, method)


def _onc_number_of_clusters(corr: npt.NDArray[np.float64], rng: np.random.Generator) -> float:
    """Return the number of ONC clusters of the trials (1 for a single trial)."""
    m = corr.shape[0]
    if m == 1:
        return 1.0
    if m == 2:
        raise ValueError(
            "method='onc' needs at least 3 trials: k-means is tried for 2..M - 1 clusters, "
            "so with 2 trials it cannot choose between 1 and 2; use an eigenvalue method."
        )
    return float(len(optimal_number_of_clusters(corr, rng)))


def _correlation_matrix(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Sample correlation matrix of the columns, robust to their scale.

    Each column is first scaled by an exact power of two to ``max|x|`` in [0.5, 1)
    (correlations are scale-invariant), so products neither overflow nor underflow.
    Columns with zero volatility (rule of :func:`sharpe_ratio`) raise ``ValueError``.
    """
    exponents = np.frexp(np.max(np.abs(matrix), axis=0))[1]
    scaled = np.ldexp(matrix, -exponents)
    centered = scaled - scaled.mean(axis=0)
    std = np.sqrt(np.mean(centered * centered, axis=0))
    zero = std <= _ZERO_VOLATILITY_RTOL * np.max(np.abs(scaled), axis=0)
    if np.any(zero):
        cols = np.flatnonzero(zero).tolist()
        raise ValueError(
            f"columns {cols} have zero volatility; their correlations are undefined. "
            "Remove them first."
        )
    standardized = centered / std
    corr = standardized.T @ standardized / matrix.shape[0]
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return np.asarray(corr, dtype=np.float64)


def _effective_number_from_eigenvalues(eigenvalues: npt.NDArray[np.float64], method: str) -> float:
    """``M_eff`` from the eigenvalues of an ``M x M`` correlation matrix, clipped to [1, M]."""
    m = eigenvalues.shape[0]
    if m == 1:
        return 1.0
    if method == "li_ji":
        # f jumps from ~2 to 1 at every integer >= 2, so an eigenvalue computed as
        # 3.9999999999999996 instead of 4 would count ~2 instead of 1. Eigenvalues within
        # _LI_JI_INTEGER_TOL * M of an integer (rounding is ~M * eps) count as that integer.
        x = np.abs(eigenvalues)
        whole = np.floor(x + _LI_JI_INTEGER_TOL * m)
        value = float(np.sum((whole >= 1.0) + np.maximum(x - whole, 0.0)))
    elif method == "nyholt":
        value = 1.0 + (m - 1) * (1.0 - float(np.var(eigenvalues, ddof=1)) / m)
    else:  # galwey
        positive = np.maximum(eigenvalues, 0.0)
        value = float(np.sum(np.sqrt(positive)) ** 2 / np.sum(positive))
    # The three rules lie in [1, M] for exact eigenvalues (trace M, largest >= 1); clipping
    # only removes rounding of order 1e-15.
    return min(max(value, 1.0), float(m))
