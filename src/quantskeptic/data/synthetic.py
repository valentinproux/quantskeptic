"""Synthetic return generators for tests, examples and Monte Carlo studies."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from quantskeptic._validation import SeedLike, check_seed

__all__ = ["gaussian_returns", "noise_strategies"]


def gaussian_returns(
    n_obs: int, mean: float = 0.0, vol: float = 0.01, seed: SeedLike = None
) -> npt.NDArray[np.float64]:
    """IID Gaussian per-period returns.

    Parameters
    ----------
    n_obs : int
        Number of observations (>= 1).
    mean : float, default 0.0
        Per-period mean.
    vol : float, default 0.01
        Per-period standard deviation (>= 0).
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray of shape (n_obs,)

    Examples
    --------
    >>> gaussian_returns(5, seed=0).shape
    (5,)

    """
    if n_obs < 1:
        raise ValueError(f"n_obs must be >= 1, got {n_obs}.")
    if vol < 0:
        raise ValueError(f"vol must be non-negative, got {vol}.")
    rng = check_seed(seed)
    return rng.normal(loc=mean, scale=vol, size=n_obs)


def noise_strategies(
    n_obs: int, n_strategies: int, vol: float = 0.01, seed: SeedLike = None
) -> npt.NDArray[np.float64]:
    """Matrix of independent zero-mean strategy returns (no true edge).

    The canonical null hypothesis for overfitting studies: any apparent skill of the
    best column is pure selection bias.

    Parameters
    ----------
    n_obs : int
        Number of periods (rows, >= 1).
    n_strategies : int
        Number of strategies / trials (columns, >= 1).
    vol : float, default 0.01
        Per-period standard deviation of every strategy.
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray of shape (n_obs, n_strategies)

    Examples
    --------
    >>> noise_strategies(250, 10, seed=1).shape
    (250, 10)

    """
    if n_obs < 1 or n_strategies < 1:
        raise ValueError(f"n_obs and n_strategies must be >= 1, got {n_obs} and {n_strategies}.")
    if vol < 0:
        raise ValueError(f"vol must be non-negative, got {vol}.")
    rng = check_seed(seed)
    return rng.normal(loc=0.0, scale=vol, size=(n_obs, n_strategies))
