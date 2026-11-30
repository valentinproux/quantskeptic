from __future__ import annotations

import numpy as np
import pytest

from quantskeptic._validation import as_returns_matrix, check_seed
from quantskeptic.data import gaussian_returns, noise_strategies


def test_gaussian_returns_moments() -> None:
    r = gaussian_returns(200_000, mean=0.001, vol=0.02, seed=0)
    # Standard errors: mean ~ 4.5e-5, std ~ 3.2e-5 -> tolerances are > 4 sigma.
    assert r.mean() == pytest.approx(0.001, abs=2e-4)
    assert r.std(ddof=1) == pytest.approx(0.02, rel=0.01)


def test_gaussian_returns_is_reproducible() -> None:
    np.testing.assert_array_equal(gaussian_returns(10, seed=1), gaussian_returns(10, seed=1))
    rng = np.random.default_rng(1)
    np.testing.assert_array_equal(gaussian_returns(10, seed=rng), gaussian_returns(10, seed=1))


@pytest.mark.parametrize(("n_obs", "vol"), [(0, 0.01), (10, -0.01)])
def test_gaussian_returns_rejects_invalid(n_obs: int, vol: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        gaussian_returns(n_obs, vol=vol)


def test_noise_strategies_shape_and_independence() -> None:
    m = noise_strategies(5_000, 4, vol=0.01, seed=2)
    assert m.shape == (5_000, 4)
    corr = np.corrcoef(m, rowvar=False)
    off_diagonal = corr[~np.eye(4, dtype=bool)]
    assert np.all(np.abs(off_diagonal) < 0.06)  # ~4 sigma for n = 5000


@pytest.mark.parametrize(
    ("n_obs", "n_strategies", "vol"), [(0, 3, 0.01), (10, 0, 0.01), (10, 3, -1.0)]
)
def test_noise_strategies_rejects_invalid(n_obs: int, n_strategies: int, vol: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        noise_strategies(n_obs, n_strategies, vol=vol)


# ---------------------------------------------------------------- validation helpers


def test_as_returns_matrix_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="2-D"):
        as_returns_matrix(np.zeros(5))
    with pytest.raises(ValueError, match="rows"):
        as_returns_matrix(np.zeros((1, 3)))
    with pytest.raises(ValueError, match="columns"):
        as_returns_matrix(np.zeros((5, 1)), min_cols=2)
    with pytest.raises(ValueError, match="NaN"):
        as_returns_matrix(np.array([[0.0, np.nan], [0.0, 0.0]]))


def test_check_seed_rejects_invalid_type() -> None:
    with pytest.raises(ValueError, match="seed"):
        check_seed("42")  # type: ignore[arg-type]
