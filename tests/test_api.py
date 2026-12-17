"""Consistency checks of the public API: exports, names and docstrings."""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import pkgutil
import re
from types import ModuleType

import pytest

import quantskeptic

SUBPACKAGES = [
    "quantskeptic.stats",
    "quantskeptic.backtest",
    "quantskeptic.data",
    "quantskeptic.cv",
    "quantskeptic.overfitting",
]


def _discover_public_modules() -> list[str]:
    # Every non-private module of every sub-package, found by walking the package, so a new
    # module cannot be left out of the export checks (`stats.data_snooping` was).
    found = []
    for package_name in SUBPACKAGES:
        package = importlib.import_module(package_name)
        for info in pkgutil.iter_modules(package.__path__):
            if not info.name.startswith("_"):
                found.append(f"{package_name}.{info.name}")
    return sorted(found)


MODULES = _discover_public_modules()


def test_module_discovery_finds_every_public_module() -> None:
    # Guards the discovery itself: an empty or partial walk would make the checks vacuous.
    assert len(MODULES) == 13
    assert "quantskeptic.stats.data_snooping" in MODULES
    assert "quantskeptic.cv.uniqueness" in MODULES
    assert not [m for m in MODULES if m.rsplit(".", 1)[1].startswith("_")]


def _public_names(module: ModuleType) -> list[str]:
    return [name for name in module.__all__ if not name.startswith("__")]


def test_top_level_all_is_union_of_subpackages() -> None:
    expected = {"__version__"}
    for name in SUBPACKAGES:
        expected |= set(importlib.import_module(name).__all__)
    assert set(quantskeptic.__all__) == expected


@pytest.mark.parametrize("name", ["quantskeptic", *SUBPACKAGES, *MODULES])
def test_all_is_unique_and_resolvable(name: str) -> None:
    # Sorting of __all__ is enforced by ruff (RUF022).
    module = importlib.import_module(name)
    names = list(module.__all__)
    assert len(names) == len(set(names))
    for public in names:
        assert hasattr(module, public), f"{name}.{public} listed in __all__ but missing"


@pytest.mark.parametrize("name", MODULES)
def test_module_exports_reach_subpackage_and_top_level(name: str) -> None:
    module = importlib.import_module(name)
    package = importlib.import_module(name.rsplit(".", 1)[0])
    for public in module.__all__:
        assert public in package.__all__
        assert public in quantskeptic.__all__
        # Same object everywhere (no wrappers or stale copies).
        assert getattr(quantskeptic, public) is getattr(module, public)


def test_no_private_or_short_alias_exports() -> None:
    names = _public_names(quantskeptic)
    assert not [n for n in names if n.startswith("_")]
    # Names follow the papers' vocabulary: no acronym aliases such as `psr` or `dsr`.
    assert not {"psr", "dsr", "sr", "mintrl", "min_trl", "pbo"} & set(names)


def _public_functions() -> list[str]:
    return [n for n in _public_names(quantskeptic) if inspect.isfunction(getattr(quantskeptic, n))]


@pytest.mark.parametrize("name", _public_functions())
def test_public_function_docstring_sections(name: str) -> None:
    # ARCHITECTURE: NumPy docstring with References and a runnable example.
    doc = inspect.getdoc(getattr(quantskeptic, name)) or ""
    for section in ("Parameters", "Returns", "References", "Examples"):
        assert f"{section}\n{'-' * len(section)}" in doc, f"{name}: missing {section}"
    assert ">>> " in doc


@pytest.mark.parametrize("name", _public_functions())
def test_public_function_is_fully_annotated(name: str) -> None:
    signature = inspect.signature(getattr(quantskeptic, name))
    assert signature.return_annotation is not inspect.Signature.empty
    for parameter in signature.parameters.values():
        assert parameter.annotation is not inspect.Parameter.empty, f"{name}({parameter.name})"


def test_public_classes_are_documented() -> None:
    classes = [n for n in _public_names(quantskeptic) if inspect.isclass(getattr(quantskeptic, n))]
    assert classes  # DeflatedSharpeResult at least
    for name in classes:
        doc = inspect.getdoc(getattr(quantskeptic, name)) or ""
        assert "Attributes\n----------" in doc, name


@pytest.mark.parametrize(
    ("name", "keyword", "old_keyword"),
    [
        ("annualize_sharpe", "sharpe_ratio", "sharpe"),
        ("haircut_sharpe", "sharpe_ratio", "sr_annual"),
        ("gaussian_returns", "n_observations", "n_obs"),
        ("student_t_returns", "n_observations", "n_obs"),
        ("skewed_returns", "n_observations", "n_obs"),
        ("ar1_returns", "n_observations", "n_obs"),
        ("noise_strategies", "n_observations", "n_obs"),
        ("garch_returns", "n_observations", "n_obs"),
        ("correlated_strategies", "n_observations", "n_obs"),
    ],
)
def test_argument_names_follow_the_api_vocabulary(
    name: str, keyword: str, old_keyword: str
) -> None:
    # The Sharpe ratio argument is `sharpe_ratio` everywhere and the
    # series length is spelled `n_observations`, as in `stationary_bootstrap`.
    parameters = inspect.signature(getattr(quantskeptic, name)).parameters
    assert next(iter(parameters)) == keyword
    assert old_keyword not in parameters


def test_version_matches_the_package_metadata() -> None:
    # The version lives in two places (pyproject.toml and __init__.py); a release bumps both
    # (docs/RELEASE.md). The installed metadata comes from pyproject.toml, so a one-sided
    # bump fails here. After editing pyproject.toml, reinstall (pip install -e .) first.
    assert importlib.metadata.version("quantskeptic") == quantskeptic.__version__
    # PEP 440 release version, as published (no local or dev suffix).
    assert re.fullmatch(r"\d+\.\d+\.\d+", quantskeptic.__version__)
