"""The API pages of the documentation site cover the public API."""

from __future__ import annotations

import re
from pathlib import Path

import quantskeptic

API_PAGES = Path(__file__).resolve().parents[1] / "docs" / "api"


def test_api_pages_list_every_public_object_once() -> None:
    text = "\n".join(page.read_text(encoding="utf-8") for page in sorted(API_PAGES.glob("*.md")))
    identifiers = re.findall(r"^::: (\S+)$", text, flags=re.MULTILINE)
    public = [getattr(quantskeptic, n) for n in quantskeptic.__all__ if n != "__version__"]
    assert sorted(identifiers) == sorted(f"{obj.__module__}.{obj.__name__}" for obj in public)
