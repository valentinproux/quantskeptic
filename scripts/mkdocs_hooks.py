"""MkDocs hooks: build the site from the repository files, without copies to keep in sync.

- ``index.md`` is the README, ``changelog.md`` the CHANGELOG;
- the reports and figures of ``experiments/results/`` keep their path in the site;
- Sphinx roles of the docstrings (``:func:`stepm```) become links to the API reference.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from mkdocs.structure.files import File, Files

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/valentinproux/quantskeptic/blob/main/"
RAW = "https://raw.githubusercontent.com/valentinproux/quantskeptic/main/"


def _readme() -> str:
    """README with the links to pages of the site made local.

    The README uses absolute links because PyPI shows it too. Scripts, folders and the
    license are not pages of the site: their links stay on GitHub.
    """
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = text.replace(f"]({RAW}", "](")
    text = text.replace(f"]({REPO}docs/", "](")
    return text.replace(f"]({REPO}experiments/results/", "](experiments/results/")


def on_files(files: Files, config: Any) -> Files:
    """Add the generated pages to the files of ``docs/``."""
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    files.append(File.generated(config, "index.md", content=_readme()))
    files.append(File.generated(config, "changelog.md", content=changelog))
    for path in sorted((ROOT / "experiments" / "results").iterdir()):
        if path.suffix in {".md", ".png"}:
            uri = f"experiments/results/{path.name}"
            files.append(File.generated(config, uri, abs_src_path=str(path)))
    return files


def on_page_markdown(markdown: str, page: Any, **_: Any) -> str:
    """Fix the links of the report: in the repository ``docs/`` is one level deeper."""
    if page.file.src_uri == "report/report.md":
        return markdown.replace("](../../experiments/", "](../experiments/")
    return markdown


def _api_identifiers() -> dict[str, str]:
    """Short name -> full identifier of every object of the API pages."""
    pages = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "docs" / "api").glob("*.md"))
    return {full.rsplit(".", 1)[-1]: full for full in re.findall(r"^::: (\S+)$", pages, re.M)}


def on_page_content(html: str, **_: Any) -> str:
    """Link the roles; the ``autoref`` elements are resolved by mkdocs-autorefs."""
    identifiers = _api_identifiers()

    def link(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in identifiers:
            return f"<code>{name}</code>"
        return f'<autoref identifier="{identifiers[name]}"><code>{name}</code></autoref>'

    return re.sub(r":(?:func|class|meth|mod):<code>([^<]+)</code>", link, html)
