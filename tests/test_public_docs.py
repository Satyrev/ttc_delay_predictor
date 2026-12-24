"""The public files: no mention of private paths, working links, and a README that reads quickly.

The private paths (planning notes, the plan, agent work files) are never published, so no public
file may link to or name them. This file is one of the four guard files that must name them.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PRIVATE_PATHS = (
    "docs/",
    "overview.md",
    "ttc_delay_predictor_plan.md",
    ".superpowers/",
    "outreach/",
)
# Repo-relative folders only: external URLs such as https://render.com/docs/ do not match.
FORBIDDEN = re.compile(
    r"(?<![\w./-])(?:\.{1,2}/)*(?:docs|outreach)/"
    r"|ttc_delay_predictor_plan|overview\.md|\.superpowers"
    r"|ttc_delay_predictor-dev"  # the private repository's name
)
# Ignore files list the private paths so git and Docker leave them out.
EXEMPT_WHOLESALE = {".gitignore", ".dockerignore"}
# The guard files, which must name the private paths to do their job. Nothing else is exempt.
GUARD_FILES = {
    "scripts/prepublish_check.py",
    "scripts/export_public.py",
    "tests/test_public_docs.py",
    "tests/test_export_public.py",
}
DOCS = ("README.md", "TECHNICAL.md")
LINK = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
HTML_SRC = re.compile(r"""(?:src|href)\s*=\s*["']([^"']+)["']""")
EXTERNAL = ("http://", "https://", "mailto:", "#")


def _tracked() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode("utf-8")
    return [name for name in out.split("\0") if name]


def _is_private(name: str) -> bool:
    for path in PRIVATE_PATHS:
        if path.endswith("/"):
            if name.startswith(path) or name == path.rstrip("/"):
                return True
        elif name == path:
            return True
    return False


def _public_files() -> list[str]:
    return [name for name in _tracked() if not _is_private(name)]


def test_private_path_scope():
    assert _is_private("docs/deploy.md")
    assert _is_private(".superpowers/sdd/x.md")
    assert _is_private("overview.md")
    assert _is_private("outreach/notes.md")
    assert not _is_private("README.md")
    assert not _is_private("web/docs.py")
    assert FORBIDDEN.search("see docs/deploy.md")
    assert FORBIDDEN.search("[x](docs/decisions/a.md)")
    assert FORBIDDEN.search("notes are in outreach/email.md")
    assert not FORBIDDEN.search("https://example.com/outreach/")
    assert not FORBIDDEN.search("https://render.com/docs/free")
    assert not FORBIDDEN.search("https://docs.streamlit.io/deploy")
    assert not FORBIDDEN.search("the /docs endpoint")
    assert FORBIDDEN.search("[x](./docs/a.md)")
    assert FORBIDDEN.search("see ../docs/a.md")
    assert FORBIDDEN.search("../../outreach/a.md")
    assert FORBIDDEN.search("github.com/Owner/ttc_delay_predictor-dev")


def test_public_files_do_not_reference_private_paths():
    hits = []
    for name in _public_files():
        if name in EXEMPT_WHOLESALE or name in GUARD_FILES:
            continue
        path = ROOT / name
        if not path.is_file():  # deleted in the working tree but not yet from the index
            continue
        text = path.read_bytes().decode("utf-8", errors="ignore")
        for number, line in enumerate(text.splitlines(), 1):
            match = FORBIDDEN.search(line)
            if match:
                hits.append(f"{name}:{number}: {match.group(0)}")
    assert not hits, "public files name private paths:\n" + "\n".join(hits)


def _relative_targets(text: str) -> list[str]:
    targets = LINK.findall(text) + HTML_SRC.findall(text)
    return [t for t in targets if not t.startswith(EXTERNAL)]


def test_link_parser():
    text = (
        "![chart](reports/figures/a.png) [b](TECHNICAL.md#api) [c](https://x.org/docs/)"
        ' [d](#top) <img src="reports/b.png"> [e](mailto:a@b.c)'
    )
    assert _relative_targets(text) == ["reports/figures/a.png", "TECHNICAL.md#api", "reports/b.png"]


@pytest.mark.parametrize("doc", DOCS)
def test_markdown_links_resolve(doc):
    tracked = set(_tracked())
    assert doc in tracked, f"{doc} is not tracked by git"
    folders = {str(Path(name).parent.as_posix()) for name in tracked}
    text = (ROOT / doc).read_text("utf-8")
    base = Path(doc).parent
    missing = []
    for target in _relative_targets(text):
        path = target.split("#", 1)[0]
        if not path:
            continue
        resolved = (base / path).as_posix().rstrip("/")
        if resolved.startswith("./"):
            resolved = resolved[2:]
        if resolved not in tracked and resolved not in folders:
            missing.append(target)
    assert not missing, f"{doc} links to files that are not tracked: {missing}"


def _readme_lines() -> list[str]:
    return (ROOT / "README.md").read_text("utf-8").splitlines()


def test_readme_first_screen():
    head = "\n".join(_readme_lines()[:25])
    # Placeholders until the demo is deployed, then the real addresses.
    assert "<!-- LIVE_PAGE_URL -->" in head or ("https://" in head and ".streamlit.app" in head)
    assert "<!-- LIVE_API_URL -->" in head or ("https://" in head and ".onrender.com" in head)
    assert "baseline" in head


def test_readme_length():
    assert 90 <= len(_readme_lines()) <= 140
