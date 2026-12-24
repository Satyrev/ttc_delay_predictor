"""Make the public branch: one commit, no history, none of the private paths.

``python scripts/export_public.py --branch public-main --author-name NAME --author-email EMAIL``

The commit is built in a temporary index, so the checked-out branch, the index and the working
tree are never touched, and no commit hook runs. A branch that fails a check is deleted again.
The author email must be a GitHub noreply address unless ``--allow-any-email`` is given.
Nothing is pushed. Exit code 0 means the branch was made, 1 that it was not.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepublish_check import is_forbidden  # noqa: E402

PRIVATE_PATHS = (
    "docs/",
    "overview.md",
    "ttc_delay_predictor_plan.md",
    ".superpowers/",
    "outreach/",
)
MESSAGE = "TTC Delay Predictor: subway delay risk model, API and web page"
CHECK = Path(__file__).resolve().parent / "prepublish_check.py"


class ExportError(Exception):
    pass


def git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        env={**os.environ, **(env or {})},
    )
    if result.returncode != 0:
        error = result.stderr.decode(errors="replace").strip()
        raise ExportError(f"git {args[0]} failed: {error}")
    return result.stdout.decode("utf-8", errors="replace")


def is_private(path: str) -> bool:
    return any(
        path.startswith(private) if private.endswith("/") else path == private
        for private in PRIVATE_PATHS
    )


def build_commit(repo: Path, name: str, email: str, scratch: Path) -> str:
    """A parentless commit of HEAD's tree without the private paths."""
    now = f"@{int(time.time())} +0000"  # no local timezone
    env = {
        "GIT_INDEX_FILE": str(scratch / "index"),
        "GIT_AUTHOR_NAME": name,
        "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": name,
        "GIT_COMMITTER_EMAIL": email,
        "GIT_AUTHOR_DATE": now,
        "GIT_COMMITTER_DATE": now,
    }
    git(repo, "read-tree", "HEAD", env=env)
    git(repo, "rm", "-r", "-q", "--cached", "--ignore-unmatch", "--", *PRIVATE_PATHS, env=env)
    tree = git(repo, "write-tree", env=env).strip()
    return git(repo, "commit-tree", "--no-gpg-sign", tree, "-m", MESSAGE, env=env).strip()


def verify(repo: Path, branch: str, scratch: Path) -> None:
    """Check the commit's file list, then the history of a clone that holds only the branch."""
    listing = git(repo, "ls-tree", "-r", "-z", "--name-only", branch)
    files = [path for path in listing.split("\0") if path]
    leaked = [path for path in files if is_private(path) or is_forbidden(path)]
    if leaked:
        raise ExportError("these files must not be public:\n  " + "\n  ".join(leaked))
    clone = scratch / "clone"
    git(
        repo, "clone", "-q", "--no-local", "--no-checkout", "--no-tags", "--single-branch",
        "--branch", branch, str(repo.resolve()), str(clone),
    )  # fmt: skip
    check = subprocess.run(
        [sys.executable, str(CHECK), "--repo", str(clone)],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    print(check.stdout.decode("utf-8", errors="replace"))
    if check.returncode != 0:
        error = check.stderr.decode("utf-8", errors="replace").strip()
        raise ExportError(f"the pre-publication check failed (exit {check.returncode}) {error}")
    print(f"{len(files)} files in the public commit")


def export(repo: Path, branch: str, name: str, email: str, allow_any_email: bool = False) -> str:
    if not name.strip() or not email.strip():
        raise ExportError("the author name and email must not be blank")
    if not (allow_any_email or email.lower().endswith("@users.noreply.github.com")):
        raise ExportError(
            "the author email is not a GitHub noreply address (--allow-any-email overrides)"
        )
    if git(repo, "status", "--porcelain", "--untracked-files=no").strip():
        raise ExportError("there are uncommitted changes to tracked files; commit them first")
    git(repo, "check-ref-format", "--branch", branch)
    ref = f"refs/heads/{branch}"
    if git(repo, "for-each-ref", ref).strip():
        raise ExportError(f"branch {branch} already exists")
    with tempfile.TemporaryDirectory() as directory:
        commit = build_commit(repo, name, email, Path(directory))
        git(repo, "update-ref", ref, commit, "")  # "": only if the branch does not exist
        try:
            verify(repo, branch, Path(directory))
        except BaseException:
            git(repo, "update-ref", "-d", ref, commit)
            raise
    return commit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make the one-commit public branch.")
    parser.add_argument("--branch", required=True, help="new branch, for example public-main")
    parser.add_argument("--author-name", required=True)
    parser.add_argument("--author-email", required=True, help="use your GitHub noreply address")
    parser.add_argument(
        "--allow-any-email", action="store_true", help="publish an email that is not noreply"
    )
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1], help="repository path"
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # a Windows console cannot print everything
    try:
        commit = export(
            args.repo, args.branch, args.author_name, args.author_email, args.allow_any_email
        )
    except ExportError as exc:
        print(f"Export failed, no branch was made: {exc}")
        return 1
    print(f"Made branch {args.branch} at {commit}. Nothing was pushed.")
    print("Next: read sections 4-6 above, add the public remote, then install the pre-push guard:")
    install = "python scripts/pre_push_guard.py install"
    print(f"  {install} --public-root {commit} --public-repo OWNER/REPO")
    print(f"and only then push {args.branch} to the public repo's main.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
