"""git ``pre-push`` hook: keep the old history and the private files off the public remote.

``python scripts/pre_push_guard.py install --public-root SHA --public-repo OWNER/REPO``

``install`` copies this script and the scanner into the repository's hooks folder and writes a
``pre-push`` hook that runs the copies, so the guard works whatever branch is checked out.
Run it again after changing either script.

The hook calls ``pre_push_guard.py --public-root SHA --public-repo OWNER/REPO NAME URL``, with one
line per ref being pushed on stdin. A push to any other repository is left alone. Otherwise every
ref must descend from the public root commit, hold no other history, and no commit in it may touch
a path that the pre-publication check forbids or carry an author or committer email other than a
GitHub noreply address. Every commit is checked each time: local records of
what the remote already has can be wrong. Anything git cannot answer refuses the push.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepublish_check import is_forbidden  # noqa: E402

MARKER = "# ttc-guard pre-push hook"  # how install recognises a hook it wrote itself
SCRIPTS = ("pre_push_guard.py", "prepublish_check.py")
NOREPLY_SUFFIX = "@users.noreply.github.com"
WEB_COMMITTER = "noreply@github.com"  # GitHub itself, on merges made in the web interface


class Refused(Exception):
    pass


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        capture_output=True,
        env={**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"},  # check what is really sent
    )
    if result.returncode != 0:
        error = result.stderr.decode(errors="replace").strip()
        raise Refused(f"git {args[0]} failed: {error}")
    return result.stdout.decode("utf-8", errors="replace")


def repo_name(url: str) -> list[str]:
    """The last two path segments of a URL or path, lowercased, without ``.git``."""
    path = url.lower().replace("\\", "/").rstrip("/").removesuffix(".git")
    return [part for part in re.split(r"[/:]", path) if part][-2:]


def is_public(url: str, public_repo: str) -> bool:
    return repo_name(url) == repo_name(public_repo)


def owner_and_repo(value: str) -> str:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", value):
        raise Refused(f"--public-repo must look like OWNER/REPO, not {value!r}")
    return value


def check(sha: str, public_root: str) -> None:
    root = git("rev-parse", "--verify", f"{public_root}^{{commit}}").strip()
    try:
        git("merge-base", "--is-ancestor", root, sha)
    except Refused:
        raise Refused("it does not descend from the public root commit (old history)") from None
    if git("rev-list", "--max-parents=0", sha).split() != [root]:
        raise Refused("a merge brought in a second history besides the public one")
    for commit in git("rev-list", sha).split():
        author, committer = (
            git("show", "-s", "--no-show-signature", "--format=%ae%x00%ce", commit)
            .strip()
            .lower()
            .split("\0")
        )
        for kind, email in (("author", author), ("committer", committer)):
            web_merge = kind == "committer" and email == WEB_COMMITTER
            if not (web_merge or email.endswith(NOREPLY_SUFFIX)):
                raise Refused(
                    f"commit {commit[:9]}: the {kind} email is not a GitHub noreply address"
                )
        # -m: a merge is compared with each parent. -z: names are never quoted or escaped.
        changed = git(
            "diff-tree", "--no-commit-id", "--name-only", "-r", "-m", "--root", "-z", commit
        )
        for path in changed.split("\0"):
            if path and is_forbidden(path):
                raise Refused(f"commit {commit[:9]} touches {path}, which must stay private")


def install(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="pre_push_guard.py install", description="Install the pre-push hook."
    )
    parser.add_argument("--public-root", required=True, help="the public repo's first commit")
    parser.add_argument("--public-repo", required=True, help="the public repo as OWNER/REPO")
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1], help="repository path"
    )
    args = parser.parse_args(argv)
    try:
        public_repo = owner_and_repo(args.public_repo)
        top = Path(git("-C", str(args.repo), "rev-parse", "--show-toplevel").rstrip("\n"))
        root = git("-C", str(top), "rev-parse", "--verify", f"{args.public_root}^{{commit}}")
        hooks = top / git("-C", str(top), "rev-parse", "--git-path", "hooks").rstrip("\n")
        hook = hooks / "pre-push"
        if hook.exists() and MARKER.encode() not in hook.read_bytes():
            raise Refused(f"{hook} already exists and is not this guard's; move it away first")
    except Refused as exc:
        print(f"Not installed: {exc}")
        return 1
    copies = hooks / "ttc-guard"
    copies.mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        source, target = Path(__file__).resolve().parent / name, copies / name
        if not (target.exists() and source.samefile(target)):
            shutil.copyfile(source, target)
    options = ["--public-root", root.strip(), "--public-repo", public_repo]
    hook.write_bytes(
        f"#!/bin/sh\n{MARKER}: written by pre_push_guard.py install\n"
        f"exec {shlex.quote(Path(sys.executable).as_posix())} "
        f'"$(dirname "$0")/ttc-guard/pre_push_guard.py" {shlex.join(options)} "$1" "$2"\n'.encode()
    )
    hook.chmod(0o755)
    print(f"Installed {hook}: pushes to {public_repo} are checked.")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["install"]:
        return install(argv[1:])
    parser = argparse.ArgumentParser(description="Refuse unsafe pushes to the public repository.")
    parser.add_argument("--public-root", required=True, help="the public repo's first commit")
    parser.add_argument("--public-repo", required=True, help="the public repo as OWNER/REPO")
    parser.add_argument("remote_name")
    parser.add_argument("remote_url")
    args = parser.parse_args(argv)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(errors="replace")
    try:
        public_repo = owner_and_repo(args.public_repo)
    except Refused as exc:
        print(f"push refused: {exc}", file=sys.stderr)
        return 1
    if not is_public(args.remote_url, public_repo):
        return 0
    for line in sys.stdin.read().splitlines():
        ref = line
        try:
            fields = line.split()
            if len(fields) != 4:
                raise Refused("unreadable input from git")
            local_ref, local_sha, remote_ref, _ = fields
            ref = f"{local_ref} -> {remote_ref}"
            if set(local_sha) != {"0"}:  # all zeros: the ref is being deleted
                check(local_sha, args.public_root)
        except Refused as exc:
            print(f"push refused: {ref}: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
