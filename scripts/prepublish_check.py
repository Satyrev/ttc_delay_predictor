"""Read the whole git history before the repo goes public: ``python scripts/prepublish_check.py``.

Read-only and offline: it only reads with ``git``. It looks at every commit and annotated tag
reachable from any local ref, so ``git fetch`` first. Binary files are read as UTF-16 where
possible; otherwise only their runs of plain text are checked, and they are listed. Exit code 1
means something was flagged (sections 1-3), 0 that nothing was, 2 that the history could not be
read.
Sections 4-6 are for you to judge and never change the exit code.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

MAX_BLOB_BYTES = 5 * 1024 * 1024
MAX_LINE = 80
FORBIDDEN_DIRS = {"data", "raw", "models", "mlruns", "mlartifacts"}
PRIVATE_DIRS = {"docs", "superpowers", ".superpowers", "outreach"}  # planning and work files
PRIVATE_NAMES = {"overview.md", "ttc_delay_predictor_plan.md"}
DATA_ORIGINS = {
    "serving/": "model and recent delay history, built from public TTC delay data (City of "
    "Toronto Open Data) and ECCC weather data",
    "reports/": "charts and result tables computed from the same public TTC and ECCC data",
}
ALLOWED_VALUES = {  # names of environment variables and headers, which are not secrets
    "TTC_API_URL",
    "TTC_CLIENT_TOKEN",
    "X-TTC-Client-Token",
    "TTC_SERVING_DIR",
    "TTC_RATE_LIMIT_PER_MIN",
    "TTC_TRUSTED_CLIENT_TOKEN",
    "TTC_TRUSTED_RATE_LIMIT_PER_MIN",
    "TTC_GLOBAL_RATE_LIMIT_PER_MIN",
    "TTC_PROXY_HOPS",
}
CODE_SUFFIXES = {".py", ".ipynb"}  # here an unquoted value is a variable, not a literal

PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")
TOKEN_PATTERNS = [  # each takes the whole run of characters, so no tail is left unmasked
    re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}[0-9A-Za-z]*"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{22,}"),
    re.compile(r"(?<![A-Za-z0-9])sk-(?:(?:proj|ant|svcacct)-[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{20,})"),
]
URL_CREDENTIALS = re.compile(
    r"""(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@"']*:(?P<password>[^\s/"']+)@"""
)
# name, then "=", ":=", ":" or an annotated "name: type =", then a quoted or bare value
ASSIGNMENT = re.compile(
    r"""(?<![A-Za-z0-9_-])
    [A-Za-z0-9_-]*?(?:password|passwd|secret|token|api[_-]?key)[A-Za-z0-9_-]*
    (?:\\?["'])?\]?  \s*
    (?P<separator>
        (?: :\s* [A-Za-z_][\w.]*(?:\[[^\]=]*\])?
            (?:\s*\|\s*[A-Za-z_][\w.]*(?:\[[^\]=]*\])?)* \s* )? =(?!=)
      | := | :(?![:=/]) )
    \s*
    (?: [rRbBuUfF]{0,2}\\(?P<eq>["'])(?P<escaped>(?:(?!\\(?P=eq)).)+)\\(?P=eq)
      | [rRbBuUfF]{0,2}(?P<q>["'])(?P<quoted>(?:\\.|(?!(?P=q))[^\\])+)(?P=q)
      | (?P<bare>[^\s,;"'`][^\s,;]*) )""",
    re.IGNORECASE | re.VERBOSE,
)
# unquoted $VAR, ${...}, $(...) and <placeholder>, and printf-style %s
PREFIX_ONLY = re.compile(r"gh[pousr]_|github_pat_|sk-|AKIA|ASIA")  # nothing secret follows
PLACEHOLDER = re.compile(r"\$\{.*|\$\(.*|\$(?:env:)?[A-Za-z_]\w*|<[^<>]*>?|%(?:\(\w+\))?[sdr]")
EXPRESSION = re.compile(r"[A-Za-z_][\w.]*[(\[].*")  # a call or a subscript
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
IGNORED_EMAILS = {"noreply@anthropic.com"}
MARK = "\x01"  # no line of a diff can start with this


class GitError(Exception):
    pass


def git_bytes(repo: Path, *args: str, stdin: str | None = None) -> bytes:
    command = ["git", "-C", str(repo)]
    for setting in ("core.quotePath=false", "diff.noprefix=false", "diff.mnemonicprefix=false"):
        command += ["-c", setting]
    result = subprocess.run(
        [*command, *args],
        input=stdin.encode() if stdin is not None else None,
        capture_output=True,
    )
    if result.returncode != 0:
        raise GitError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def git(repo: Path, *args: str, stdin: str | None = None) -> str:
    return git_bytes(repo, *args, stdin=stdin).decode("utf-8", errors="replace")


def committed_blobs(repo: Path) -> list[tuple[str, str, str]]:
    """``(commit, path, blob)`` for every file version ever committed, oldest first."""
    out = git(
        repo, "log", "--all", "--reverse", "-m", "--raw", "--no-renames", "--no-abbrev",
        f"--format={MARK}%H",
    )  # fmt: skip
    found, commit = [], ""
    for line in out.split("\n"):
        if line.startswith(MARK):
            commit = line[1:]
        elif line.startswith(":"):
            meta, path = line.split("\t", 1)
            _, new_mode, _, blob, status = meta.split()
            if status != "D" and new_mode != "160000":  # 160000: a submodule, not a blob
                found.append((commit, path, blob))
    return found


def is_forbidden(path: str) -> bool:
    parts = PurePosixPath(path.lower()).parts
    name = parts[-1]
    return (
        bool((FORBIDDEN_DIRS | PRIVATE_DIRS).intersection(parts[:-1]))
        or name.endswith((".duckdb", ".duckdb.wal"))
        or name.startswith(".env")
        or name in PRIVATE_NAMES
    )


def large_blobs(repo: Path, blobs: list[tuple[str, str, str]]) -> list[str]:
    if not blobs:
        return []
    ids = "".join(f"{blob}\n" for blob in sorted({blob for _, _, blob in blobs}))
    sizes = {}
    for line in git(repo, "cat-file", "--batch-check", stdin=ids).split("\n"):
        fields = line.split()
        if len(fields) == 3:
            sizes[fields[0]] = int(fields[2])
    found = {}
    for commit, path, blob in blobs:
        if sizes.get(blob, 0) > MAX_BLOB_BYTES:
            size = f"{sizes[blob] / 1024 / 1024:.1f} MB"
            found.setdefault((path, blob), f"{path}  {size}  commit {commit[:9]}")
    return list(found.values())


def added_lines(repo: Path, binaries: set[str]) -> Iterator[tuple[str, str | None, str]]:
    """``(commit, path, line)`` for every line any commit added; ``path`` is None for a line of
    a commit message. Paths git treats as binary go into ``binaries``."""
    out = git(
        repo, "log", "--all", "-m", "-p", "--unified=0", "--no-renames", "--no-color",
        "--no-textconv", "--no-ext-diff", f"--format={MARK}%H%n%B%n{MARK}",
    )  # fmt: skip
    commit, path, in_message, in_header = "", "", False, False
    for line in out.split("\n"):
        line = line.rstrip("\r")
        if line.startswith(MARK):
            in_message = len(line) > 1
            commit = line[1:] or commit
        elif in_message:
            yield commit, None, line
        elif line.startswith("diff --git "):
            in_header = True
            path = line.rsplit(" b/", 1)[-1]
        elif line.startswith("@@"):
            in_header = False
        elif in_header:
            if line.startswith("Binary files "):
                binaries.add(path)
        elif line.startswith("+"):
            yield commit, path, line[1:]


def tags(repo: Path) -> Iterator[tuple[str, str, str, str]]:
    """``(object, name, tagger email, message)`` for every annotated tag."""
    listing = git(repo, "for-each-ref", "--format=%(objecttype) %(objectname) %(refname:short)",
                  "refs/tags")  # fmt: skip
    for entry in listing.splitlines():
        kind, sha, name = entry.split(" ", 2)
        if kind != "tag":  # a lightweight tag has no message of its own
            continue
        header, _, message = git(repo, "cat-file", "tag", sha).partition("\n\n")
        tagger = re.search(r"^tagger .*<([^>]*)>", header, re.MULTILINE)
        yield sha, name, tagger.group(1) if tagger else "", message


def utf16_text(data: bytes) -> str | None:
    """The text of a UTF-16 file, with or without a byte-order mark; None if it is not one."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    sample = data[:4096]
    if len(sample) < 4:
        return None
    even, odd = (sample[i::2].count(0) / len(sample[i::2]) for i in (0, 1))
    if odd > 0.6 and even < 0.2:
        return data.decode("utf-16-le", errors="replace")
    if even > 0.6 and odd < 0.2:
        return data.decode("utf-16-be", errors="replace")
    return None


def binary_lines(data: bytes) -> tuple[list[str], bool]:
    """The readable lines of a binary file, and whether that is all of it (it was UTF-16)."""
    text = utf16_text(data)
    if text is not None:
        return text.splitlines(), True
    return [run.decode("ascii") for run in re.findall(rb"[\x20-\x7e\t]{8,}", data)], False


def notebook_lines(path: str | None, line: str) -> list[str]:
    """A line of a notebook's JSON, unescaped, so that it reads like the cell it came from."""
    stripped = line.strip().removesuffix(",")
    if path is not None and path.endswith(".ipynb") and stripped.startswith('"'):
        try:
            text = json.loads(stripped)
        except ValueError:
            return [line]
        if isinstance(text, str):
            return text.splitlines()
    return [line]


SHORT_SECRET = 24  # below this, 8 + 4 shown characters would give away too much of it


def mask(token: str) -> str:
    """``ghp_abcd…wxyz``: enough to find a token, not enough to use it.

    A secret shorter than ``SHORT_SECRET`` characters shows only its first 4 (``hunt…``).
    """
    if len(token) < SHORT_SECRET:
        return f"{token[:4]}…"
    return f"{token[:8]}…{token[-4:]}"


def assigned_value(match: re.Match, line: str, code: bool) -> tuple[int, int] | None:
    """Where the value of an assignment is, or None if it is not a literal secret."""
    for group in ("escaped", "quoted"):
        value = match.group(group)
        if value is not None:
            if (
                value in ALLOWED_VALUES
                or PREFIX_ONLY.fullmatch(value)
                or not any(c.isalnum() for c in value)
            ):
                return None
            return match.span(group)
    raw = match.group("bare")
    value = raw.rstrip(")]}\"'`\\")
    if (
        not any(c.isalnum() for c in value)
        or value.lower() in {"none", "null", "true", "false"}
        or value in ALLOWED_VALUES
        or PLACEHOLDER.fullmatch(value)
        or EXPRESSION.fullmatch(value)
    ):
        return None
    # "word: more words" is prose; a YAML value ends its line or entry
    if match.group("separator") == ":" and not re.match(r"\s*($|[,;}#])", line[match.end() :]):
        return None
    if code:  # an unquoted value is a variable, unless it sits inside a string or a comment
        in_text = '"' in raw or "'" in raw or line.lstrip().startswith(("#", "%", "!"))
        if value.startswith("{") or not in_text:
            return None
    # to the end of the line: an unquoted value may hold spaces, commas or semicolons
    return match.start("bare"), len(line)


def secret_spans(path: str | None, line: str) -> list[tuple[int, int, str]]:
    """``(start, end, replacement)`` for each secret found on the line."""
    code = path is not None and PurePosixPath(path).suffix.lower() in CODE_SUFFIXES
    spans = []
    for match in PRIVATE_KEY.finditer(line):
        rest = "…" if line[match.end() :].strip() else ""  # a key body on the same line
        spans.append((match.start(), len(line), match.group() + rest))
    for pattern in TOKEN_PATTERNS:
        for match in pattern.finditer(line):
            spans.append((match.start(), match.end(), mask(match.group())))
    for match in URL_CREDENTIALS.finditer(line):
        password = match.group("password")
        if not (PLACEHOLDER.fullmatch(password) or (code and password.startswith("{"))):
            spans.append((*match.span("password"), "…"))
    for match in ASSIGNMENT.finditer(line):
        span = assigned_value(match, line, code)
        if span is not None:
            spans.append((*span, "…"))
    return spans


def redact(line: str, spans: list[tuple[int, int, str]]) -> str:
    """The line with every secret masked. Overlapping finds are masked as one."""
    merged: list[list] = []
    for start, end, shown in sorted(spans, key=lambda span: (span[0], -span[1], span[2] == "…")):
        if merged and start < merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1:] = [end, "…"]
        else:
            merged.append([start, end, shown])
    for start, end, shown in reversed(merged):
        line = line[:start] + shown + line[end:]
    return line


class Findings:
    """Secrets and email addresses found in any text of the history."""

    def __init__(self) -> None:
        self.secrets: dict[str, None] = {}  # an ordered set
        self.emails: dict[str, set[str]] = {}

    def scan(self, commit: str, path: str | None, where: str, line: str) -> None:
        for text in notebook_lines(path, line):
            spans = secret_spans(path, text)
            safe = redact(text, spans)
            if spans:
                first = max(0, min(start for start, _, _ in spans) - MAX_LINE // 2)
                excerpt = safe[first : first + MAX_LINE].strip()
                self.secrets[f"{commit[:9]}  {where}  {excerpt}"] = None
            for email in EMAIL.findall(safe):  # masked first: a URL password can look like one
                if email.lower() not in IGNORED_EMAILS:
                    self.emails.setdefault(email, set()).add(where)


def build_report(repo: Path) -> tuple[str, bool]:
    if git(repo, "rev-parse", "--is-shallow-repository").strip() == "true":
        raise GitError("this is a shallow clone, so the history is not all here")
    commits = git(repo, "rev-list", "--all").split()
    if not commits:
        raise GitError("there are no commits to check")

    blobs = committed_blobs(repo)
    paths = sorted({path for _, path, _ in blobs})
    forbidden = [path for path in paths if is_forbidden(path)]
    large = large_blobs(repo, blobs)

    found = Findings()
    binaries: set[str] = set()
    for commit, path, line in added_lines(repo, binaries):
        found.scan(commit, path, path if path is not None else "(commit message)", line)

    decoded, partial, seen = set(), set(), set()
    for commit, path, blob in blobs:
        if path not in binaries or (path, blob) in seen:
            continue
        seen.add((path, blob))
        lines_read, complete = binary_lines(git_bytes(repo, "cat-file", "blob", blob))
        (decoded if complete else partial).add(path)
        for line in lines_read:
            found.scan(commit, path, path, line)
    decoded -= partial

    identities = set(git(repo, "log", "--all", "--format=%ae%n%ce").split())
    for sha, name, tagger, message in tags(repo):
        identities.update([tagger] if tagger else [])
        for line in message.splitlines():
            found.scan(sha, None, f"(tag {name})", line)

    data_files = [
        f"{path}  -- {origin}"
        for prefix, origin in DATA_ORIGINS.items()
        for path in paths
        if path.startswith(prefix)
    ]

    def block(title: str, items: list[str]) -> list[str]:
        return ["", title, *([f"  {item}" for item in items] or ["  none"])]

    flagged = bool(forbidden or large or found.secrets)
    lines = [f"Pre-publication check: {len(commits)} commits (all local refs)"]
    lines += block("(1) Files ever committed that must not be public", forbidden)
    lines += block("(2) Blobs over 5 MB", large)
    lines += block("(3) Possible secrets (masked)", list(found.secrets))
    lines += block(
        "(4) Email addresses in files and messages (for you to judge)",
        [
            f"{email}  in {', '.join(sorted(where))}"
            for email, where in sorted(found.emails.items())
        ],
    )
    lines += block("(5) Commit author, committer and tagger emails", sorted(identities))
    lines += [
        "  These become public with the repo. For future commits you can use GitHub's noreply",
        "  address: GitHub > Settings > Emails > Keep my email addresses private.",
    ]
    lines += block("(6) Committed data files and their origin (please confirm)", data_files)
    if partial:
        title = "Not fully scanned (binary: only runs of plain text were checked)"
        lines += block(title, sorted(partial))
    result = (
        "RESULT: FLAGGED - read sections 1-3 before making the repo public"
        if flagged
        else "RESULT: nothing flagged in sections 1-3"
    )
    counts = f"{len(decoded)} decoded as UTF-16, {len(partial)} not fully scanned"
    lines += ["", f"{result} (binary files: {counts})"]
    return "\n".join(lines), flagged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the git history before publishing.")
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1], help="repository path"
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # a Windows console cannot print everything
    try:
        report, flagged = build_report(args.repo)
    except GitError as exc:
        print(f"Could not check {args.repo}: {exc}")
        return 2
    print(report)
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
