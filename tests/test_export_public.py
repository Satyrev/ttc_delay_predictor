"""``scripts/export_public.py``, ``scripts/pre_push_guard.py`` and the private-path scanner rules.

Everything runs on throwaway repositories. This is one of the four guard files that must name the
private paths.
"""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "scripts" / "pre_push_guard.py"
PRIVATE = [
    "docs/plan.md",
    "docs/deep/note.md",
    "overview.md",
    "ttc_delay_predictor_plan.md",
    ".superpowers/sdd/report.md",
    "outreach/email.md",
]
PUBLIC = {"README.md": "hello\n", "src/app.py": "x = 1\n", "web/docs.py": "y = 2\n"}
NOREPLY = "1+login@users.noreply.github.com"
TOKEN = "ghp_" + "abcd" + "0123456789" * 3 + "wx"  # assembled, so no file holds a secret


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


export = load("export_public")
prepublish = load("prepublish_check")
guard = load("pre_push_guard")


def run_git(repo, *args, check=True):
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args],
        check=check,
        capture_output=True,
        encoding="utf-8",
    )


def git(repo, *args):
    return run_git(repo, *args).stdout.strip()


def commit(repo, files, message="change"):
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode())
        git(repo, "add", "-f", name)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def init(path, hooks):
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    for key, value in {
        "user.name": "Dev",
        "user.email": "private.address@example.test",
        "commit.gpgsign": "false",
        "core.autocrlf": "false",
        "core.hooksPath": str(hooks),
    }.items():
        git(path, "config", key, value)
    return path


@pytest.fixture
def repo(tmp_path):
    path = init(tmp_path / "repo", tmp_path / "hooks")
    commit(path, PUBLIC | {name: "private\n" for name in PRIVATE}, "dev history")
    return path


def run_export(repo, *extra):
    return export.main(
        [
            "--repo",
            str(repo),
            "--branch",
            "public-main",
            "--author-name",
            "Public Name",
            "--author-email",
            "1+login@users.noreply.github.com",
            *extra,
        ]  # fmt: skip
    )


def tree(repo, ref):
    return set(git(repo, "ls-tree", "-r", "--name-only", ref).splitlines())


def files_on_disk(repo):
    return {
        path.relative_to(repo).as_posix(): path.read_bytes()
        for path in repo.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(repo).parts
    }


def branches(repo):
    return git(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads").splitlines()


# Export


def test_export_excludes_private_paths(repo, capsys):
    (repo / "untracked.txt").write_text("keep me")
    head, disk = git(repo, "rev-parse", "HEAD"), files_on_disk(repo)
    assert run_export(repo) == 0, capsys.readouterr().out
    assert tree(repo, "public-main") == tree(repo, "HEAD") - set(PRIVATE) == set(PUBLIC)
    assert git(repo, "symbolic-ref", "--short", "HEAD") == "main"
    assert git(repo, "rev-parse", "HEAD") == head
    assert files_on_disk(repo) == disk
    assert git(repo, "status", "--porcelain") == "?? untracked.txt"


def test_export_single_commit_with_given_author(repo, capsys):
    assert run_export(repo) == 0, capsys.readouterr().out
    assert git(repo, "rev-list", "--count", "public-main") == "1"
    shown = git(repo, "log", "-1", "--format=%an|%ae|%cn|%ce|%B", "public-main")
    identity = "Public Name|1+login@users.noreply.github.com"
    assert shown == f"{identity}|{identity}|{export.MESSAGE}"
    assert export.MESSAGE == "TTC Delay Predictor: subway delay risk model, API and web page"
    out = capsys.readouterr().out
    assert "private.address" not in out
    assert "Nothing was pushed" in out


def test_export_commit_carries_no_timezone_or_signature(repo, capsys):
    git(repo, "config", "commit.gpgsign", "true")
    git(repo, "config", "gpg.program", "no-such-signer")
    assert run_export(repo) == 0, capsys.readouterr().out
    raw = git(repo, "cat-file", "commit", "public-main")
    dates = [line for line in raw.splitlines() if line.startswith(("author ", "committer "))]
    assert len(dates) == 2 and all(line.endswith(" +0000") for line in dates)
    assert "gpgsig" not in raw
    out = capsys.readouterr().out
    assert "pre_push_guard.py install --public-root" in out and "--public-repo" in out


def test_export_runs_prepublish_check(repo, capsys):
    commit(repo, {"notes.txt": f"token: {TOKEN}\n"})
    assert run_export(repo) == 1
    out = capsys.readouterr().out
    assert "notes.txt" in out and TOKEN not in out
    assert branches(repo) == ["main"]  # a rejected export leaves no branch to push


def test_export_fails_on_a_private_path_the_removal_list_misses(repo, capsys):
    commit(repo, {"src/docs/x.md": "private\n"})
    assert run_export(repo) == 1
    assert "src/docs/x.md" in capsys.readouterr().out
    assert branches(repo) == ["main"]


@pytest.mark.parametrize("staged", [False, True])
def test_export_refuses_dirty_tree(repo, capsys, staged):
    (repo / "README.md").write_text("edited\n")
    if staged:
        git(repo, "add", "README.md")
    assert run_export(repo) == 1
    assert "uncommitted" in capsys.readouterr().out
    assert branches(repo) == ["main"]
    assert (repo / "README.md").read_text() == "edited\n"


def test_export_refuses_an_existing_branch(repo, capsys):
    git(repo, "branch", "public-main")
    before = git(repo, "rev-parse", "public-main")
    assert run_export(repo) == 1
    assert "already exists" in capsys.readouterr().out
    assert git(repo, "rev-parse", "public-main") == before


def test_export_refuses_a_blank_author(repo, capsys):
    assert run_export(repo, "--author-email", " ") == 1
    assert branches(repo) == ["main"]


@pytest.mark.parametrize("email", ["me@example.invalid", "me@users.noreply.github.com.example"])
def test_export_refuses_a_non_noreply_email(repo, capsys, email):
    assert run_export(repo, "--author-email", email) == 1
    out = capsys.readouterr().out
    assert "noreply" in out and email not in out
    assert branches(repo) == ["main"]


def test_export_allows_any_email_when_told_to(repo, capsys):
    result = run_export(repo, "--author-email", "test@example.invalid", "--allow-any-email")
    assert result == 0, capsys.readouterr().out


def test_private_paths_are_gitignored():
    for path in export.PRIVATE_PATHS:
        probe = f"{path}probe.md" if path.endswith("/") else path
        result = run_git(ROOT, "check-ignore", "--no-index", "-q", probe, check=False)
        assert result.returncode == 0, f"{path} is not git-ignored"


# Scanner


def test_prepublish_flags_private_paths(repo, capsys):
    assert prepublish.main(["--repo", str(repo)]) == 1
    flagged = capsys.readouterr().out.split("\n(1) ")[1].split("\n(2) ")[0]
    for name in PRIVATE:
        assert name in flagged
    for name in PUBLIC:
        assert name not in flagged


@pytest.mark.parametrize(
    "path",
    [
        "Docs/x.md",
        "a/b/docs/x.md",
        "x/superpowers/y",
        ".superpowers/y",
        "a/TTC_Delay_Predictor_Plan.md",
        "Outreach/x",
    ],
)
def test_private_paths_are_forbidden_at_any_depth_and_case(path):
    assert prepublish.is_forbidden(path)


# Pre-push guard, run by real pushes to local bare repositories


@pytest.fixture
def pushing(tmp_path):
    """A repo holding dev history (branch ``main``) and a clean public root (``public-main``)."""
    hooks = tmp_path / "hooks"
    repo = init(tmp_path / "repo", hooks)
    git(repo, "config", "user.email", NOREPLY)
    commit(repo, {"README.md": "hello\n", "docs/plan.md": "private\n"}, "dev history")
    git(repo, "checkout", "-q", "--orphan", "public-main")
    git(repo, "rm", "-q", "-r", "--cached", "docs")
    git(repo, "commit", "-q", "-m", "public root")
    root = git(repo, "rev-parse", "HEAD")
    git(repo, "clean", "-q", "-f", "-d")
    for name, path in {"public": "Owner/Project.git", "private": "Owner/Project-dev.git"}.items():
        bare = tmp_path / path
        subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
        git(repo, "remote", "add", name, bare.as_posix())
    assert install(repo, root) == 0
    return repo


def install(repo, root, public_repo="owner/project"):
    return guard.main(
        ["install", "--public-root", root, "--public-repo", public_repo, "--repo", str(repo)]
    )


def push(repo, *args):
    return run_git(repo, "push", *args, check=False)


def remote_refs(repo, remote="public"):
    return git(repo, "ls-remote", remote)


def assert_refused(result, *words):
    assert result.returncode != 0
    assert "push refused" in result.stderr
    for word in words:
        assert word in result.stderr


def test_pre_push_hook_allows_clean_descendant(pushing):
    result = push(pushing, "public", "public-main:main")
    assert result.returncode == 0, result.stderr
    commit(pushing, {"src/app.py": "x = 1\n"})
    git(pushing, "tag", "-a", "v1", "-m", "release")
    result = push(pushing, "public", "public-main:main", "v1")
    assert result.returncode == 0, result.stderr
    assert "refs/tags/v1" in remote_refs(pushing)


@pytest.mark.parametrize("spec", ["main", "main:refs/heads/x", "main:refs/tags/old"])
def test_pre_push_hook_blocks_dev_history(pushing, spec):
    assert_refused(push(pushing, "public", spec), "refs/")
    assert remote_refs(pushing) == ""


def test_pre_push_hook_blocks_dev_history_merged_into_public(pushing):
    git(pushing, "checkout", "-q", "-b", "code", "main")
    git(pushing, "checkout", "-q", "--orphan", "other")
    git(pushing, "rm", "-q", "-r", "-f", ".")
    commit(pushing, {"old.py": "x\n"}, "old history without private files")
    git(pushing, "checkout", "-q", "public-main")
    git(pushing, "merge", "-q", "--no-edit", "--allow-unrelated-histories", "other")
    assert_refused(push(pushing, "public", "public-main:main"), "second history")
    assert remote_refs(pushing) == ""


@pytest.mark.parametrize("name", ["docs/x.md", "docs/résumé.md", ".superpowers/a", "overview.md"])
def test_pre_push_hook_blocks_private_paths(pushing, name):
    assert push(pushing, "public", "public-main:main").returncode == 0
    before = remote_refs(pushing)
    commit(pushing, {name: "private\n"})
    git(pushing, "rm", "-q", name)  # removed again: still in the history being pushed
    git(pushing, "commit", "-q", "-m", "remove")
    assert_refused(push(pushing, "public", "public-main:main"), "refs/heads/main", "private")
    assert remote_refs(pushing) == before


def test_pre_push_hook_blocks_a_private_path_added_by_a_merge(pushing):
    assert push(pushing, "public", "public-main:main").returncode == 0
    git(pushing, "checkout", "-q", "-b", "side")
    commit(pushing, {"a.py": "a\n"})
    git(pushing, "checkout", "-q", "public-main")
    commit(pushing, {"b.py": "b\n"})
    git(pushing, "merge", "-q", "--no-commit", "side")
    (pushing / "docs").mkdir(exist_ok=True)
    (pushing / "docs" / "m.md").write_text("private\n")
    git(pushing, "add", "-f", "docs/m.md")
    git(pushing, "commit", "-q", "-m", "merge")
    assert_refused(push(pushing, "public", "public-main:main"), "docs/m.md")


@pytest.mark.parametrize(
    "variable, kind", [("GIT_AUTHOR_EMAIL", "author"), ("GIT_COMMITTER_EMAIL", "committer")]
)
def test_pre_push_hook_blocks_a_non_noreply_email(pushing, monkeypatch, variable, kind):
    assert push(pushing, "public", "public-main:main").returncode == 0
    before = remote_refs(pushing)
    with monkeypatch.context() as patched:
        patched.setenv(variable, "private.address@example.test")
        sha = commit(pushing, {"a.py": "a\n"})
    commit(pushing, {"b.py": "b\n"})  # the bad commit is not the tip
    result = push(pushing, "public", "public-main:main")
    assert_refused(result, sha[:9], f"{kind} email")
    assert "private.address" not in result.stderr
    assert remote_refs(pushing) == before


def test_pre_push_hook_allows_github_web_merges_and_any_case(pushing, monkeypatch):
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", NOREPLY.upper())
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "noreply@github.com")
    commit(pushing, {"a.py": "a\n"})
    result = push(pushing, "public", "public-main:main")
    assert result.returncode == 0, result.stderr


def test_pre_push_hook_checks_a_push_by_url(pushing):
    url = git(pushing, "remote", "get-url", "public")
    assert_refused(push(pushing, url, "main"))


def test_pre_push_hook_allows_deleting_a_ref(pushing):
    assert push(pushing, "public", "public-main:main", "public-main:extra").returncode == 0
    result = push(pushing, "public", ":extra")
    assert result.returncode == 0, result.stderr
    assert "extra" not in remote_refs(pushing)


def test_pre_push_hook_ignores_other_remotes(pushing):
    result = push(pushing, "private", "main", "public-main")
    assert result.returncode == 0, result.stderr


def test_pre_push_guard_refuses_when_git_cannot_answer(pushing):
    unknown_root = "0" * 39 + "1"
    sha = git(pushing, "rev-parse", "public-main")
    command = [sys.executable, str(GUARD), "--public-root", unknown_root]
    result = subprocess.run(
        [*command, "--public-repo", "o/r", "public", "https://example.test/o/r"],
        cwd=pushing,
        input=f"refs/heads/a {sha} refs/heads/a {'0' * 40}\n",
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 1
    assert "push refused" in result.stderr


def private_commit_on_public_root(repo):
    git(repo, "checkout", "-q", "-b", "leak", "public-main")
    return commit(repo, {"docs/leak.md": "private\n"})


def test_pre_push_hook_checks_commits_a_stale_tracking_ref_claims_are_there(pushing):
    assert push(pushing, "public", "public-main:main").returncode == 0
    sha = private_commit_on_public_root(pushing)
    git(pushing, "update-ref", "refs/remotes/public/stale", sha)
    commit(pushing, {"a.py": "a\n"})
    before = remote_refs(pushing)
    assert_refused(push(pushing, "public", "leak:next"), "docs/leak.md")
    assert remote_refs(pushing) == before


def test_pre_push_hook_checks_everything_after_a_remote_changes_url(pushing):
    public = git(pushing, "remote", "get-url", "public")
    private = git(pushing, "remote", "get-url", "private")
    private_commit_on_public_root(pushing)
    assert push(pushing, "private", "leak").returncode == 0  # leaves refs/remotes/private/leak
    git(pushing, "remote", "set-url", "private", public)
    assert_refused(push(pushing, "private", "leak"), "docs/leak.md")
    git(pushing, "remote", "set-url", "private", private)
    assert remote_refs(pushing) == ""


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/Owner/ttc_delay_predictor",
        "https://github.com/Owner/ttc_delay_predictor.git",
        "https://github.com/Owner/ttc_delay_predictor/",
        "https://github.com/Owner/ttc_delay_predictor.git/",
        "https://user@github.com/Owner/ttc_delay_predictor.git",
        "ssh://git@github.com/Owner/ttc_delay_predictor.git",
        "ssh://git@github.com:22/Owner/ttc_delay_predictor",
        "git@github.com:Owner/ttc_delay_predictor.git",
        "git@github.com:Owner/ttc_delay_predictor",
        "HTTPS://GITHUB.COM/OWNER/TTC_Delay_Predictor.GIT",
        "C:\\mirrors\\Owner\\ttc_delay_predictor.git",
    ],
)
def test_public_repo_matches(url):
    assert guard.is_public(url, "Owner/ttc_delay_predictor")


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/Owner/ttc_delay_predictor-dev",
        "https://github.com/Owner/ttc_delay_predictor-dev.git",
        "git@github.com:Owner/ttc_delay_predictor-dev.git",
        "https://github.com/other/ttc_delay_predictor",
        "https://github.com/notOwner/ttc_delay_predictor.git",
    ],
)
def test_public_repo_does_not_match(url):
    assert not guard.is_public(url, "Owner/ttc_delay_predictor")


# Installer


@pytest.mark.parametrize("value", ["project", "a/b/c", "https://github.com/a/b", ""])
def test_install_refuses_a_malformed_public_repo(pushing, value):
    assert install(pushing, git(pushing, "rev-parse", "public-main"), value) == 1


def test_install_leaves_someone_elses_hook_alone(pushing, capsys):
    hooks = pushing.parent / "hooks"
    (hooks / "pre-push").write_bytes(b"#!/bin/sh\nexit 0\n")
    shutil.rmtree(hooks / "ttc-guard")
    assert install(pushing, git(pushing, "rev-parse", "public-main")) == 1
    assert "already" in capsys.readouterr().out
    assert (hooks / "pre-push").read_bytes() == b"#!/bin/sh\nexit 0\n"
    assert not (hooks / "ttc-guard").exists()


def test_installed_hook_works_on_a_branch_without_the_scripts(pushing):
    git(pushing, "config", "--unset", "core.hooksPath")  # use the repository's own hooks folder
    root = git(pushing, "rev-parse", "public-main")
    git(pushing, "checkout", "-q", "-b", "tools", "public-main")
    scripts = pushing / "scripts"
    scripts.mkdir()
    for name in ("pre_push_guard.py", "prepublish_check.py"):
        shutil.copyfile(ROOT / "scripts" / name, scripts / name)
    git(pushing, "add", "scripts")
    git(pushing, "commit", "-q", "-m", "tools")
    command = [sys.executable, str(scripts / "pre_push_guard.py"), "install"]
    command += ["--public-root", root, "--public-repo", "owner/project"]
    for _ in range(2):  # installing again replaces its own hook
        subprocess.run(command, check=True, capture_output=True)
    git(pushing, "checkout", "-q", "main")
    assert not scripts.joinpath("pre_push_guard.py").exists()
    hook = (pushing / ".git" / "hooks" / "pre-push").read_bytes()
    assert hook.startswith(b"#!/bin/sh\n") and b"\r" not in hook
    assert Path(sys.executable).as_posix().encode() in hook
    assert_refused(push(pushing, "public", "main"), "old history")
    result = push(pushing, "public", "public-main:main")
    assert result.returncode == 0, result.stderr
