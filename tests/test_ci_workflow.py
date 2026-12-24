from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text("utf-8"))


def test_ci_blocks_fork_model_changes():
    workflow = _load("model-guard.yml")
    # YAML 1.1 reads the key "on" as True. pull_request, not pull_request_target: GitHub blocks
    # the latter in public repos by default (December 2026). A fork can edit this copy, so it is
    # a tripwire; reviewing the diff before merging is the protection.
    assert list(workflow[True]) == ["pull_request"]
    assert workflow[True]["pull_request"]["types"] == ["opened", "synchronize", "reopened"]
    assert workflow["permissions"] == {"contents": "read", "pull-requests": "read"}
    (job,) = workflow["jobs"].values()
    assert "permissions" not in job
    assert job["if"] == "github.event.pull_request.head.repo.full_name != github.repository"
    (step,) = job["steps"]
    assert "uses" not in step  # no checkout: pull request code must never run here
    script = step["run"]
    assert "${{" not in script
    for name in ("set -euo pipefail", "--paginate", "previous_filename", "serving/", "exit 1"):
        assert name in script
    assert "[Jj][Oo][Bb][Ll][Ii][Bb]" in script and "[Pp][Kk][Ll]" in script


def test_model_guard_fails_closed_and_prints_names_inertly():
    (job,) = _load("model-guard.yml")["jobs"].values()
    (step,) = job["steps"]
    assert step["env"]["CHANGED"] == "${{ github.event.pull_request.changed_files }}"
    script = step["run"]
    # The files endpoint stops at 3000 names, so a bigger pull request cannot be checked.
    assert '[[ ! "$CHANGED" =~ ^[0-9]+$ ]]' in script
    assert "CHANGED >= 3000" in script
    assert script.index("CHANGED >= 3000") < script.index("gh api")
    # A fork picks the names: workflow commands stay off while they are printed.
    stop = script.index('echo "::stop-commands::$token"')
    assert stop < script.index('echo "$blocked"') < script.index('echo "::$token::"')


def test_ci_workflow_no_longer_holds_the_guard():
    text = (WORKFLOWS / "ci.yml").read_text("utf-8")
    for name in ("fork", "serving/model", ".pkl", "fetch-depth"):
        assert name not in text
