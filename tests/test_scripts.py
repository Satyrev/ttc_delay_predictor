"""``scripts/smoke_public.py`` (API mocked) and ``scripts/prepublish_check.py`` (throwaway repos).

Planted secrets are assembled at run time, so this file never trips the check itself.
"""

import importlib.util
import subprocess
from pathlib import Path

import pytest
import responses

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.example.test"
TOKEN = "ghp_" + "abcd" + "0123456789" * 2 + "0123456789"[:8] + "wxyz"  # 36 after the prefix


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


smoke = load("smoke_public")
prepublish = load("prepublish_check")


HEALTH = {
    "model": "logistic",
    "data_end": "2026-11-29",
    "servable_from": "2026-04-08",
    "servable_until": "2027-02-13",
    "days_left": 52,
    "expired": False,
    "threshold": 0.13,
}


@responses.activate
def test_smoke_public_ok_and_fail(capsys):
    responses.get(f"{API}/health", json=HEALTH)
    responses.get(
        f"{API}/predict/day",
        json={"line": "1", "date": "2027-02-12", "threshold": 0.13, "hours": []},
    )
    assert smoke.main([API, "--timeout", "5"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("OK model=logistic servable_until=2027-02-13 wake_seconds=")
    assert " day_seconds=" in out
    assert responses.calls[1].request.params == {"line": "1", "date": "2027-02-12"}

    responses.replace(responses.GET, f"{API}/health", status=500)
    assert smoke.main([API]) == 1
    assert capsys.readouterr().out == "FAIL: the API answered HTTP 500\n"


@responses.activate
def test_smoke_public_fails_when_the_day_is_refused(capsys):
    responses.get(f"{API}/health", json=HEALTH)
    responses.get(f"{API}/predict/day", status=422, json={"detail": "outside the window"})
    assert smoke.main([API]) == 1
    assert capsys.readouterr().out == "FAIL: outside the window\n"


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def commit(repo, files, message="change"):
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
        git(repo, "add", "-f", name)
    git(repo, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q")
    for key, value in {
        "user.name": "Test",
        "user.email": "author@example.test",
        "commit.gpgsign": "false",
        "core.autocrlf": "false",
        "core.hooksPath": str(tmp_path / "no-hooks"),
    }.items():
        git(path, "config", key, value)
    commit(path, {"README.md": "hello\n", "serving/model.joblib": b"\x00model"}, "initial")
    return path


def run(repo, capsys):
    code = prepublish.main(["--repo", str(repo)])
    return code, capsys.readouterr().out


def section(report, number):
    return report.split(f"\n({number}) ")[1].split(f"\n({number + 1}) ")[0]


def test_prepublish_passes_a_clean_repo(repo, capsys):
    env_names = 'TTC_API_URL = "http://127.0.0.1:8000"\nTTC_RATE_LIMIT_PER_MIN=30\n'
    code_like = 'password = os.environ["PW"]\napi_key = None\nif secret == "x":\n    pass\n'
    commit(
        repo,
        {"env.md": env_names, "code.py": code_like},
        "docs\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
    )
    code, out = run(repo, capsys)
    assert code == 0, out
    for number in (1, 2, 3, 4):
        assert "none" in section(out, number)
    assert "author@example.test" in section(out, 5)
    assert "noreply" in section(out, 5)
    assert "serving/model.joblib" in section(out, 6) and "ECCC" in section(out, 6)


def test_prepublish_flags_planted_secret_and_data_file(repo, capsys):
    commit(repo, {"data/x.csv": "a,b\n"}, "add data")
    commit(repo, {"notes.txt": f"token: {TOKEN}\n"}, "add token")
    git(repo, "rm", "-q", "data/x.csv", "notes.txt")  # deleted later: still in history
    git(repo, "commit", "-q", "-m", "remove")
    code, out = run(repo, capsys)
    assert code == 1
    assert "data/x.csv" in section(out, 1)
    assert "notes.txt" in section(out, 3) and "ghp_abcd…wxyz" in section(out, 3)
    assert TOKEN not in out


@pytest.mark.parametrize(
    "name, line",
    [
        ("id.txt", "AKIA" + "ABCDEFGH" * 2),
        ("key.pem", "-----BEGIN RSA " + "PRIVATE KEY-----"),
        ("t.txt", "github_pat_" + "a1B2" * 10),
        ("a.py", "pass" + 'word = "hunter2hunter2"'),
        ("b.env.sh", "API" + "_KEY=hunter2hunter2"),
        ("c.toml", "client_sec" + "ret = 'hunter2hunter2'"),
    ],
)
def test_prepublish_flags_each_secret_pattern(repo, capsys, name, line):
    commit(repo, {name: line + "\n"})
    code, out = run(repo, capsys)
    assert code == 1
    assert name in section(out, 3)
    assert "hunter2hunter2" not in out


def test_prepublish_masks_every_secret_on_a_long_line(repo, capsys):
    other = "ghp_" + "Z" * 36
    commit(repo, {"long.txt": f"{'x ' * 60}{TOKEN} {other}\n"})
    code, out = run(repo, capsys)
    assert code == 1
    assert TOKEN[:12] not in out and other[:12] not in out


def test_prepublish_scans_commit_messages(repo, capsys):
    commit(repo, {"f.txt": "x\n"}, f"oops {TOKEN}")
    code, out = run(repo, capsys)
    assert code == 1
    assert "(commit message)" in section(out, 3) and TOKEN not in out


def test_prepublish_flags_a_large_blob_on_another_branch(repo, capsys):
    git(repo, "checkout", "-q", "-b", "side")
    commit(repo, {"big.bin": b"\x00" * (5 * 1024 * 1024 + 1)})
    git(repo, "checkout", "-q", "-")
    code, out = run(repo, capsys)
    assert code == 1
    assert "big.bin" in section(out, 2) and "5.0 MB" in section(out, 2)


def test_prepublish_lists_emails_in_files_without_failing(repo, capsys):
    commit(repo, {"contact.md": "write to someone@example.test\n"})
    code, out = run(repo, capsys)
    assert code == 0
    assert "someone@example.test" in section(out, 4) and "contact.md" in section(out, 4)


def test_prepublish_refuses_a_non_repository(tmp_path, capsys):
    assert prepublish.main(["--repo", str(tmp_path)]) == 2
    assert "not" in capsys.readouterr().out


# Fix round 1. Names are split ("PASS" + "WORD") so this file never trips the check itself.
PW = "PASS" + "WORD"
SEC = "SEC" + "RET"
TOK = "TOK" + "EN"
KEY = "API" + "_KEY"
V = "Zq9vXw7Lm3Tn"  # the planted value; it must never be printed


@pytest.mark.parametrize(
    "name, line",
    [
        ("a.env.sh", f"AWS_{SEC}_ACCESS_KEY={V}"),
        ("a.sh", f"export {SEC}_{TOK}={V}"),
        ("a.ini", f"DB_{PW}={V}"),
        ("a.yml", f"{PW.lower()}: {V}"),
        ("a.yaml", f"  db_{PW.lower()}: '{V}'  # prod"),
        ("a.json", f'{{"{PW.lower()}": "{V}"}}'),
        ("b.json", f'{{"{KEY.lower()}": "{V}"}}'),
        ("a.py", f'{PW.lower()}: str = "{V}"'),
        ("b.py", f'{TOK.lower()}: str | None = "{V}"'),
        ("c.py", f"{TOK.lower()} = '{V}'"),
        ("d.py", f'cfg["{KEY.lower()}"] = "{V}"'),
        ("a.cfg", f"{PW}=a${V}=b%c"),
        ("e.py", f'{PW.lower()} = "${V}"'),
        ("f.py", f'{PW.lower()} = "{{{V}}}"'),
        ("g.py", f'{PW.lower()} = "<{V}>"'),
        ("h.py", f'{PW.lower()} = "%{V}"'),
        ("i.py", f'{PW.lower()} = f"{V}{{suffix}}"'),
        ("j.py", f'run("{PW}={V}")'),
        ("b.sh", f'{PW}="ab\\"{V}"'),
        ("c.json", f'{{"cmd": "{PW}=\\"{V}\\""}}'),
        ("n.ipynb", f'    "{PW.lower()} = \\"{V}\\"\\n",'),
        ("u.txt", f"postgres://admin:{V}@db.internal.example.com/app"),
        ("u2.txt", f"redis://:{V}@localhost:6379"),
    ],
)
def test_prepublish_flags_common_secret_forms_without_printing_them(repo, capsys, name, line):
    commit(repo, {name: line + "\n"})
    code, out = run(repo, capsys)
    assert code == 1, out
    assert name in section(out, 3)
    assert V[:4] not in out and V[-4:] not in out


@pytest.mark.parametrize(
    "token",
    [f"gh{kind}_" + "Ab1" * 12 for kind in "pousr"]
    + ["ASIA" + "ABCDEFGH" * 2, "sk-" + "Ab1" * 10, "sk-" + "proj-" + "Ab1_" * 8],
)
def test_prepublish_flags_each_token_prefix(repo, capsys, token):
    commit(repo, {"t.txt": f"use {token} here\n"})
    code, out = run(repo, capsys)
    assert code == 1
    assert "t.txt" in section(out, 3) and token not in out


@pytest.mark.parametrize(
    "name, line",
    [
        ("a.py", f'{TOK}_ENV = "TTC_TRUSTED_CLIENT_{TOK}"'),
        ("b.py", f'{TOK}_LIMIT_ENV = "TTC_TRUSTED_RATE_LIMIT_PER_MIN"'),
        ("i.py", f'{TOK}_CAP_ENV = "TTC_GLOBAL_RATE_LIMIT_PER_MIN"'),
        ("g.py", f'{TOK}_HEADER = "X-TTC-Client-{TOK.title()}"'),
        ("h.py", f'name = st.{SEC.lower()}s["TTC_CLIENT_{TOK}"] or "TTC_CLIENT_{TOK}"'),
        ("b.md", f'TTC_CLIENT_{TOK} = "..."'),
        ("a.sh", f"{TOK}=${TOK}"),
        ("b.sh", f"{TOK}=${{MY_{TOK}}}"),
        ("c.sh", f"{PW}=<your-password>"),
        ("a.yml", f"{TOK.lower()}: ${{{{ secrets.GH_{TOK} }}}}"),
        ("c.py", f"{TOK.lower()}: str | None = None"),
        ("d.py", f"client({TOK.lower()}={TOK.lower()})"),
        ("e.py", f"def f({TOK.lower()}: str) -> None:"),
        ("f.py", f'{SEC.lower()}s = st.{SEC.lower()}s["TTC_API_URL"]'),
        ("a.md", f"**{SEC} patterns**: private-key headers"),
        ("u.txt", "http://127.0.0.1:8000/predict and git@github.com:me/repo.git"),
    ],
)
def test_prepublish_ignores_names_and_placeholders(repo, capsys, name, line):
    commit(repo, {name: line + "\n"})
    code, out = run(repo, capsys)
    assert code == 0, out


def test_prepublish_masks_the_whole_value_and_every_match(repo, capsys):
    commit(repo, {"a.cfg": f"{PW}={V},tail{V[::-1]} {SEC}={V[::-1]}\n"})
    code, out = run(repo, capsys)
    assert code == 1
    assert V[-4:] not in out and V[::-1][:4] not in out and V[::-1][-4:] not in out


def test_prepublish_masks_the_body_of_a_one_line_private_key(repo, capsys):
    header = "-----BEGIN " + "PRIVATE KEY-----"
    commit(repo, {"k.json": f'{{"k": "{header}\\n{V}\\n"}}\n'})
    code, out = run(repo, capsys)
    assert code == 1
    assert header in out and V not in out


def test_prepublish_does_not_print_url_credentials_as_an_email(repo, capsys):
    commit(repo, {"u.txt": f"smtp://bot:{V}@mail.example.com\n"}, f"see {PW}={V}@x.example.com")
    code, out = run(repo, capsys)
    assert code == 1
    assert V not in out


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be"])
def test_prepublish_decodes_utf16_files(repo, capsys, encoding):
    text = f"contact who@example.test\n{PW}={V}\n"
    commit(repo, {"w.txt": text.encode(encoding)})
    code, out = run(repo, capsys)
    assert code == 1, out
    assert "w.txt" in section(out, 3) and V not in out
    assert "who@example.test" in section(out, 4)
    assert "1 decoded as UTF-16" in out.splitlines()[-1]


def test_prepublish_scans_plain_runs_inside_binaries_and_counts_the_rest(repo, capsys):
    commit(repo, {"blob.bin": b"\x00\x01" + TOKEN.encode() + b"\x00\xff"})
    code, out = run(repo, capsys)
    assert code == 1
    assert "blob.bin" in section(out, 3) and TOKEN not in out
    assert "blob.bin" in out.split("Not fully scanned")[1]
    # blob.bin and the fixture's serving/model.joblib
    assert "0 decoded as UTF-16, 2 not fully scanned" in out.splitlines()[-1]


def test_prepublish_scans_annotated_tag_messages(repo, capsys):
    git(repo, "tag", "-a", "v1", "-m", f"release by rel@example.test with {TOKEN}")
    code, out = run(repo, capsys)
    assert code == 1
    assert "(tag v1)" in section(out, 3) and TOKEN not in out
    assert "rel@example.test" in section(out, 4)


def test_prepublish_lists_emails_from_commit_messages(repo, capsys):
    commit(repo, {"f.txt": "x\n"}, "thanks\n\nReviewed-by: rev@example.test")
    code, out = run(repo, capsys)
    assert code == 0
    assert "rev@example.test" in section(out, 4)


def test_prepublish_ignores_a_token_prefix_on_its_own(repo, capsys):
    commit(repo, {"a.py": f'{TOK} = "ghp_" + rest\n{KEY} = "sk-" + rest\n'})
    code, out = run(repo, capsys)
    assert code == 0, out


@pytest.mark.parametrize(
    ("secret", "shown"),
    [
        ("abcdefghijklmnopqrstuvw", "abcd…"),  # 23 characters: only the first 4
        ("hunter22", "hunt…"),
        ("abcdefghijklmnopqrstuvwx", "abcdefgh…uvwx"),  # 24: first 8 and last 4
        ("ghp_" + "A" * 36, "ghp_AAAA…AAAA"),
    ],
)
def test_prepublish_mask_hides_more_of_short_secrets(secret, shown):
    assert prepublish.mask(secret) == shown
