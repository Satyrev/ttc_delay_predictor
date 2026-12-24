from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]


def _pins() -> dict[str, str]:
    pins = {}
    for line in (ROOT / "docker" / "constraints.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, _, version = line.partition("==")
            pins[name.strip().lower()] = version.strip()
    return pins


def test_docker_constraints_match_bundle_versions():
    versions = joblib.load(ROOT / "serving" / "model.joblib")["versions"]
    pins = _pins()
    for pkg in ("scikit-learn", "pandas", "numpy"):
        assert pins[pkg] == versions[pkg]
    for pkg in ("fastapi", "uvicorn", "pydantic", "holidays", "tzdata"):
        assert pkg in pins


def test_holidays_pin_matches_installed():
    # future holiday flags depend on the holidays release
    from importlib.metadata import version

    assert _pins()["holidays"] == version("holidays")


def test_dockerfile_installs_serve_extra_only():
    text = (ROOT / "Dockerfile").read_text()
    assert ".[serve]" in text
    assert "-c docker/constraints.txt" in text
    assert ".[dev]" not in text
    assert ".[train]" not in text


def test_dockerfile_uses_port_env():
    lines = (ROOT / "Dockerfile").read_text().splitlines()
    # shell form, so ${PORT} expands; exec keeps uvicorn as PID 1
    assert (
        "CMD exec uvicorn --factory ttcdelay.api:app_from_env --host 0.0.0.0 --port ${PORT:-8000}"
        in lines
    )
    assert "EXPOSE 8000" in lines
    check = lines[next(i for i, ln in enumerate(lines) if ln.startswith("HEALTHCHECK")) + 1]
    assert "os.environ.get('PORT','8000')" in check


def test_dockerignore_excludes_data():
    lines = {
        ln.strip().rstrip("/")
        for ln in (ROOT / ".dockerignore").read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    }
    for entry in ("raw", "data", "models", "mlruns", "mlartifacts", "mlflow.db", ".venv", ".git"):
        assert entry in lines
