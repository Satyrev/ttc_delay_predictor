from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_render_blueprint():
    blueprint = yaml.safe_load((ROOT / "render.yaml").read_text())
    (service,) = blueprint["services"]
    assert service["type"] == "web"
    assert service["name"] == "ttc-delay-api"
    assert service["runtime"] == "docker"
    assert service["plan"] == "free"
    assert service["region"] == "ohio"
    assert service["dockerfilePath"] == "./Dockerfile"
    assert service["healthCheckPath"] == "/health"
    assert service["autoDeployTrigger"] == "checksPass"
    assert service["envVars"] == [
        {"key": "TTC_TRUSTED_CLIENT_TOKEN", "generateValue": True},
        {"key": "TTC_GLOBAL_RATE_LIMIT_PER_MIN", "value": "60"},
        {"key": "TTC_PROXY_HOPS", "value": "3"},
    ]
