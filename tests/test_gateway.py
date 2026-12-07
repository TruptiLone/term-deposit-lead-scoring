"""Gateway tests with a fake Triton server (no Docker or model server needed).

    python3 -m pip install -r gateway/requirements.txt pytest
    python3 -m pytest tests -q
"""
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gateway"))
import app as gw  # noqa: E402

CUSTOMER = json.loads((Path(__file__).resolve().parent.parent / "gateway" / "sample_customer.json").read_text())


def fake_triton(p_yes=0.42):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/health/ready":
            return httpx.Response(200)
        body = json.loads(request.content)
        n = body["inputs"][0]["shape"][0]
        assert body["inputs"][0]["shape"][1] == gw.N_FEATURES
        return httpx.Response(200, json={"outputs": [
            {"name": "probabilities", "datatype": "FP32", "shape": [n, 2], "data": [1 - p_yes, p_yes] * n}]})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://triton")


@pytest.fixture
def client():
    with TestClient(gw.app) as c:
        gw.app.state.client = fake_triton()
        yield c


def test_score(client):
    r = client.post("/score", json=CUSTOMER)
    assert r.status_code == 200
    assert r.json()["probability"] == 0.42
    assert r.json()["decision"] == "call"  # 0.42 >= 0.178


def test_score_batch(client):
    r = client.post("/score/batch", json={"customers": [CUSTOMER] * 70})  # > 64, so two Triton calls
    assert r.status_code == 200
    assert len(r.json()["results"]) == 70


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["triton_ready"] is True


def test_duration_is_rejected(client):
    assert client.post("/score", json={**CUSTOMER, "duration": 300}).status_code == 422


def test_unknown_category(client):
    r = client.post("/score", json={**CUSTOMER, "job": "astronaut"})
    assert r.status_code == 422 and "Allowed" in r.text
