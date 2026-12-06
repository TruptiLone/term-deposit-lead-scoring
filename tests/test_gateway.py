"""Gateway tests with fake Triton and fake LLM servers (no Docker, GPU or model needed).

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


def fake_llm(mode="ok"):
    def handler(request: httpx.Request) -> httpx.Response:
        if mode == "down":
            raise httpx.ConnectError("connection refused")
        if request.url.path == "/health":
            return httpx.Response(200)
        body = json.loads(request.content)
        assert body["model"] == gw.VLLM_MODEL
        assert body["messages"][0]["role"] == "system"
        return httpx.Response(200, json={"choices": [{"message": {"content": "  Two sentences.  "}}]})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://llm")


@pytest.fixture
def client():
    with TestClient(gw.app) as c:
        gw.app.state.client = fake_triton()
        gw.app.state.llm = fake_llm()
        yield c


def test_score(client):
    r = client.post("/score", json=CUSTOMER)
    assert r.status_code == 200
    assert r.json()["probability"] == 0.42
    assert r.json()["decision"] == "call"  # 0.42 >= 0.178


def test_explain_with_llm(client):
    r = client.post("/explain", json=CUSTOMER)
    assert r.status_code == 200
    body = r.json()
    assert body["probability"] == 0.42
    assert body["explanation"] == "Two sentences."
    assert body["llm_error"] is None


def test_explain_when_llm_down_still_scores(client):
    gw.app.state.llm = fake_llm("down")
    r = client.post("/explain", json=CUSTOMER)
    assert r.status_code == 200
    body = r.json()
    assert body["probability"] == 0.42 and body["decision"] == "call"
    assert body["explanation"] is None
    assert "ConnectError" in body["llm_error"]


def test_explain_when_llm_not_configured(client):
    gw.app.state.llm = None
    body = client.post("/explain", json=CUSTOMER).json()
    assert body["explanation"] is None and "VLLM_URL" in body["llm_error"]


def test_health_reports_llm(client):
    assert client.get("/health").json()["llm"] == "ready"
    gw.app.state.llm = fake_llm("down")
    r = client.get("/health")
    assert r.status_code == 200  # the LLM is optional, so health stays green
    assert r.json()["llm"].startswith("not reachable")


def test_duration_is_rejected(client):
    assert client.post("/score", json={**CUSTOMER, "duration": 300}).status_code == 422


def test_unknown_category(client):
    r = client.post("/score", json={**CUSTOMER, "job": "astronaut"})
    assert r.status_code == 422 and "Allowed" in r.text
