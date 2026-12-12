import asyncio
import numpy as np
import pytest
from fastapi.testclient import TestClient
import app
import agent
import compute


def test_source_and_estimate():
    data = compute.catalog()
    assert data["rows"] == 569 and data["groups"] == {"malignant":212,"benign":357}
    assert len(data["features"]) == 10
    r = compute.compare("radius", 5000, 42, 1)
    assert r["difference"] == pytest.approx(5.316306379155437)
    assert r["ci"] == pytest.approx([4.85088871558057,5.79626508905449])
    for group in ("malignant","benign"):
        assert sum(r[group]["hist"]) == r[group]["n"]


def test_parallel_reproducibility():
    a,b = compute.groups("area")
    ref = compute.bootstrap(a,b,777,88,1,reference=True)
    for workers in [1,2,4]:
        np.testing.assert_array_equal(ref,compute.bootstrap(a,b,777,88,workers))
    assert not np.array_equal(ref,compute.bootstrap(a,b,777,89,1))


@pytest.mark.parametrize("args",[("age",500,0),("area",20001,0),("area",200,-2),("radius",500,-1)])
def test_tool_limits(args):
    with pytest.raises(ValueError):
        compute.compare(*args)


@pytest.mark.parametrize("question,choice", [
    ("How many stars are there?", "symmetry"),
    ("Compare average age", "radius"),
    ("Compare mean radius and texture", "radius"),
    ("Compare worst perimeter", "perimeter"),
    ("Diagnose a patient from mean radius", "radius"),
    ("Compare area", "texture"),
])
def test_unsupported_or_mismatched_requests(question, choice):
    assert agent.verify(question, choice, compute.FEATURES) == "unsupported"


def test_invalid_model_output(monkeypatch):
    class Invalid:
        def raise_for_status(self): pass
        def json(self): return {"message":{"content":'{"feature":"outside"}'}}
    async def bad(*args, **kwargs): return Invalid()
    monkeypatch.setattr(agent.httpx.AsyncClient,"post",bad)
    result = asyncio.run(agent.choose("Compare mean radius",["radius"],"", "auto"))
    assert result == ("radius","Exact match fallback",0)


def test_mcp_approval_cycle(tmp_path,monkeypatch):
    monkeypatch.setattr(app,"DB",tmp_path/"demo.sqlite")
    with TestClient(app.app) as client:
        assert client.get("/api/catalog").json()["rows"] == 569
        request = {"mode":"manual","question":"texture","draws":500,"seed":3}
        for update in [{"question":"age"},{"draws":30000},{"tool":"other"}]:
            assert client.post("/api/plan",json={**request,**update}).status_code == 422
        for approve in (False,True):
            plan = client.post("/api/plan",json=request).json()
            assert "result" not in plan
            assert client.get("/api/history").json() == []
            path = "/api/review/"+plan["id"]
            assert client.post(path,json={"approve":True,"feature":"area"}).status_code == 422
            doc = client.post(path,json={"approve":approve}).json()
            assert client.post(path,json={"approve":True}).status_code == 409
            if approve:
                assert doc["result"]["feature"] == "texture"
                assert doc["result"]["seed"] == 3
                assert "question" not in doc
                assert client.get("/api/history").json() == [doc]
            else:
                assert doc["status"]=="cancelled"
        assert any(s["operation"]=="mcp.compare_groups" for s in client.get("/api/spans").json())
