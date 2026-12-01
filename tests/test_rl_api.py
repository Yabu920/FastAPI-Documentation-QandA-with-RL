from docqa.config import Config
from docqa.rl import FEATURE_DIM, LinUCB


def test_adaptive_api_and_summary(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from server import app as module

    cfg = Config.load("configs/rl-offline.json")
    path = tmp_path / "config.json"
    cfg.dump(path)
    monkeypatch.setenv("DOCQA_CONFIG", str(path))
    learner = LinUCB()
    learner.update(0, [1] * FEATURE_DIM, 1)
    summary = {"settings": cfg.to_dict(), "results": []}
    checkpoints = [dict(seed=0, **learner.checkpoint())]
    monkeypatch.setattr(
        module,
        "_rl_artifact",
        lambda name: summary if name == "summary.json" else checkpoints,
    )
    with TestClient(module.app) as client:
        assert client.get("/rl/summary").json() == summary
        result = client.post("/rl/ask", json={"question": "How do I use CORS?"})
        assert result.status_code == 200
        data = result.json()
        assert data["rl"]["action"] == 0
        assert data["abstained"]
        assert data["timings"]["generation"] == 0
        assert client.post("/rl/ask", json={"question": ""}).status_code == 422
        assert (
            client.post("/ask", json={"question": "How do I use CORS?"}).status_code
            == 200
        )


def test_experimental_api_is_separate_and_config_bound(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from server import app as module

    cfg = Config.load("configs/rl-offline.json")
    path = tmp_path / "config.json"
    cfg.dump(path)
    monkeypatch.setenv("DOCQA_CONFIG", str(path))
    learner = LinUCB()
    learner.update(0, [1, 0, 0, 0, 0], 1)
    summary = {
        "settings": cfg.to_dict(),
        "test_used": False,
        "reward_changed": False,
        "scaler": {"mean": [0] * 4, "scale": [1] * 4},
        "results": [],
    }
    checkpoints = [dict(seed=0, **learner.checkpoint())]
    monkeypatch.setattr(
        module,
        "_context_artifact",
        lambda name: summary if name == "summary.json" else checkpoints,
    )
    with TestClient(module.app) as client:
        assert client.get("/rl/context/summary").json() == summary
        response = client.post(
            "/rl/context/ask", json={"question": "How do I use CORS?"}
        )
        assert response.status_code == 200
        assert response.json()["rl"]["policy"] == "experimental_scaled_context"
        assert response.json()["rl"]["warning"]
        assert response.json()["rl"]["seed"] == 0
        assert client.post("/rl/context/ask", json={"question": ""}).status_code == 422
        summary["settings"] = {}
        assert (
            client.post(
                "/rl/context/ask", json={"question": "How do I use CORS?"}
            ).status_code
            == 409
        )
        assert (
            client.post("/ask", json={"question": "How do I use CORS?"}).status_code
            == 200
        )


def test_quality_summary_available_and_missing(tmp_path, monkeypatch):
    import json

    from fastapi.testclient import TestClient

    from server import app as module

    monkeypatch.setenv("DOCQA_CONFIG", "configs/rl-offline.json")
    path = tmp_path / "summary.json"
    monkeypatch.setattr(module, "QUALITY_SUMMARY_PATH", path)
    summary = {
        "evaluation_split": "val",
        "test_used": False,
        "reward_changed": False,
        "results": [],
    }
    with TestClient(module.app) as client:
        assert client.get("/rl/quality/summary").status_code == 503
        path.write_text(json.dumps(summary), encoding="utf-8")
        assert client.get("/rl/quality/summary").json() == summary
        summary["test_used"] = True
        path.write_text(json.dumps(summary), encoding="utf-8")
        assert client.get("/rl/quality/summary").status_code == 503
        assert (
            client.post("/ask", json={"question": "How do I use CORS?"}).status_code
            == 200
        )
