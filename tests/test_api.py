import pytest
from fastapi.testclient import TestClient

from sb_glosser import api, compose


@pytest.fixture
def client(data_dir):
    return TestClient(api.app)


def test_health(client):
    assert client.get("/api/health").json()["ok"] is True


def test_gloss_without_model_is_409(client):
    res = client.post("/api/gloss", json={"text": "Сәлем"})
    assert res.status_code == 409
    assert "обучен" in res.json()["detail"]


def test_gloss_with_model(client, monkeypatch):
    monkeypatch.setattr(
        compose.model_mod,
        "predict",
        lambda sentences: [[{"gloss": w.upper()} for w in words] for words in sentences],
    )
    res = client.post("/api/gloss", json={"text": "Сәлем бала. Қалайсың?"})
    assert res.status_code == 200
    assert [s["gloss"] for s in res.json()["sentences"]] == ["СӘЛЕМ БАЛА", "ҚАЛАЙСЫҢ ?"]
    assert client.post("/api/gloss", json={"text": "   "}).json() == {"sentences": []}
    assert client.post("/api/gloss", json={"text": "а" * 20_001}).status_code == 413


def test_dataset_crud(client):
    assert client.get("/api/dataset/stats").json()["examples"] == 2
    res = client.post("/api/dataset", json={"tokens": ["Сәлем"], "labels": ["СӘЛЕМ"]})
    assert res.status_code == 201 and res.json()["index"] == 2
    bad = client.post("/api/dataset", json={"tokens": ["а", "б"], "labels": ["А"]})
    assert bad.status_code == 422
    put = client.put("/api/dataset/2", json={"tokens": ["Сәлем"], "labels": ["САЛЕМ"]})
    assert put.json()["row"]["labels"] == ["САЛЕМ"]
    assert client.get("/api/dataset", params={"q": "сәлем"}).json()["total"] == 1
    assert client.get("/api/glosses", params={"q": "са"}).json()[0]["gloss"] == "САЛЕМ"
    assert client.delete("/api/dataset/2").status_code == 200
    assert client.delete("/api/dataset/2").status_code == 404


def test_model_info_untrained(client):
    info = client.get("/api/model").json()
    assert info["trained"] is False and info["dataset_changed"] is False


def test_train_status_idle(client):
    assert client.get("/api/train").json()["running"] is False
    assert client.delete("/api/train").status_code == 409


def test_compose_after_edit(client):
    tokens = [
        {"word": "Мен", "gloss": "МЕН", "kind": "word"},
        {"word": "бармаймын", "gloss": "БАРУ", "kind": "word", "neg": True},
        {"word": "3", "kind": "number"},
    ]
    res = client.post("/api/compose", json={"tokens": tokens, "question": True}).json()
    assert res["gloss"] == "МЕН БАРУ емес 3 ?"
    bad = client.post("/api/compose", json={"tokens": [{"word": "а", "kind": "x"}]})
    assert bad.status_code == 422


def test_frontend_pages_served(tmp_path):
    from fastapi import FastAPI

    (tmp_path / "index.html").write_text("index")
    (tmp_path / "model.html").write_text("model page")
    (tmp_path / "404.html").write_text("not found")
    (tmp_path / "model").mkdir()  # Next кладёт сюда служебные .txt
    app = FastAPI()
    api._mount_frontend(app, tmp_path)
    client = TestClient(app)
    assert client.get("/").text == "index"
    assert client.get("/model").text == "model page"
    assert client.get("/model/").text == "model page"
    assert client.head("/model").status_code == 200
    assert client.get("/nope").status_code == 404
