import pytest


def prediction(id="p1", **changes):
    return {
        "id": id, "model": "sentiment", "version": "1", "ts": 1000.0, "label": "positive",
        "confidence": 0.9, "latency_ms": 7.5, "features": {"n_words": 12, "lang": "en"},
    } | changes  # fmt: skip


def send(client, *predictions):
    return client.post("/ingest/predictions", json={"predictions": list(predictions)})


def send_label(client, id, label, ts=2000.0):
    body = {"labels": [{"prediction_id": id, "label": label, "ts": ts}]}
    return client.post("/ingest/labels", json=body)


def stored(client):
    return client.get("/predictions", params={"model": "sentiment"}).json()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_prediction_is_stored_unchanged(client):
    assert send(client, prediction()).status_code == 202
    assert stored(client) == [prediction() | {"true_label": None}]


def test_sending_twice_stores_once(client):
    send(client, prediction("a"), prediction("b"))
    send(client, prediction("b"), prediction("c"))
    assert sorted(p["id"] for p in stored(client)) == ["a", "b", "c"]


def test_newest_first_and_limit(client):
    send(client, prediction("old", ts=1.0), prediction("new", ts=2.0))
    r = client.get("/predictions", params={"model": "sentiment", "limit": 1})
    assert [p["id"] for p in r.json()] == ["new"]


def test_label_may_arrive_before_its_prediction(client):
    send_label(client, "p1", "negative")
    send(client, prediction("p1"))
    assert stored(client)[0]["true_label"] == "negative"


def test_newest_label_wins_whatever_the_arrival_order(client):
    send(client, prediction("p1"))
    send_label(client, "p1", "negative", ts=10)
    send_label(client, "p1", "positive", ts=20)
    send_label(client, "p1", "negative", ts=10)  # late retry of the first one
    assert stored(client)[0]["true_label"] == "positive"


def test_models_counts_per_version(client):
    send(client, prediction("a"), prediction("b", ts=1005.0), prediction("c", version="2"))
    send_label(client, "a", "positive")
    v1, v2 = client.get("/models").json()
    assert (v1["predictions"], v1["labeled"], v1["first_ts"], v1["last_ts"]) == (2, 1, 1000, 1005)
    assert (v2["version"], v2["predictions"], v2["labeled"]) == ("2", 1, 0)


@pytest.mark.parametrize("bad", [
    {"confidence": 1.2}, {"confidence": None}, {"model": ""}, {"ts": 0}, {"latency_ms": -1},
    {"features": {"x": [1, 2]}},
])  # fmt: skip
def test_one_bad_prediction_rejects_the_batch(client, bad):
    assert send(client, prediction("good"), prediction("bad", **bad)).status_code == 422
    assert stored(client) == []


def test_batch_size_limits(client):
    assert send(client).status_code == 422
    assert send(client, *[prediction(str(i)) for i in range(1001)]).status_code == 422


def test_api_key(client, monkeypatch):
    monkeypatch.setenv("MONITOR_API_KEY", "secret")
    assert send(client, prediction()).status_code == 401
    assert client.get("/models", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/models", headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/health").status_code == 200
