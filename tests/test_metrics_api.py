import pytest

WHO = {"model": "m", "version": "1"}


def add(client, start, count, words=lambda i: i % 50, right=True, latency=5.0):
    """One prediction per second from `start`, each with a true label."""
    ids = [f"{start}-{i}" for i in range(count)]
    predictions = [
        WHO | {"id": id, "ts": start + i, "label": "a", "confidence": 0.9, "latency_ms": latency,
               "features": {"n_words": words(i)}}
        for i, id in enumerate(ids)
    ]  # fmt: skip
    true_label = "a" if right else "b"
    labels = [{"prediction_id": id, "label": true_label, "ts": 1.0} for id in ids]
    assert client.post("/ingest/predictions", json={"predictions": predictions}).is_success
    assert client.post("/ingest/labels", json={"labels": labels}).is_success


def get(client, path, **params):
    return client.get(path, params=WHO | params)


def test_metrics_per_window_including_empty_ones(client):
    add(client, 1000, 100)
    add(client, 1200, 100, right=False, latency=50)
    body = get(client, "/metrics", start=1000, end=1300, window=100).json()
    first, gap, last = body["windows"]
    assert (first["start"], first["predictions"], first["accuracy"], first["ece"]) == (
        1000, 100, 1.0, 0.1,
    )  # fmt: skip
    assert (gap["predictions"], gap["accuracy"]) == (0, None)
    assert (last["accuracy"], last["ece"], last["latency_p95_ms"]) == (0.0, 0.9, 50)
    assert (body["overall"]["predictions"], body["overall"]["accuracy"]) == (200, 0.5)


def test_end_of_range_is_excluded_and_versions_are_separate(client):
    add(client, 1000, 100)
    r = get(client, "/metrics", start=1000, end=1050, window=50).json()
    assert r["overall"]["predictions"] == 50
    r = get(client, "/metrics", start=1000, end=1050, version="2").json()
    assert r["overall"]["predictions"] == 0


def test_drift_against_reference(client):
    add(client, 1000, 500)
    add(client, 2000, 200)
    add(client, 3000, 200, words=lambda i: 100 + i)
    r = client.put("/reference", json=WHO | {"start": 1000, "end": 1500})
    assert r.json()["predictions"] == 500
    same = get(client, "/drift", start=2000, end=2200).json()
    changed = get(client, "/drift", start=3000, end=3200).json()
    assert (same["reference_predictions"], same["current_predictions"]) == (500, 200)
    assert same["features"]["n_words"]["level"] == "stable"
    assert changed["features"]["n_words"]["level"] == "major"
    assert changed["confidence"]["level"] == changed["label"]["level"] == "stable"
    empty = get(client, "/drift", start=9000, end=9100).json()
    assert empty["confidence"]["level"] == "not_enough_data"


def test_accuracy_drop_with_unchanged_inputs(client):
    add(client, 1000, 500)
    add(client, 2000, 100, right=False)
    client.put("/reference", json=WHO | {"start": 1000, "end": 1500})
    body = get(client, "/drift", start=2000, end=2100).json()
    assert body["features"]["n_words"]["level"] == "stable"
    assert (body["accuracy"]["level"], body["accuracy"]["drop"]) == ("major", 1.0)


def test_drift_needs_a_reference(client):
    assert get(client, "/drift").status_code == 404


def test_reference_needs_enough_data(client):
    add(client, 1000, 99)
    r = client.put("/reference", json=WHO | {"start": 1000, "end": 2000})
    assert r.status_code == 422


@pytest.mark.parametrize("params", [
    {"start": 10, "end": 10}, {"start": 0, "end": 1e9, "window": 1}, {"window": 0},
])  # fmt: skip
def test_bad_ranges(client, params):
    assert get(client, "/metrics", **params).status_code == 422


def test_drift_of_the_newest_predictions_is_not_diluted_by_older_ones(client):
    add(client, 1000, 1000)
    assert client.put("/reference", json=WHO | {"start": 1000, "end": 2000}).is_success
    add(client, 3000, 1000)  # healthy
    add(client, 4000, 100, words=lambda i: 100 + i % 50)  # the problem starts
    whole_period = get(client, "/drift", start=3000, end=4100).json()
    newest = get(client, "/drift", last=100).json()
    assert newest["current_predictions"] == 100
    assert newest["features"]["n_words"]["level"] == "major"
    assert newest["features"]["n_words"]["psi"] > whole_period["features"]["n_words"]["psi"]
