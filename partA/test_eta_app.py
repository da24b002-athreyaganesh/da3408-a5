"""
test_eta_app.py -- pytest suite for eta_app.py (Part A2). Run from the project root:
    pytest -q partA/test_eta_app.py
Each test asserts the *behaviour* the handout asks for, so it fails if that behaviour breaks.
"""
import os
import re
import sys
import uuid
from pathlib import Path

import joblib
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if "ETA_MODEL" not in os.environ:          # works from the project root or from partA/
    for cand in (Path.cwd() / "data/eta_v1.joblib", HERE / "data/eta_v1.joblib", HERE.parent / "data/eta_v1.joblib"):
        if cand.exists():
            os.environ["ETA_MODEL"] = str(cand)
            break

import eta_app                             # noqa: E402  (import after ETA_MODEL is set)
from fastapi.testclient import TestClient  # noqa: E402

URL = "/v1/models/eta:predict"
GOOD = {"distance_km": 12.5, "n_stops": 4, "hour": 8, "weekday": 2,
        "traffic_index": 0.6, "rain": 1, "weight_kg": 7.5}


@pytest.fixture(scope="module")
def client():
    with TestClient(eta_app.app) as c:
        yield c


def row(**overrides):
    return {**GOOD, **overrides}


def expected(rows):
    """Ground truth computed straight from the bundle, independent of the API."""
    b = joblib.load(os.environ.get("ETA_MODEL", "data/eta_v1.joblib"))
    X = pd.DataFrame(rows)[b["feature_columns"]]
    return [round(float(v), 1) for v in b["model"].predict(X)]


def assert_validation_error(r):
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["error"] == "validation_failed"
    assert isinstance(body["details"], list) and body["details"]
    assert all({"field", "msg"} <= d.keys() for d in body["details"])
    assert body["request_id"] == r.headers["X-Request-ID"]
    return body


# ---------------------------------------------------------------- happy path
def test_healthz_reports_model_version(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": eta_app.MODEL_VERSION}


def test_valid_request_returns_rounded_prediction(client):
    r = client.post(URL, json={"instances": [GOOD]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"predictions", "model_version", "request_id"}
    assert body["model_version"] == eta_app.MODEL_VERSION
    assert body["predictions"] == expected([GOOD])
    assert body["predictions"][0] == round(body["predictions"][0], 1)          # one decimal


def test_batch_order_is_preserved(client):
    rows = [row(distance_km=d, n_stops=s) for d, s in [(3, 1), (150, 20), (40, 9), (0.1, 60), (90, 2)]]
    fwd = client.post(URL, json={"instances": rows}).json()["predictions"]
    rev = client.post(URL, json={"instances": rows[::-1]}).json()["predictions"]
    assert fwd == expected(rows)
    assert rev == fwd[::-1]
    assert len(set(fwd)) > 1                     # the rows really differ, so order matters


# ---------------------------------------------------------------- invalid input (three kinds + ranges)
@pytest.mark.parametrize("field,value", [
    ("distance_km", 0.05), ("distance_km", 500.1), ("n_stops", 0), ("n_stops", 61),
    ("hour", 24), ("hour", -1), ("weekday", 7), ("traffic_index", 1.01), ("traffic_index", -0.1),
    ("rain", 2), ("weight_kg", 0), ("weight_kg", 1000.5),
])
def test_out_of_range_value_is_rejected(client, field, value):
    body = assert_validation_error(client.post(URL, json={"instances": [row(**{field: value})]}))
    assert any(d["field"].endswith(field) for d in body["details"])


@pytest.mark.parametrize("field,value", [("distance_km", 0.1), ("distance_km", 500), ("n_stops", 60),
                                         ("hour", 0), ("weekday", 6), ("traffic_index", 0), ("traffic_index", 1),
                                         ("rain", 0), ("weight_kg", 1000), ("weight_kg", 0.01)])
def test_range_boundaries_are_accepted(client, field, value):
    extra = {"n_stops": 5} if field == "distance_km" else {}       # keep the cross-field rule out of the way
    assert client.post(URL, json={"instances": [row(**{field: value, **extra})]}).status_code == 200


def test_missing_field_is_rejected(client):
    bad = {k: v for k, v in GOOD.items() if k != "hour"}
    body = assert_validation_error(client.post(URL, json={"instances": [bad]}))
    assert any(d["field"] == "instances.0.hour" for d in body["details"])


def test_wrong_type_is_rejected(client):
    body = assert_validation_error(client.post(URL, json={"instances": [row(distance_km="far")]}))
    assert any("distance_km" in d["field"] for d in body["details"])


def test_malformed_json_and_wrong_top_level_key_are_rejected(client):
    assert_validation_error(client.post(URL, content=b"{not json", headers={"Content-Type": "application/json"}))
    assert_validation_error(client.post(URL, json={"rows": [GOOD]}))


def test_error_points_at_the_bad_row_in_a_batch(client):
    rows = [GOOD, GOOD, row(weekday=9)]
    body = assert_validation_error(client.post(URL, json={"instances": rows}))
    assert any(d["field"] == "instances.2.weekday" for d in body["details"])


# ---------------------------------------------------------------- cross-field rule
def test_infeasible_delivery_is_rejected(client):
    body = assert_validation_error(client.post(URL, json={"instances": [row(distance_km=151, n_stops=21)]}))
    assert any("infeasible" in d["msg"] for d in body["details"])


@pytest.mark.parametrize("d,s", [(150, 21), (151, 20), (150, 20)])
def test_cross_field_rule_boundaries_are_feasible(client, d, s):
    assert client.post(URL, json={"instances": [row(distance_km=d, n_stops=s)]}).status_code == 200


# ---------------------------------------------------------------- batch-size limits
def test_empty_batch_is_rejected(client):
    assert_validation_error(client.post(URL, json={"instances": []}))


def test_batch_of_500_is_accepted(client):
    r = client.post(URL, json={"instances": [GOOD] * 500})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 500


def test_batch_of_501_is_rejected(client):
    assert_validation_error(client.post(URL, json={"instances": [GOOD] * 501}))


# ---------------------------------------------------------------- request id
def test_request_id_is_echoed(client):
    r = client.post(URL, json={"instances": [GOOD]}, headers={"X-Request-ID": "order-42-abc"})
    assert r.headers["X-Request-ID"] == "order-42-abc"
    assert r.json()["request_id"] == "order-42-abc"


def test_request_id_is_generated_as_uuid(client):
    a = client.post(URL, json={"instances": [GOOD]})
    b = client.post(URL, json={"instances": [GOOD]})
    uuid.UUID(a.headers["X-Request-ID"])                         # raises if not a UUID
    assert a.json()["request_id"] == a.headers["X-Request-ID"]
    assert a.headers["X-Request-ID"] != b.headers["X-Request-ID"]


def test_request_id_on_error_responses(client):
    echoed = client.post(URL, json={"instances": []}, headers={"X-Request-ID": "bad-req-1"})
    assert echoed.status_code == 422
    assert echoed.headers["X-Request-ID"] == echoed.json()["request_id"] == "bad-req-1"
    generated = client.post(URL, json={"instances": []})
    uuid.UUID(generated.headers["X-Request-ID"])
    assert generated.json()["request_id"] == generated.headers["X-Request-ID"]
    assert "X-Request-ID" in client.get("/healthz").headers
    assert "X-Request-ID" in client.get("/no-such-path").headers


# ---------------------------------------------------------------- metrics
def _counter(text, path, status):
    m = re.search(rf'^eta_requests_total\{{path="{re.escape(path)}",status="{status}"\}} (\d+)$', text, re.M)
    return int(m.group(1)) if m else 0


def test_metrics_counter_and_histogram(client):
    before = client.get("/metrics").text
    client.post(URL, json={"instances": [GOOD]})
    client.post(URL, json={"instances": []})
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    text = r.text
    assert _counter(text, URL, 200) == _counter(before, URL, 200) + 1
    assert _counter(text, URL, 422) == _counter(before, URL, 422) + 1
    assert "# TYPE eta_request_latency_seconds histogram" in text
    buckets = re.findall(r'^eta_request_latency_seconds_bucket\{le="([^"]+)"\} (\d+)$', text, re.M)
    assert len(buckets) >= 5 and buckets[-1][0] == "+Inf"
    counts = [int(c) for _, c in buckets]
    assert counts == sorted(counts)                                  # cumulative buckets
    count = int(re.search(r"^eta_request_latency_seconds_count (\d+)$", text, re.M).group(1))
    assert counts[-1] == count
    assert re.search(r"^eta_request_latency_seconds_sum [0-9.e+-]+$", text, re.M)


def _totals(text):
    total = sum(int(n) for n in re.findall(r"^eta_requests_total\{[^}]*\} (\d+)$", text, re.M))
    count = int(re.search(r"^eta_request_latency_seconds_count (\d+)$", text, re.M).group(1))
    return total, count


def test_metrics_endpoint_is_not_counted(client):
    client.post(URL, json={"instances": [GOOD]})                     # make sure something is counted
    first = client.get("/metrics").text
    for _ in range(3):
        last = client.get("/metrics").text                          # scrapes alone must not move any number
    assert _totals(last) == _totals(first)
    total, count = _totals(last)
    assert total == count > 0                                        # counter and histogram see the same requests
    assert 'path="/metrics"' not in last


# ---------------------------------------------------------------- generic 500
class _ExplodingModel:
    def predict(self, X):
        raise RuntimeError("SECRET-internal-detail: /opt/models/eta.joblib corrupted")


def test_inference_failure_returns_generic_500(client, monkeypatch):
    monkeypatch.setattr(eta_app, "model", _ExplodingModel())
    r = client.post(URL, json={"instances": [GOOD]}, headers={"X-Request-ID": "boom-1"})
    assert r.status_code == 500
    assert "SECRET" not in r.text and "Traceback" not in r.text and "RuntimeError" not in r.text
    assert r.json()["request_id"] == r.headers["X-Request-ID"] == "boom-1"
    assert _counter(client.get("/metrics").text, URL, 500) >= 1


def test_service_recovers_after_monkeypatch(client):
    assert client.post(URL, json={"instances": [GOOD]}).status_code == 200
