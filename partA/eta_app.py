"""
eta_app.py -- SwiftParcel delivery-time (ETA) service, Part A (FastAPI).

Run (from the project root, where data/ lives):
    ETA_MODEL=data/eta_v1.joblib uvicorn --app-dir partA eta_app:app --port 8000 --no-access-log

Endpoints
    POST /v1/models/eta:predict   {"instances": [{7 features}, ...]}  ->  {"predictions", "model_version", "request_id"}
    GET  /healthz                 {"status": "ok", "model_version": ...}
    GET  /metrics                 Prometheus text format (requests to /metrics are not counted)
    GET  /v1/models/eta           model metadata (version + feature order)

Design notes
* The model bundle is loaded ONCE at import time into the module-level variable `model`
  (idea from the lecture's rest_app.py, Lecture 10 REST_API_Serving_Exercise). The endpoint reads the
  module-level name at call time, so tests can monkeypatch `eta_app.model`.
* Request ids and metrics live in one small *pure ASGI* middleware, so they also cover 422/404/500 responses.
* No prometheus_client dependency: the counter and the histogram are a few lines of code (`Metrics` below).
"""
import bisect
import logging
import os
import threading
import time
import uuid
from collections import defaultdict
from typing import List, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, model_validator
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("eta_app")

# --------------------------------------------------------------------------- model (loaded once)
MODEL_PATH = os.getenv("ETA_MODEL", "data/eta_v1.joblib")
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]                          # module-level on purpose (interface contract)
FEATURES: List[str] = list(bundle["feature_columns"])
MODEL_VERSION: str = str(bundle["version"])

PREDICT_PATH = "/v1/models/eta:predict"
MAX_BATCH = 500


# --------------------------------------------------------------------------- request schema
class Delivery(BaseModel):
    """One delivery. Every range is a business assumption written as code (handout A1.2)."""
    distance_km: float = Field(ge=0.1, le=500, allow_inf_nan=False)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1, allow_inf_nan=False)
    rain: Literal[0, 1]
    weight_kg: float = Field(gt=0, le=1000, allow_inf_nan=False)

    @model_validator(mode="after")
    def _feasible(self):                         # cross-field rule (handout A1.3)
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 together with n_stops > 20 "
                             f"(got distance_km={self.distance_km}, n_stops={self.n_stops})")
        return self


class PredictRequest(BaseModel):
    instances: List[Delivery] = Field(min_length=1, max_length=MAX_BATCH)


# Fail fast at start-up if the bundle's features do not match the schema (wrong model file).
if set(FEATURES) != set(Delivery.model_fields):
    raise RuntimeError(f"bundle {MODEL_PATH} expects {FEATURES}, schema has {list(Delivery.model_fields)}")


# --------------------------------------------------------------------------- metrics
class Metrics:
    """Counter eta_requests_total{path,status} + histogram eta_request_latency_seconds (Prometheus text)."""
    BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.08, 0.1, 0.25, 0.5, 1.0, 2.5)   # 0.08 = the 80 ms SLO

    def __init__(self):
        self._lock = threading.Lock()
        self.requests = defaultdict(int)                 # (path, status) -> count
        self.bucket_hits = [0] * (len(self.BUCKETS) + 1)  # last slot = above the largest bucket (+Inf only)
        self.latency_sum = 0.0
        self.latency_count = 0

    def observe(self, path: str, status: int, seconds: float) -> None:
        with self._lock:
            self.requests[(path, str(status))] += 1
            self.bucket_hits[bisect.bisect_left(self.BUCKETS, seconds)] += 1   # le is inclusive
            self.latency_sum += seconds
            self.latency_count += 1

    def render(self) -> str:
        with self._lock:
            out = ["# HELP eta_requests_total Requests handled, by path and HTTP status (excludes /metrics).",
                   "# TYPE eta_requests_total counter"]
            for (path, status), n in sorted(self.requests.items()):
                out.append(f'eta_requests_total{{path="{path}",status="{status}"}} {n}')
            out += ["# HELP eta_request_latency_seconds Server-side request latency in seconds (excludes /metrics).",
                    "# TYPE eta_request_latency_seconds histogram"]
            cumulative = 0
            for le, hits in zip(self.BUCKETS, self.bucket_hits):
                cumulative += hits
                out.append(f'eta_request_latency_seconds_bucket{{le="{le}"}} {cumulative}')
            out.append(f'eta_request_latency_seconds_bucket{{le="+Inf"}} {self.latency_count}')
            out.append(f"eta_request_latency_seconds_sum {self.latency_sum:.6f}")
            out.append(f"eta_request_latency_seconds_count {self.latency_count}")
            out += ["# HELP eta_model_info Model currently loaded by this process.",
                    "# TYPE eta_model_info gauge",
                    f'eta_model_info{{version="{MODEL_VERSION}"}} 1']
        return "\n".join(out) + "\n"


METRICS = Metrics()
KNOWN_PATHS = {PREDICT_PATH, "/healthz", "/v1/models/eta"}   # anything else -> "other" (bounded label set)


def _client_request_id(scope) -> str | None:
    """Return the client's X-Request-ID if it is a sane, printable string; otherwise None."""
    for k, v in scope.get("headers", []):
        if k.lower() == b"x-request-id":
            rid = v.decode("latin-1").strip()
            if 0 < len(rid) <= 128 and rid.isprintable():
                return rid
    return None


class RequestContextMiddleware:
    """Pure ASGI middleware: request id in/out, metrics, and a last-resort generic 500."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        rid = _client_request_id(scope) or str(uuid.uuid4())
        scope.setdefault("state", {})["request_id"] = rid     # read back by handlers via request.state
        path = scope.get("path", "")
        status = {"code": 500, "sent": False}
        t0 = time.perf_counter()

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                status["code"], status["sent"] = message["status"], True
                MutableHeaders(scope=message)["X-Request-ID"] = rid
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:                                      # anything a handler did not catch
            log.exception("unhandled error (request_id=%s)", rid)
            if status["sent"]:
                raise
            await JSONResponse({"error": "internal_error", "request_id": rid},
                               status_code=500)(scope, receive, send_with_id)
        finally:
            if path != "/metrics":
                METRICS.observe(path if path in KNOWN_PATHS else "other", status["code"],
                                time.perf_counter() - t0)


# --------------------------------------------------------------------------- app
app = FastAPI(title="SwiftParcel ETA service", version=MODEL_VERSION)
app.add_middleware(RequestContextMiddleware)


def _rid(request: Request) -> str:
    return getattr(request.state, "request_id", None) or str(uuid.uuid4())


@app.exception_handler(RequestValidationError)
async def _on_validation_error(request: Request, exc: RequestValidationError):
    details = []
    for err in exc.errors():
        loc = [str(p) for p in err.get("loc", ()) if p != "body"]
        details.append({"field": ".".join(loc) or "body", "msg": str(err.get("msg", "invalid value"))})
    return JSONResponse(status_code=422,
                        content={"error": "validation_failed", "details": details, "request_id": _rid(request)})


@app.exception_handler(StarletteHTTPException)
async def _on_http_error(request: Request, exc: StarletteHTTPException):      # 404 / 405 keep the same shape
    return JSONResponse(status_code=exc.status_code,
                        content={"error": "http_error", "detail": exc.detail, "request_id": _rid(request)},
                        headers=getattr(exc, "headers", None))


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/v1/models/eta")
def metadata():
    return {"name": "eta", "model_version": MODEL_VERSION, "features": FEATURES, "max_batch": MAX_BATCH}


@app.get("/metrics")
def metrics():
    return Response(METRICS.render(), media_type="text/plain; version=0.0.4; charset=utf-8")


@app.post(PREDICT_PATH)
def predict(req: PredictRequest, request: Request):
    # plain `def`: FastAPI runs it in a worker thread, so CPU-bound sklearn does not block the event loop
    rid = _rid(request)
    try:
        X = pd.DataFrame([d.model_dump() for d in req.instances], columns=FEATURES)
        minutes = np.asarray(model.predict(X), dtype=float)      # reads the module-level `model`
        if minutes.shape != (len(X),) or not np.isfinite(minutes).all():
            raise ValueError("model returned a malformed or non-finite prediction")
    except Exception:
        log.exception("inference failed (request_id=%s)", rid)    # details go to the log, never to the client
        return JSONResponse(status_code=500,
                            content={"error": "internal_error", "message": "prediction failed",
                                     "request_id": rid})
    return {"predictions": [round(float(m), 1) for m in minutes],
            "model_version": MODEL_VERSION, "request_id": rid}
