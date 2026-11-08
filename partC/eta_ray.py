"""
eta_ray.py -- Part C: Ray Serve application with a STICKY canary for the ETA models.

    client --HTTP--> EtaRouter (FastAPI ingress, 0.1 CPU) --(stable hash of customer_id)--> EtaModelProd      v1 x 2 replicas
                                                          +--(or header X-Beta: 1)-------> EtaModelCandidate v2 x 1..3 (autoscaled)

    POST /v1/models/eta:predict  {"customer_id": "...", "instances": [{7 features}, ...]}
         -> {"predictions": [...], "model_version": "v1"|"v2", "served_by": "<replica>", "arm": "v1"|"v2",
             "routing": "hash"|"x-beta", "customer_id": "..."}
    GET  /healthz                {"status": "ok", "weight": ..., ...}

Build:  app = build(weight=0.1, extra_work_ms=0.0)      (verify_ray.py deploys it on a 2-CPU Ray)
CLI  :  python partC/eta_ray.py --weight 0.1            (starts Ray with 2 CPUs + Serve on :8100, blocks)

CPU budget (all fractional, fits in 2 CPUs): router 0.1 + prod 2 x 0.25 + candidate up to 3 x 0.25 = 1.35 CPU.
Structure (deployment class + FastAPI-ingress router + build function, extra_work_ms) follows the lecture notebook
"Lecture 10 -- Ray_Serve_Exercise" (ray_serve_app.py); the random split is replaced by a deterministic hash.
"""
import hashlib
import os
import time
from typing import Dict, List, Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, model_validator
from ray import serve
from ray.serve.handle import DeploymentHandle

FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
EXPERIMENT_KEY = "eta-v2-canary"          # fixed namespace: a NEW experiment would use a new key -> new buckets
REPLICA_CPUS = 0.25
ROUTER_CPUS = 0.1
PROD_REPLICAS = 2
CANDIDATE_AUTOSCALING = {
    "min_replicas": 1,
    "initial_replicas": 1,
    "max_replicas": 3,
    "target_ongoing_requests": 2,          # ~1 request running + 1 queued per replica (CPU-bound, ~1 ms each)
    "upscale_delay_s": 5,                  # react to a ramp within seconds, ignore sub-5 s blips (Ray default 30)
    "downscale_delay_s": 60,               # scale down slowly: avoids flapping on bursty canary traffic (default 600)
    "look_back_period_s": 15,              # average over 15 s (must exceed Ray's 10 s metrics interval)
}


# --------------------------------------------------------------------------- bucketing (pure, deterministic)
def bucket(customer_id: str) -> float:
    """Map a customer id to a number in [0, 1) that is identical in every process, on every machine, forever.
    SHA-256 is unsalted (unlike Python's hash()) and its output is uniform, so P(bucket < w) = w."""
    digest = hashlib.sha256(f"{EXPERIMENT_KEY}:{customer_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2.0 ** 64


def choose_arm(customer_id: str, weight: float, beta_header: Optional[str] = None) -> tuple[str, str]:
    """Candidate iff bucket < weight. Raising the weight only ADDS customers to the candidate (monotone)."""
    if beta_header is not None and beta_header.strip() == "1":
        return "v2", "x-beta"
    return ("v2" if bucket(customer_id) < weight else "v1"), "hash"


# --------------------------------------------------------------------------- model deployment
@serve.deployment(ray_actor_options={"num_cpus": REPLICA_CPUS}, max_ongoing_requests=16,
                  health_check_period_s=5, logging_config={"log_level": "WARNING"})
class EtaModel:
    def __init__(self, path: str, extra_work_ms: float = 0.0):
        b = joblib.load(path)                                   # loaded ONCE per replica
        self.model, self.cols, self.version = b["model"], list(b["feature_columns"]), str(b["version"])
        self.extra_s = extra_work_ms / 1000.0                   # simulates a heavier model (blocking, no CPU)
        self.replica = serve.get_replica_context().replica_id.unique_id

    async def __call__(self, rows: List[Dict]) -> Dict:
        X = pd.DataFrame(rows, columns=self.cols).astype("float64")
        minutes = self.model.predict(X)
        if self.extra_s:
            time.sleep(self.extra_s)            # deliberately blocking: occupies the replica like real compute
        return {"predictions": [round(float(m), 1) for m in minutes],
                "model_version": self.version, "served_by": self.replica}

    def check_health(self):
        if self.model is None:
            raise RuntimeError("model not loaded")


# --------------------------------------------------------------------------- router (ingress)
class Delivery(BaseModel):                       # same contract as Part A
    distance_km: float = Field(ge=0.1, le=500, allow_inf_nan=False)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1, allow_inf_nan=False)
    rain: Literal[0, 1]
    weight_kg: float = Field(gt=0, le=1000, allow_inf_nan=False)

    @model_validator(mode="after")
    def _feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 together with n_stops > 20")
        return self


class CanaryRequest(BaseModel):
    customer_id: str = Field(min_length=1, max_length=128)
    instances: List[Delivery] = Field(min_length=1, max_length=500)


api = FastAPI(title="SwiftParcel ETA - sticky canary")


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": ROUTER_CPUS}, logging_config={"log_level": "WARNING"})
@serve.ingress(api)
class EtaRouter:
    def __init__(self, prod: DeploymentHandle, candidate: DeploymentHandle, weight: float):
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight must be in [0, 1]")
        self.arms = {"v1": prod, "v2": candidate}
        self.weight = float(weight)

    @api.get("/healthz")
    def healthz(self):
        return {"status": "ok", "weight": self.weight, "experiment_key": EXPERIMENT_KEY}

    @api.post("/v1/models/eta:predict")
    async def predict(self, req: CanaryRequest, x_beta: Optional[str] = Header(default=None)):
        arm, routing = choose_arm(req.customer_id, self.weight, x_beta)
        try:
            out = await self.arms[arm].remote([d.model_dump() for d in req.instances])
        except Exception:
            raise HTTPException(status_code=503, detail=f"arm {arm} unavailable")   # no internals leaked
        return {**out, "arm": arm, "routing": routing, "customer_id": req.customer_id}


# --------------------------------------------------------------------------- application builder
def _bundle_path(env_var: str, filename: str) -> str:
    """Absolute path, so replicas find the file whatever their working directory is."""
    p = os.getenv(env_var)
    if p:
        return os.path.abspath(p)
    here_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for cand in (os.path.join(os.getcwd(), "data", filename), os.path.join(here_root, "data", filename)):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"data/{filename} not found -- run `python eta_data.py` in the project root first")


def build(weight: float = 0.1, extra_work_ms: float = 0.0):
    """Router -> (prod: v1 x 2 replicas, candidate: v2 autoscaled 1..3). `weight` = share of CUSTOMERS on v2."""
    prod = EtaModel.options(name="EtaModelProd", num_replicas=PROD_REPLICAS).bind(
        _bundle_path("ETA_V1", "eta_v1.joblib"), extra_work_ms)
    candidate = EtaModel.options(name="EtaModelCandidate", num_replicas="auto",
                                 autoscaling_config=CANDIDATE_AUTOSCALING).bind(
        _bundle_path("ETA_V2", "eta_v2.joblib"), extra_work_ms)
    return EtaRouter.bind(prod, candidate, weight)


if __name__ == "__main__":
    import argparse
    import ray
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", type=float, default=0.1)
    ap.add_argument("--extra-work-ms", type=float, default=0.0)
    ap.add_argument("--port", type=int, default=8100)
    a = ap.parse_args()
    ray.init(num_cpus=2, include_dashboard=False, object_store_memory=200 * 1024 ** 2,
             logging_level="ERROR", log_to_driver=False)
    serve.start(http_options={"host": "127.0.0.1", "port": a.port}, logging_config={"log_level": "WARNING"})
    serve.run(build(a.weight, a.extra_work_ms), name="eta", route_prefix="/")
    print(f"Ray Serve up: http://127.0.0.1:{a.port}/v1/models/eta:predict  (weight={a.weight}). Ctrl+C to stop.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        serve.shutdown()
        ray.shutdown()
