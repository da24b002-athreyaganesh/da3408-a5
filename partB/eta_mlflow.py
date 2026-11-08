"""
eta_mlflow.py -- Part B: MLflow registry, multi-criteria promotion gate and shadow comparison for the ETA models.

Run from the project root (where data/ and eta_data.py live):
    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
    python partB/eta_mlflow.py register                 # B1: log + register v1, v2; aliases prod -> v1, candidate -> v2
    python partB/eta_mlflow.py gate                     # B2: gate with default thresholds and with min_rel_gain=0.60
    mlflow models serve -m "models:/eta-model@prod"      -p 5101 --env-manager local     # B3, terminal 1
    mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local     # B3, terminal 2
    python partB/eta_mlflow.py shadow                   # B3: same 200 single-row requests to both servers

Ideas reused from the lecture notebook "Lecture 10 -- MLflow_Serving_Exercise" (pyfunc wrapper around the joblib
bundle, float64 signature, aliases, promotion gate on fresh data, shadow test); the code is written for this problem.
"""
import argparse
import json
import os
import sys
import time

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = "eta-model"
EXPERIMENT = "swiftparcel-eta"
ALIASES = {"prod": "v1", "candidate": "v2"}
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
RUSH_HOURS = (7, 8, 9, 16, 17, 18, 19)
_EPS = 1e-9                                   # tolerance so "exactly at the threshold" counts as passing


def _eta_data():
    """Import eta_data lazily (it lives in the project root, one level above partB/)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for p in (os.getcwd(), root):
        if p not in sys.path:
            sys.path.append(p)
    import eta_data
    return eta_data


# ============================================================================ B1: pyfunc + registration
class EtaPyfunc(mlflow.pyfunc.PythonModel):
    """Wraps a joblib bundle {model, feature_columns, version}; returns eta_minutes (1 decimal) + model_version."""

    def load_context(self, context):
        b = joblib.load(context.artifacts["bundle"])
        self.model, self.cols, self.version = b["model"], list(b["feature_columns"]), str(b["version"])

    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[self.cols].astype("float64")
        minutes = np.round(np.asarray(self.model.predict(X), dtype=float), 1)
        return pd.DataFrame({"eta_minutes": minutes, "model_version": [self.version] * len(X)})


def _pins():
    import sklearn
    return [f"mlflow=={mlflow.__version__}", f"scikit-learn=={sklearn.__version__}",
            f"pandas=={pd.__version__}", f"numpy=={np.__version__}", f"joblib=={joblib.__version__}"]


def register(data_dir="data"):
    """Log both bundles as pyfunc models (signature + input example + pinned requirements), register them as
    `eta-model` and point the aliases prod -> v1 and candidate -> v2. Returns the registry table."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    train_path = os.path.join(data_dir, "eta_train.csv")
    train = pd.read_csv(train_path) if os.path.exists(train_path) else _eta_data().make_data(5000, 1)
    X = train[FEATURES].astype("float64")      # float schema: JSON ints and floats are both accepted
    registered = {}
    for ver in ("v1", "v2"):
        path = os.path.join(data_dir, f"eta_{ver}.joblib")
        b = joblib.load(path)
        assert b["version"] == ver and list(b["feature_columns"]) == FEATURES, f"unexpected bundle {path}"
        wrapper = EtaPyfunc()
        wrapper.model, wrapper.cols, wrapper.version = b["model"], FEATURES, ver
        out_example = wrapper.predict(None, X.head(5))
        signature = infer_signature(X.head(5), out_example)
        train_mae = float(np.mean(np.abs(b["model"].predict(X) - train.eta_minutes)))
        with mlflow.start_run(run_name=f"eta-{ver}") as run:
            mlflow.log_params({"bundle_version": ver, "algorithm": type(b["model"]).__name__,
                               "n_features": len(FEATURES)})
            mlflow.log_metric("train_mae", train_mae)
            info = mlflow.pyfunc.log_model(
                name="model", python_model=EtaPyfunc(), artifacts={"bundle": path},
                signature=signature, input_example=X.head(2), pip_requirements=_pins(),
                code_paths=[os.path.abspath(__file__)],          # EtaPyfunc importable when served
                registered_model_name=MODEL_NAME)
        mv = info.registered_model_version
        client.set_model_version_tag(MODEL_NAME, str(mv), "bundle_version", ver)
        registered[ver] = str(mv)
        print(f"logged {ver} ({type(b['model']).__name__}) run={run.info.run_id[:8]} -> {MODEL_NAME} v{mv}")
    for alias, ver in ALIASES.items():
        client.set_registered_model_alias(MODEL_NAME, alias, registered[ver])
    return registry_table()


def registry_table():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    aliases = client.get_registered_model(MODEL_NAME).aliases            # {alias: version}
    rows = []
    for v in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda v: int(v.version)):
        rows.append({"version": int(v.version),
                     "alias": ", ".join(a for a, n in sorted(aliases.items()) if str(n) == str(v.version)) or "-",
                     "bundle": v.tags.get("bundle_version", "?"), "run_id": v.run_id[:8], "status": v.status})
    return rows


def _markdown(rows):
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


# ============================================================================ B2: pure decision function
def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """Pure: no I/O, no globals, inputs not mutated. `prod` / `cand` are dicts with mae, mae_rush, mae_rain, p95_ms.

    * overall gain   : (prod.mae - cand.mae) / prod.mae >= min_rel_gain
    * latency        : cand.p95_ms <= max_p95_ms
    * slices         : cand.mae_rush <= prod.mae_rush * (1 + max_slice_regression), same for mae_rain
                       (max_slice_regression is a *relative* tolerance, like min_rel_gain)
    Returns {"criteria": {name: bool}, "promote": bool, "details": {name: {value, limit}}}."""
    for name, d in (("prod", prod), ("cand", cand)):
        missing = {"mae", "mae_rush", "mae_rain", "p95_ms"} - set(d)
        if missing:
            raise KeyError(f"{name} metrics missing {sorted(missing)}")
    gain = (prod["mae"] - cand["mae"]) / prod["mae"] if prod["mae"] > 0 else float("-inf")
    rush_limit = prod["mae_rush"] * (1 + max_slice_regression)
    rain_limit = prod["mae_rain"] * (1 + max_slice_regression)
    criteria = {
        "mae_rel_gain": bool(gain >= min_rel_gain - _EPS),
        "p95_latency": bool(cand["p95_ms"] <= max_p95_ms + _EPS),
        "rush_slice": bool(cand["mae_rush"] <= rush_limit + _EPS),
        "rain_slice": bool(cand["mae_rain"] <= rain_limit + _EPS),
    }
    details = {
        "mae_rel_gain": {"value": round(gain, 4), "limit": f">= {min_rel_gain}"},
        "p95_latency": {"value": round(float(cand["p95_ms"]), 3), "limit": f"<= {max_p95_ms} ms"},
        "rush_slice": {"value": round(float(cand["mae_rush"]), 3), "limit": f"<= {round(rush_limit, 3)}"},
        "rain_slice": {"value": round(float(cand["mae_rain"]), 3), "limit": f"<= {round(rain_limit, 3)}"},
    }
    return {"criteria": criteria, "promote": all(criteria.values()), "details": details}


# ============================================================================ B2: gate on fresh data
def evaluate(model, fresh, n_latency=200, warmup=10):
    """MAE overall / rush-hour / rain on `fresh`, plus p95 of n_latency single-row predict() calls."""
    X = fresh[FEATURES].astype("float64")
    pred = model.predict(X)["eta_minutes"].to_numpy(dtype=float)
    err = np.abs(pred - fresh["eta_minutes"].to_numpy(dtype=float))
    rush = fresh["hour"].isin(RUSH_HOURS).to_numpy()
    rain = (fresh["rain"] == 1).to_numpy()
    for i in range(warmup):                                     # warm caches, not timed
        model.predict(X.iloc[[i]])
    lat = []
    for i in range(n_latency):
        row = X.iloc[[i]]
        t0 = time.perf_counter()
        model.predict(row)
        lat.append((time.perf_counter() - t0) * 1000)
    return {"mae": float(err.mean()), "mae_rush": float(err[rush].mean()), "mae_rain": float(err[rain].mean()),
            "p95_ms": float(np.percentile(lat, 95)), "p50_ms": float(np.percentile(lat, 50)),
            "n_rows": int(len(fresh)), "n_rush": int(rush.sum()), "n_rain": int(rain.sum())}


def promotion_gate(**thresholds):
    """Load prod and candidate from the registry, evaluate both on FRESH data, then call decide()."""
    mlflow.set_tracking_uri(TRACKING_URI)
    fresh = _eta_data().make_data(2000, seed=99)
    metrics, versions = {}, {}
    client = MlflowClient()
    for alias in ("prod", "candidate"):
        versions[alias] = client.get_model_version_by_alias(MODEL_NAME, alias).version
        model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{alias}")
        metrics[alias] = evaluate(model, fresh)
    result = decide(metrics["prod"], metrics["candidate"], **thresholds)
    return {"thresholds": thresholds or "defaults", "registry_versions": versions,
            "metrics": {k: {m: round(v, 3) if isinstance(v, float) else v for m, v in d.items()}
                        for k, d in metrics.items()},
            **result}


# ============================================================================ B3: shadow comparison
def shadow(prod_url="http://127.0.0.1:5101", cand_url="http://127.0.0.1:5102", n=200,
           data="data/eta_fresh.csv", warmup=5):
    """Send the SAME n single-row requests to both servers; compare predictions and latency."""
    import requests
    rows = pd.read_csv(data)[FEATURES].head(n).to_dict(orient="records")
    urls = {"prod": prod_url.rstrip("/") + "/invocations", "candidate": cand_url.rstrip("/") + "/invocations"}
    sess = requests.Session()

    def call(url, rec):
        t0 = time.perf_counter()
        r = sess.post(url, json={"dataframe_records": [rec]}, timeout=10)
        ms = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        p = r.json()["predictions"][0]
        return ms, float(p["eta_minutes"]), p["model_version"]

    for rec in rows[:warmup]:                               # warm-up, not counted
        for u in urls.values():
            call(u, rec)
    lat = {k: [] for k in urls}
    pred = {k: [] for k in urls}
    seen = {k: set() for k in urls}
    for i, rec in enumerate(rows):
        order = ("prod", "candidate") if i % 2 == 0 else ("candidate", "prod")   # no systematic first-caller bias
        for k in order:
            ms, eta, ver = call(urls[k], rec)
            lat[k].append(ms); pred[k].append(eta); seen[k].add(ver)
    diff = np.abs(np.array(pred["prod"]) - np.array(pred["candidate"]))
    out = {"requests_per_server": len(rows),
           "served_versions": {k: sorted(v) for k, v in seen.items()},
           "mean_abs_diff_min": round(float(diff.mean()), 2),
           "median_abs_diff_min": round(float(np.median(diff)), 2),
           "max_abs_diff_min": round(float(diff.max()), 2),
           "pct_diff_gt_10_min": round(100.0 * float((diff > 10).mean()), 1)}
    for k in urls:
        out[f"{k}_p50_ms"] = round(float(np.percentile(lat[k], 50)), 2)
        out[f"{k}_p95_ms"] = round(float(np.percentile(lat[k], 95)), 2)
    truth = pd.read_csv(data).head(n)
    if "eta_minutes" in truth:                         # labels exist for this synthetic data (not in real shadow)
        for k in urls:
            out[f"{k}_mae_vs_label_min"] = round(float(np.mean(np.abs(np.array(pred[k]) - truth.eta_minutes))), 2)
    return out


# ============================================================================ CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register"); sub.add_parser("table"); sub.add_parser("gate")
    sh = sub.add_parser("shadow")
    sh.add_argument("--prod-url", default="http://127.0.0.1:5101")
    sh.add_argument("--cand-url", default="http://127.0.0.1:5102")
    sh.add_argument("--n", type=int, default=200)
    sa = sub.add_parser("set-alias", help="move an alias, e.g. `set-alias prod 2` (promotion) / `set-alias prod 1`")
    sa.add_argument("alias"); sa.add_argument("version")
    a = ap.parse_args()
    print(f"# tracking URI: {TRACKING_URI}")
    if a.cmd == "register":
        print(_markdown(register()))
    elif a.cmd == "table":
        print(_markdown(registry_table()))
    elif a.cmd == "set-alias":
        mlflow.set_tracking_uri(TRACKING_URI)
        MlflowClient().set_registered_model_alias(MODEL_NAME, a.alias, a.version)
        print(_markdown(registry_table()))
    elif a.cmd == "gate":
        for th in ({}, {"min_rel_gain": 0.60}):
            print(f"\n## promotion_gate({', '.join(f'{k}={v}' for k, v in th.items()) or 'default thresholds'})")
            print(json.dumps(promotion_gate(**th), indent=2))
    elif a.cmd == "shadow":
        print(json.dumps(shadow(a.prod_url, a.cand_url, a.n), indent=2))
