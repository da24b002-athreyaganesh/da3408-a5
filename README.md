# SwiftParcel ETA service (DA3408 Module 4, Assignment 5)

**Name:** Athreya Ganesh · **Roll no.:** DA24B002

**Video:** https://drive.google.com/file/d/1U3feX_U8cz0iBRHSQlJnIWHSZwGP3ruu/view?usp=sharing


This is my submission for the Module 4 assignment. The same ETA model is served four ways: as a FastAPI REST service,
through the MLflow model registry with a promotion gate, as a sticky canary on Ray Serve, and behind a smoke-test
release gate. The write-up and all the results are in `REPORT.md`; this file lists the commands to reproduce them.

`eta_data.py`, `load_test.py` and `requirements.txt` are the course starter files, and I haven't changed them.
`requirements-lock.txt` has the exact package versions I used.

## Setup from a clean checkout

Run everything from this folder (the project root; `data/` gets created here). I've only tested this with
Python 3.12.15.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                            # or requirements-lock.txt for my exact versions
python eta_data.py                                         # creates data/eta_train.csv, eta_fresh.csv, eta_v1.joblib, eta_v2.joblib
python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db MLFLOW_DISABLE_TELEMETRY=true
```

The `python -c` line saves the 200 rows that the load tests send (`data/eta_sample.csv`).

## Part A: REST service

The tests and the mutation check don't need a server. For the load tests, start the server in one terminal and run
the sweeps from another.

```bash
pytest -q partA/test_eta_app.py                     # 43 test cases
python partA/mutation_check.py                      # breaks 14 behaviours one at a time; each one should fail a test

# terminal 1: the v1 service
ETA_MODEL=data/eta_v1.joblib uvicorn --app-dir partA eta_app:app --port 8000 --no-access-log

# terminal 2: concurrency sweep, then batch 1 vs batch 100
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv \
       --concurrency 1 2 4 8 16 --duration 4 --out partA/loadtest_results.json
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --batch 1   --duration 4 --out partA/batch1.json
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --batch 100 --duration 4 --out partA/batch100.json
```

For the A3.4 change, stop the server (Ctrl+C), restart it with 2 worker processes, and run the sweep again. The last
command builds the tables used in the report.

```bash
ETA_MODEL=data/eta_v1.joblib uvicorn --app-dir partA eta_app:app --port 8000 --no-access-log --workers 2   # terminal 1
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv \
       --concurrency 1 2 4 8 16 --duration 4 --out partA/loadtest_workers2.json                          # terminal 2
python partA/analyze_loadtest.py --sweep partA/loadtest_results.json --batch1 partA/batch1.json \
       --batch100 partA/batch100.json --after partA/loadtest_workers2.json --after-label "2 uvicorn workers" \
       --out partA/loadtest_analysis.md
```

## Part B: MLflow registry, gate, shadow

Register both models once, then run the gate. Each `mlflow models serve` needs its own terminal, and the shadow test
runs from a third one once both servers are up.

```bash
pytest -q partB/test_gate.py
python partB/eta_mlflow.py register                     # prints the registry table: prod -> v1, candidate -> v2
python partB/eta_mlflow.py gate | tee partB/gate_output.txt

mlflow models serve -m "models:/eta-model@prod"      -p 5101 --env-manager local   # terminal 1
mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local   # terminal 2
python partB/eta_mlflow.py shadow | tee partB/shadow_output.txt                     # terminal 3
```

To see that a running server doesn't follow an alias change (B3 in the report), move the alias, query port 5101,
restart that server, query it again, and then roll back:

```bash
python partB/eta_mlflow.py set-alias prod 2      # the running :5101 server still answers v1 until it is restarted
python partB/eta_mlflow.py set-alias prod 1      # roll back
```

## Part C: Ray Serve sticky canary

`verify_ray.py` starts its own 2-CPU Ray instance, deploys the app and runs all five checks. It takes about 40
seconds.

```bash
python partC/verify_ray.py | tee partC/verify_output.txt
python partC/verify_ray.py --autoscale-demo | tee partC/autoscale_demo.txt      # optional: the candidate scales up (max 3) under load
python partC/eta_ray.py --weight 0.1                                             # optional: keep the app running on :8100
```

## Part D: release gate

The smoke test exits 0 if all nine checks pass and 1 otherwise. Run it against whichever server is up.

```bash
# Part A server running with eta_v1.joblib
python partD/smoke_eta.py --url http://localhost:8000 --expect-version v1 --max-p95-ms 80 | tee partD/smoke_output.txt
python partD/smoke_eta.py --url http://localhost:8000 --expect-version v2; echo "exit=$?"      # negative control: should exit 1

# Part A server restarted with ETA_MODEL=data/eta_v2.joblib
python partD/smoke_eta.py --url http://localhost:8000 --expect-version v2 | tee -a partD/smoke_output.txt

# Ray app running (python partC/eta_ray.py --weight 0.1); --beta forces every request to the candidate
python partD/smoke_eta.py --url http://127.0.0.1:8100 --expect-version v2 --beta | tee -a partD/smoke_output.txt
```

Any of the servers can be stopped with Ctrl+C. The ports used are 8000 (Part A), 5101 and 5102 (Part B) and 8100
(Part C).
