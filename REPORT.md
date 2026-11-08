# Module 4 · Assignment 5: SwiftParcel ETA service

**Name:** Athreya Ganesh · **Roll no.:** DA24B002

**Video:** https://drive.google.com/file/d/1U3feX_U8cz0iBRHSQlJnIWHSZwGP3ruu/view?usp=sharing
(also in this repo: [`video/da24b002.mp4`](video/da24b002.mp4))

## Machine

* Intel Core i7-13650HX (14 cores / 20 threads), 16 GB RAM, Ubuntu 26.04.1 LTS
* Python 3.12.15 with fastapi 0.162.2, mlflow 3.18.0 and ray 2.60.0 (full list in `requirements-lock.txt`)
* The load generator ran on the same laptop as the server. Ray was started with `num_cpus=2`.
* Every command is in `README.md`.

---

## Part A: REST service

**A1.** `partA/eta_app.py` loads the model once, at import, from `ETA_MODEL`. Pydantic checks every range and the
"infeasible" rule (422). One middleware adds `X-Request-ID` to every response, records the Prometheus metrics, and
turns crashes into a generic 500.

**A2.** `partA/test_eta_app.py` has 43 test cases covering every required area. `partA/mutation_check.py` breaks 14
behaviours one at a time, and the tests catch all 14.

### A3.1 Load test (v1, 1 worker, 4 s per level)

From `partA/loadtest_results.json`. The last column is the response time Little's Law predicts (N/X).

| N | requests | req/s | p50 ms | p95 ms | p99 ms | errors | N/X ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2241 | 560.2 | 1.7 | 2.2 | 2.7 | 0 | 1.8 |
| 2 | 3161 | 790.2 | 2.4 | 3.6 | 4.3 | 0 | 2.5 |
| 4 | 3061 | 765.2 | 4.9 | 7.8 | 11.2 | 0 | 5.2 |
| 8 | 2670 | 667.5 | 11.3 | 19.0 | 24.9 | 0 | 12.0 |
| 16 | 2377 | 594.2 | 25.6 | 40.9 | 49.6 | 0 | 26.9 |

### A3.2 Saturation point and capacity

* **Little's Law:** N = X·R. A request takes 1.79 ms at N = 1, and the peak is 790 req/s, so the server saturates at
  N ≈ 790 × 0.00179 ≈ 1.4 clients.
* **The data agree:** throughput peaks at N = 2 and then falls to 594 req/s, while p50 grows with N and tracks N/X.
  Extra clients just wait in a queue.
* **Saturation point: about 2 clients.**
* **Capacity under p95 ≤ 80 ms: about 594 req/s.** Every level met the SLO (worst p95 was 40.9 ms at N = 16), so the
  limit is the CPU, not the SLO. I quote 594 req/s because that is what the service sustains when overloaded; the
  790 req/s peak only holds near N = 2. p95 would reach 80 ms at about 30 clients (extrapolated, not measured).

### A3.3 Batch 1 vs batch 100 (concurrency 1)

| batch | req/s | ms per request | ms per row |
|---:|---:|---:|---:|
| 1 | 487.8 | 2.05 | **2.05** |
| 100 | 386.2 | 2.59 | **0.0259** |

A row is **79× cheaper** in a batch of 100. Almost all of a request's cost is fixed: HTTP, JSON parsing, validation,
the middleware and building the DataFrame. Each extra row adds only about 5 µs. The catch is that every row waits for
the whole batch, so batching suits bulk callers, not a single live ETA.

This batch-1 run was 13 % slower than N = 1 in A3.1 with the same setup, so I treat differences under about 15 % as
noise.

### A3.4 Change: 2 uvicorn workers

One Python process can only use about one core because of the GIL, so I ran the server with `--workers 2`
(`partA/loadtest_workers2.json`).

| N | req/s, 1 worker | req/s, 2 workers | speed-up | p95 ms, 1 worker | p95 ms, 2 workers |
|---:|---:|---:|---:|---:|---:|
| 1 | 560.2 | 518.8 | 0.93× | 2.2 | 2.6 |
| 2 | 790.2 | 973.2 | 1.23× | 3.6 | 2.8 |
| 4 | 765.2 | 1364.2 | 1.78× | 7.8 | 4.5 |
| 8 | 667.5 | 1303.0 | 1.95× | 19.0 | 10.1 |
| 16 | 594.2 | 1293.0 | 2.18× | 40.9 | 17.9 |

* **Capacity more than doubled:** at N = 16, 594 → 1293 req/s (2.18×), and p95 fell from 40.9 to 17.9 ms.
* **The peak did not double:** 790 → 1364 req/s (1.73×).
* **No gain at N = 1:** with one request at a time, the second worker has nothing to do.
* I didn't check whether the load generator (also one Python process) capped the 2-worker run.

### A3.5 Why p95/p99 and not the mean?

Latency is skewed: a few slow requests barely move the mean, but they are what some users actually get. An SLO is a
promise about almost every request, so we measure the percentile it promises.

---

## Part B: MLflow

**B1.** `EtaPyfunc` wraps a bundle and returns `eta_minutes` (1 decimal) and `model_version`. Both models are logged
with a signature, a 2-row input example and pinned `pip_requirements`, in a SQLite tracking store.

| version | alias | model |
|---|---|---|
| 1 | prod | v1, Ridge |
| 2 | candidate | v2, GradientBoostingRegressor |

**B2.** `decide()` is a pure function. It promotes only if all of these hold:
* the MAE gain is at least 3 %;
* the candidate's p95 is at most 10 ms;
* rush-hour and rain MAE are no more than 5 % worse than prod's.

`promotion_gate()` evaluates both models on fresh data (`make_data(2000, seed=99)`: 571 rush-hour rows, 994 rain
rows) and times 200 single-row predictions. `partB/test_gate.py` has 22 tests, including values just inside, exactly
on and just outside each threshold.

| fresh data, n = 2000 | prod (v1) | candidate (v2) |
|---|---:|---:|
| MAE overall (min) | 11.955 | 6.105 |
| MAE rush hour (min) | 19.680 | 8.580 |
| MAE rain (min) | 11.623 | 6.285 |
| single-row p95 (ms) | 2.132 | 1.831 |

| thresholds | gain | p95 | rush | rain | **promote** |
|---|---|---|---|---|---|
| defaults | 0.489 ≥ 0.03 ✓ | 1.831 ≤ 10 ✓ | 8.58 ≤ 20.66 ✓ | 6.29 ≤ 12.20 ✓ | **true** |
| `min_rel_gain=0.60` | 0.489 < 0.60 ✗ | ✓ | ✓ | ✓ | **false** |

**B3. Shadow test.** prod served on 5101 and candidate on 5102. Both got the same 200 rows from
`data/eta_fresh.csv`.

| (i) mean difference | (ii) differ by > 10 min | (iii) p95 prod | (iii) p95 candidate |
|---:|---:|---:|---:|
| 9.48 min | 35.0 % | 6.14 ms | 6.54 ms |

* **Decision: promote v2, but through a canary.** It passes the gate and cuts rush-hour MAE from 19.7 to 8.6 min at
  similar latency. But 35 % of answers change by more than 10 minutes, which customers will notice, so it should
  reach a small group first.
* **Why moving an alias doesn't change a running server:** the server resolves the alias to a version once, at
  start-up, and keeps that model in memory. The alias is just a pointer in the registry. I checked this: after
  `set-alias prod 2`, the running server still returned v1 (58.2 min) until I restarted it, after which it returned
  v2 (70.9 min).
* **Two ways to pick up a new version without dropping requests:**
  1. Start a new server, wait until it is ready, move traffic to it, then drain and stop the old one (rolling or
     blue-green deployment).
  2. Hot-swap inside the running process: load the new model in the background, then switch the model reference in
     one step.

---

## Part C: Ray Serve sticky canary

**C1.** prod has 2 replicas, and the candidate autoscales between 1 and 3. Each replica reserves 0.25 CPU and the
router 0.1, so the worst case is 1.35 of the 2 CPUs. A customer goes to v2 if the SHA-256 of
`"eta-v2-canary:" + id`, scaled to [0, 1), is below the weight. That means each customer always gets the same arm, and
raising the weight only adds customers to v2. `X-Beta: 1` forces v2.

**C2.** `partC/verify_ray.py`, 1000 customer ids, weight 0.2:

| check | result |
|---|---|
| (a) share on v2 within 0.2 ± 0.04 | 214 / 1000 = 0.214, **PASS** |
| (b) same arm on a second call | 200 / 200, **PASS** |
| (c) same arm after a full redeploy | 200 / 200 (all new replicas), **PASS** |
| (d) weight 0.2 → 0.5, nobody moves back | 214 → 499 on v2, 0 moved back, **PASS** |
| (e) `X-Beta: 1` override | 50 / 50 answered by v2, **PASS** |

Optional autoscaling demo (`partC/autoscale_demo.txt`): under forced load the candidate went from 1 to 2 replicas
after about 16–18 s. It did not reach 3 within the 25 s run.

**C3.**
1. **`hash()`:** Python salts string hashes with a random seed in each process. The same customer would land in
   different buckets in different replicas and after every restart. SHA-256 gives the same value everywhere.
2. **Stickiness:** for the product, a customer refreshing the page shouldn't see their ETA jump (35 % of answers
   differ by more than 10 min). For the analysis, each customer must see only one model; otherwise outcomes can't be
   attributed to a model.
3. **Autoscaling:** `target_ongoing_requests=2`, because a request takes about 2 ms, so two in flight per replica
   keeps queueing short and p95 far below the SLO. `upscale_delay_s=5` reacts quickly when the canary weight goes up,
   and `downscale_delay_s=60` avoids flapping on bursty traffic. `max_replicas=3` keeps the worst case at 1.35 of the
   2 CPUs.

---

## Part D: Release gate

**D1.** `partD/smoke_eta.py` runs 9 checks and exits 0 only if all of them pass:
* `/healthz` and the expected model version;
* output format (finite values, 1 decimal, same answer twice);
* batch answers equal one-by-one answers;
* **3 model-sanity checks:** more distance, more traffic or more stops never shortens the ETA;
* **invalid input returns 422** (out of range, infeasible, empty batch);
* p95 under `--max-p95-ms`.

| run | result | p95 |
|---|---|---|
| Part A, v1 | 9/9 pass, exit 0 | 4.4 ms |
| Part A, v2 | 9/9 pass, exit 0 | 4.2 ms |
| Part C (Ray), forced to v2 with `--beta` | 9/9 pass | 11.9 ms |
| Negative control: expect v2 against the v1 server | 8/9, fails the version check, exit 1 | – |

**D2. Abort criteria for a 10 % canary of v2** (any one sets the weight back to 0)

| # | metric | abort if | window |
|---|---|---|---|
| 1 | v2 HTTP 5xx rate | > 1 % (min. 200 requests), or > 2× v1's rate | rolling 5 min |
| 2 | v2 p95 latency | > 80 ms in 3 consecutive 1-min windows, or p99 > 2× v1's p99 | 1 min × 3 / 10 min |
| 3 | v2 vs v1 on the same deliveries | > 50 % differ by more than 10 min (baseline 35 %), or any ETA ≤ 0 or > 24 h | rolling 30 min; bad values immediately |
| 4 | accuracy on delivered parcels | v2 MAE > 1.05 × v1's on rush-hour or rain deliveries, or late rate up > 2 pp | daily, min. 500 parcels per arm |

---

## Screenshots

All in [`screenshots/`](screenshots/), taken during my runs.

| Part | Screenshots |
|---|---|
| Setup | [S00 machine](screenshots/S00_machine.png) · [S01 data](screenshots/S01_data.png) |
| A | [A01 tests](screenshots/A01_pytest_partA.png) · [A02 mutation check](screenshots/A02_mutation_check.png) · [A03 valid request](screenshots/A03_curl_valid.png) · [A04 422 errors](screenshots/A04_curl_422.png) · [A05 metrics](screenshots/A05_metrics.png) · [A06 1-worker sweep](screenshots/A06_loadtest_1worker.png) · [A07 batch 1 vs 100](screenshots/A07_batch1_vs_100.png) · [A08 2-worker sweep](screenshots/A08_loadtest_2workers.png) · [A09 analysis](screenshots/A09_analysis.png) |
| B | [B01 gate tests](screenshots/B01_test_gate.png) · [B02 registry table](screenshots/B02_register_table.png) · [B03 MLflow aliases](screenshots/B03_mlflow_registry.png) · [B04 signature and pins](screenshots/B04_signature_pins.png) · [B05 gate](screenshots/B05_gate.png) · [B06 shadow](screenshots/B06_shadow.png) · [B07 alias demo](screenshots/B07_alias_demo.png) |
| C | [C01 Ray config](screenshots/C01_verify_config.png) · [C02 checks](screenshots/C02_verify_checks.png) · [C03 autoscaling](screenshots/C03_autoscale.png) · [C04 canary curl](screenshots/C04_canary_curl.png) |
| D | [D01 smoke v1](screenshots/D01_smoke_v1_pass.png) · [D02 wrong version](screenshots/D02_smoke_wrong_version_fail.png) · [D03 smoke v2](screenshots/D03_smoke_v2_pass.png) |
