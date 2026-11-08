"""
verify_ray.py -- Part C2: deploy eta_ray on a 2-CPU Ray and PROVE the sticky-canary properties with assertions.

    python partC/verify_ray.py | tee partC/verify_output.txt
    python partC/verify_ray.py --autoscale-demo          # optional: also show the candidate scaling up (max 3 replicas)

Checks (1000 distinct customer ids, weight 0.2):
  (a) share routed to the candidate is within +-4 percentage points of 0.2
  (b) 200 customers get the same arm on a second call
  (c) the same holds after DELETING and REDEPLOYING the identical app (new replicas)
  (d) after raising the weight 0.2 -> 0.5, no customer who was on the candidate moves back to prod
  (e) the X-Beta: 1 header forces the candidate for 50 requests (from customers that are on prod)
Exit status is non-zero if any assertion fails.
"""
import argparse
import concurrent.futures as cf
import os
import sys
import time
from collections import Counter

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ray  # noqa: E402
from ray import serve  # noqa: E402

import eta_ray  # noqa: E402

PORT = 8100
BASE = f"http://127.0.0.1:{PORT}"
URL = f"{BASE}/v1/models/eta:predict"
APP = "eta"
ROW = {"distance_km": 18.4, "n_stops": 6, "hour": 17, "weekday": 3, "traffic_index": 0.7, "rain": 0, "weight_kg": 9.0}
SESSION = requests.Session()


def banner(text):
    print(f"\n{'=' * 8} {text} {'=' * max(0, 70 - len(text))}", flush=True)


def deploy(weight, extra_work_ms=0.0):
    t0 = time.time()
    serve.run(eta_ray.build(weight=weight, extra_work_ms=extra_work_ms), name=APP, route_prefix="/")
    for _ in range(120):                                       # wait until the NEW router answers
        try:
            if SESSION.get(f"{BASE}/healthz", timeout=2).json().get("weight") == weight:
                break
        except Exception:
            pass
        time.sleep(0.25)
    print(f"deployed weight={weight} extra_work_ms={extra_work_ms} in {time.time() - t0:.1f}s")


def call(cid, headers=None):
    r = SESSION.post(URL, json={"customer_id": cid, "instances": [ROW]}, headers=headers or {}, timeout=30)
    assert r.status_code == 200, f"{cid}: HTTP {r.status_code} {r.text[:200]}"
    j = r.json()
    assert j["arm"] == j["model_version"], f"{cid}: arm {j['arm']} answered by model {j['model_version']}"
    return cid, j


def route_all(ids, headers=None, threads=8):
    """Return {customer_id: response json}; 8 client threads to keep the run short."""
    with cf.ThreadPoolExecutor(threads) as ex:
        return dict(ex.map(lambda c: call(c, headers), ids))


def replica_counts():
    deps = serve.status().applications[APP].deployments
    return {name: dict(d.replica_states) for name, d in deps.items()}


def show_deployment_config():
    banner("deployment configuration (fractional CPUs, replicas, autoscaling)")
    print("Ray cluster resources :", {k: v for k, v in ray.cluster_resources().items() if k in ("CPU", "memory")})
    print("CPU still available   :", round(ray.available_resources().get("CPU", 0.0), 2),
          f"(reserved = router {eta_ray.ROUTER_CPUS} + prod {eta_ray.PROD_REPLICAS} x {eta_ray.REPLICA_CPUS}"
          f" + candidate n x {eta_ray.REPLICA_CPUS})")
    print("replica states        :", replica_counts())
    print("candidate autoscaling :", eta_ray.CANDIDATE_AUTOSCALING)
    worst = eta_ray.ROUTER_CPUS + eta_ray.PROD_REPLICAS * eta_ray.REPLICA_CPUS \
        + eta_ray.CANDIDATE_AUTOSCALING["max_replicas"] * eta_ray.REPLICA_CPUS
    print(f"worst-case CPU at max replicas = {worst:.2f} of 2.0")
    assert worst <= 2.0 and eta_ray.REPLICA_CPUS < 1


def autoscale_demo(seconds=25, clients=12):
    banner("optional: candidate autoscaling under load (X-Beta forces every request to v2)")
    deploy(0.2, extra_work_ms=40)                    # 40 ms blocking work per request -> 1 replica ~ 25 req/s
    stop = time.time() + seconds
    timeline = []

    def hammer(i):
        n = 0
        while time.time() < stop:
            call(f"load-{i}-{n}", {"X-Beta": "1"}); n += 1
        return n

    with cf.ThreadPoolExecutor(clients + 1) as ex:
        futs = [ex.submit(hammer, i) for i in range(clients)]
        t0 = time.time()
        while time.time() < stop:
            states = replica_counts().get("EtaModelCandidate", {})
            timeline.append((round(time.time() - t0), states.get("RUNNING", 0), sum(states.values())))
            time.sleep(1)
        total = sum(f.result() for f in futs)
    for t, running, all_ in timeline[::2]:
        print(f"  t={t:>3}s  candidate replicas running={running} (incl. starting={all_})")
    print(f"requests sent: {total} in {seconds}s; max running candidate replicas = {max(r for _, r, _ in timeline)}")
    print("(downscale back to 1 happens after downscale_delay_s = "
          f"{eta_ray.CANDIDATE_AUTOSCALING['downscale_delay_s']} s of low load; not waited for here)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--autoscale-demo", action="store_true")
    ap.add_argument("--n-customers", type=int, default=1000)
    a = ap.parse_args()

    ray.init(num_cpus=2, include_dashboard=False, object_store_memory=200 * 1024 ** 2,
             logging_level="ERROR", log_to_driver=False)
    serve.start(http_options={"host": "127.0.0.1", "port": PORT}, logging_config={"log_level": "WARNING"})
    ids = [f"cust-{i:05d}" for i in range(a.n_customers)]
    results = {}

    banner("deploy build(weight=0.2) on a 2-CPU Ray")
    deploy(0.2)
    show_deployment_config()

    # (a) ------------------------------------------------------------------ share of CUSTOMERS on the candidate
    banner("(a) share of 1000 distinct customers routed to the candidate")
    first = route_all(ids)
    arms1 = {c: j["arm"] for c, j in first.items()}
    share = sum(a_ == "v2" for a_ in arms1.values()) / len(ids)
    expected = sum(eta_ray.bucket(c) < 0.2 for c in ids) / len(ids)
    print(f"arms: {dict(Counter(arms1.values()))} -> candidate share = {share:.3f} (target 0.200 +- 0.040)")
    print(f"offline recomputation with eta_ray.bucket(): {expected:.3f} (identical => routing is the hash, not luck)")
    print(f"replicas that answered: prod={len({j['served_by'] for j in first.values() if j['arm'] == 'v1'})}, "
          f"candidate={len({j['served_by'] for j in first.values() if j['arm'] == 'v2'})}")
    assert abs(share - 0.2) <= 0.04, f"share {share:.3f} outside 0.2 +- 0.04"
    assert share == expected
    results["a"] = f"share={share:.3f}"

    # (b) ------------------------------------------------------------------ stickiness on a second call
    banner("(b) 200 customers, second call")
    sample = ids[:200]
    second = {c: j["arm"] for c, j in route_all(sample).items()}
    same = sum(second[c] == arms1[c] for c in sample)
    print(f"same arm on second call: {same}/200  (sample: {[(c, arms1[c]) for c in sample[:5]]} ...)")
    assert same == 200
    results["b"] = f"{same}/200"

    # (c) ------------------------------------------------------------------ stickiness across a redeploy
    banner("(c) delete + redeploy the identical app, then the same 200 customers")
    old_replicas = {j["served_by"] for j in first.values()}
    serve.delete(APP)
    print("application deleted; replica states now:", {k: v.status for k, v in serve.status().applications.items()})
    deploy(0.2)
    third = route_all(sample)
    new_replicas = {j["served_by"] for j in third.values()}
    same = sum(third[c]["arm"] == arms1[c] for c in sample)
    print(f"replica ids before: {sorted(old_replicas)}")
    print(f"replica ids after : {sorted(new_replicas)}  (overlap: {len(old_replicas & new_replicas)} => new processes)")
    print(f"same arm after redeploy: {same}/200")
    assert not (old_replicas & new_replicas), "replicas were not replaced -- not a real redeploy"
    assert same == 200
    results["c"] = f"{same}/200 after redeploy"

    # (d) ------------------------------------------------------------------ monotone ramp 0.2 -> 0.5
    banner("(d) raise weight 0.2 -> 0.5 (in-place update of the router), all 1000 customers")
    deploy(0.5)
    arms4 = {c: j["arm"] for c, j in route_all(ids).items()}
    moved_back = [c for c in ids if arms1[c] == "v2" and arms4[c] == "v1"]
    moved_up = [c for c in ids if arms1[c] == "v1" and arms4[c] == "v2"]
    share5 = sum(v == "v2" for v in arms4.values()) / len(ids)
    print(f"candidate customers at 0.2: {sum(v == 'v2' for v in arms1.values())}; at 0.5: "
          f"{sum(v == 'v2' for v in arms4.values())} (share {share5:.3f})")
    print(f"moved prod -> candidate: {len(moved_up)};  moved candidate -> prod: {len(moved_back)}")
    assert not moved_back, f"{len(moved_back)} customers moved back to prod, e.g. {moved_back[:5]}"
    assert abs(share5 - 0.5) <= 0.04
    results["d"] = f"0 moved back, {len(moved_up)} moved up, share={share5:.3f}"

    # (e) ------------------------------------------------------------------ header override
    banner("(e) X-Beta: 1 forces the candidate (50 customers that are on prod)")
    on_prod = [c for c in ids if arms4[c] == "v1"][:50]
    forced = route_all(on_prod, headers={"X-Beta": "1"})
    n_v2 = sum(j["arm"] == "v2" and j["model_version"] == "v2" and j["routing"] == "x-beta" for j in forced.values())
    without = route_all(on_prod)
    n_v1 = sum(j["arm"] == "v1" for j in without.values())
    print(f"with header   : {n_v2}/50 answered by v2 (routing='x-beta')")
    print(f"without header: {n_v1}/50 still on v1 (the override is per request, it does not re-bucket)")
    assert n_v2 == 50 and n_v1 == 50
    results["e"] = f"{n_v2}/50 forced"

    if a.autoscale_demo:
        autoscale_demo()

    banner("SUMMARY: all assertions passed")
    for k, v in results.items():
        print(f"  ({k}) PASS  {v}")
    serve.shutdown()
    ray.shutdown()


if __name__ == "__main__":
    main()
