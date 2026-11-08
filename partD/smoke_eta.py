"""
smoke_eta.py -- Part D: release-gate smoke test for an ETA server. Exit 0 = all checks pass, 1 = any check fails.

    python partD/smoke_eta.py --url http://localhost:8000 --expect-version v1                 # Part A server
    python partD/smoke_eta.py --url http://localhost:8000 --expect-version v2 --max-p95-ms 80
    python partD/smoke_eta.py --url http://127.0.0.1:8100 --expect-version v2 --beta          # Part C (X-Beta: 1)

--url may be the base URL or the full .../v1/models/eta:predict URL.
Checks: health, version, response contract, batch order, 3 model-sanity checks (distance, traffic, stops must
not shorten the ETA), invalid input -> 422 (range + infeasible), and p95 latency of single-row requests.
"""
import argparse
import math
import sys
import time
import uuid

import requests

PREDICT = "/v1/models/eta:predict"
BASE_ROW = {"distance_km": 25.0, "n_stops": 5, "hour": 11, "weekday": 2,
            "traffic_index": 0.4, "rain": 0, "weight_kg": 10.0}


class Smoke:
    def __init__(self, url, expect_version, max_p95_ms, n_latency, beta, customer_id, timeout):
        url = url.rstrip("/")
        self.base = url[: -len(PREDICT)] if url.endswith(PREDICT) else url
        self.expect, self.max_p95, self.n_latency, self.timeout = expect_version, max_p95_ms, n_latency, timeout
        self.customer_id = customer_id
        self.headers = {"X-Beta": "1"} if beta else {}
        self.s = requests.Session()
        self.results = []

    # ------------------------------------------------------------------ helpers
    def post(self, rows, headers=None, body=None):
        body = body if body is not None else {"customer_id": self.customer_id, "instances": rows}
        return self.s.post(self.base + PREDICT, json=body, headers={**self.headers, **(headers or {})},
                           timeout=self.timeout)

    def predict(self, rows):
        r = self.post(rows)
        if r.status_code != 200:
            raise AssertionError(f"HTTP {r.status_code}: {r.text[:120]}")
        return r.json()

    def check(self, name, fn):
        t0 = time.perf_counter()
        try:
            detail = fn()
            ok = True
        except AssertionError as e:
            ok, detail = False, str(e)
        except requests.RequestException as e:
            ok, detail = False, f"request failed: {type(e).__name__}: {e}"[:200]
        except Exception as e:                                      # never crash the gate itself
            ok, detail = False, f"{type(e).__name__}: {e}"[:200]
        self.results.append((name, ok, detail, (time.perf_counter() - t0) * 1000))

    def monotone(self, field, values):
        rows = [{**BASE_ROW, field: v} for v in values]
        preds = self.predict(rows)["predictions"]
        pairs = list(zip(values, preds))
        bad = [(a, b) for a, b in zip(pairs, pairs[1:]) if b[1] < a[1]]
        assert not bad, f"{field} up but ETA down: {bad}"
        return f"{field} {values} -> ETA {preds}"

    # ------------------------------------------------------------------ checks
    def c_health(self):
        r = self.s.get(self.base + "/healthz", timeout=self.timeout)
        assert r.status_code == 200, f"/healthz HTTP {r.status_code}"
        j = r.json()
        assert j.get("status") == "ok", f"/healthz body {j}"
        return f"/healthz -> {j}"

    def c_version(self):
        got = self.predict([BASE_ROW])["model_version"]
        assert got == self.expect, f"serving {got!r}, expected {self.expect!r}"
        hz = self.s.get(self.base + "/healthz", timeout=self.timeout).json().get("model_version")
        assert hz in (None, self.expect) or self.headers, f"/healthz says {hz!r}, expected {self.expect!r}"
        return f"model_version={got}"

    def c_contract(self):
        rows = [{**BASE_ROW, "distance_km": d} for d in (5.0, 40.0, 90.0)]
        rid = f"smoke-{uuid.uuid4().hex[:8]}"
        r = self.post(rows, headers={"X-Request-ID": rid})
        assert r.status_code == 200, f"HTTP {r.status_code}: {r.text[:120]}"
        j = r.json()
        p = j["predictions"]
        assert isinstance(p, list) and len(p) == 3, f"expected 3 predictions, got {p}"
        assert all(isinstance(x, (int, float)) and math.isfinite(x) and 0 < x <= 24 * 60 for x in p), \
            f"implausible ETA (must be 0 < eta <= 1440 min): {p}"
        assert all(round(x, 1) == x for x in p), f"not rounded to 1 decimal: {p}"
        assert self.predict(rows)["predictions"] == p, "same input gave a different answer (non-deterministic)"
        if "request_id" in j:                                        # Part A contract
            assert j["request_id"] == rid == r.headers.get("X-Request-ID"), "X-Request-ID not echoed"
        return f"3 rows -> {p} min; deterministic; request id {'echoed' if 'request_id' in j else 'n/a'}"

    def c_batch_order(self):
        rows = [{**BASE_ROW, "distance_km": d, "n_stops": s} for d, s in ((3, 1), (120, 18), (45, 9), (12, 30))]
        batch = self.predict(rows)["predictions"]
        single = [self.predict([r])["predictions"][0] for r in rows]
        assert batch == single, f"batch {batch} != one-by-one {single}"
        return f"batch == one-by-one, order kept: {batch}"

    def c_invalid(self):
        out = []
        for label, row in (("distance_km=-5", {**BASE_ROW, "distance_km": -5}),
                           ("hour=25", {**BASE_ROW, "hour": 25}),
                           ("200 km + 30 stops", {**BASE_ROW, "distance_km": 200, "n_stops": 30})):
            r = self.post([row])
            assert r.status_code == 422, f"{label}: expected 422, got {r.status_code}"
            out.append(f"{label}->422")
        r = self.post([], body={"customer_id": self.customer_id, "instances": []})
        assert r.status_code == 422, f"empty batch: expected 422, got {r.status_code}"
        assert "infeasible" in self.post([{**BASE_ROW, "distance_km": 200, "n_stops": 30}]).text, \
            "infeasible delivery rejected without the word 'infeasible'"
        return ", ".join(out + ["empty->422"])

    def c_latency(self):
        for _ in range(10):                                          # warm-up, not timed
            self.predict([BASE_ROW])
        lat = []
        for i in range(self.n_latency):
            row = {**BASE_ROW, "distance_km": 5 + (i % 50)}
            t0 = time.perf_counter()
            self.predict([row])
            lat.append((time.perf_counter() - t0) * 1000)
        lat.sort()
        p50, p95 = lat[len(lat) // 2], lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        assert p95 <= self.max_p95, f"p95 {p95:.1f} ms > {self.max_p95} ms"
        return f"{self.n_latency} single-row requests: p50 {p50:.1f} ms, p95 {p95:.1f} ms (limit {self.max_p95} ms)"

    def run(self):
        self.check("health: /healthz is 200 + status ok", self.c_health)
        self.check(f"version: serves {self.expect}", self.c_version)
        self.check("contract: 3 finite ETAs, 1 decimal, deterministic", self.c_contract)
        self.check("contract: batch == one-by-one (order kept)", self.c_batch_order)
        self.check("sanity: longer distance never shortens ETA", lambda: self.monotone("distance_km", [2, 10, 30, 60, 120]))
        self.check("sanity: heavier traffic never shortens ETA", lambda: self.monotone("traffic_index", [0.0, 0.25, 0.5, 0.75, 1.0]))
        self.check("sanity: more stops never shorten ETA", lambda: self.monotone("n_stops", [1, 5, 10, 20]))
        self.check("validation: invalid input -> 422", self.c_invalid)
        self.check(f"latency: p95 <= {self.max_p95:g} ms", self.c_latency)
        return self.report()

    def report(self):
        print(f"smoke test against {self.base}  (expect {self.expect}{', X-Beta: 1' if self.headers else ''})")
        width = max(len(n) for n, *_ in self.results)
        for name, ok, detail, ms in self.results:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
        failed = [n for n, ok, *_ in self.results if not ok]
        print(f"RESULT: {'PASS' if not failed else 'FAIL'} -- {len(self.results) - len(failed)}/{len(self.results)} "
              f"checks passed" + (f"; failed: {failed}" if failed else ""))
        return 0 if not failed else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="Release-gate smoke test for the SwiftParcel ETA service.")
    ap.add_argument("--url", required=True, help="base URL (http://host:port) or the full :predict URL")
    ap.add_argument("--expect-version", required=True, help="model_version the server must report, e.g. v1")
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--n-latency", type=int, default=100, help="single-row requests used for the p95 check")
    ap.add_argument("--beta", action="store_true", help="send X-Beta: 1 (forces the candidate on the Ray canary)")
    ap.add_argument("--customer-id", default="smoke-test", help="customer_id sent in the body (used by Part C)")
    ap.add_argument("--timeout", type=float, default=5.0)
    a = ap.parse_args(argv)
    return Smoke(a.url, a.expect_version, a.max_p95_ms, a.n_latency, a.beta, a.customer_id, a.timeout).run()


if __name__ == "__main__":
    sys.exit(main())
