"""
analyze_loadtest.py -- turn load_test.py JSON output into the Part A3 tables (Markdown) + Little's-Law reasoning.

    python partA/analyze_loadtest.py --sweep partA/loadtest_results.json \
        --batch1 partA/batch1.json --batch100 partA/batch100.json \
        --after partA/loadtest_workers2.json --after-label "2 uvicorn workers" \
        --out partA/loadtest_analysis.md

Every number printed here is computed from the JSON files you pass in; nothing is hard-coded.
Little's Law for a closed-loop test with no think time:  N (clients in flight) = X (req/s) * R (s per request).
"""
import argparse
import json


def load(path):
    with open(path) as f:
        return json.load(f)


def table(rows, slo_ms):
    out = ["| clients N | requests | X (req/s) | p50 ms | p95 ms | p99 ms | errors | Little R=N/X ms | p95 <= SLO |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    for r in rows:
        little = 1000 * r["concurrency"] / r["rps"] if r["rps"] else float("nan")
        ok = "yes" if r["p95_ms"] <= slo_ms and r["errors"] == 0 else "**no**"
        out.append(f"| {r['concurrency']} | {r['requests']} | {r['rps']:.1f} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | "
                   f"{r['p99_ms']:.1f} | {r['errors']} | {little:.1f} | {ok} |")
    return "\n".join(out)


def saturation(rows, slo_ms):
    rows = sorted(rows, key=lambda r: r["concurrency"])
    x1, r1 = rows[0]["rps"], 1000.0 / rows[0]["rps"]           # at N=1: R = 1/X (ms)
    xmax_row = max(rows, key=lambda r: r["rps"])
    xmax = xmax_row["rps"]
    last = rows[-1]
    n_star = xmax * r1 / 1000.0                                  # N* = X_max * R_min  (knee of the curve)
    knee = next((b["concurrency"] for a, b in zip(rows, rows[1:]) if b["rps"] < 1.15 * a["rps"]), None)
    meeting = [r for r in rows if r["p95_ms"] <= slo_ms and r["errors"] == 0]
    best = max(meeting, key=lambda r: r["rps"]) if meeting else None
    plateau = [r["rps"] for r in rows if knee is not None and r["concurrency"] >= knee]
    plateau_x = min(plateau) if plateau else last["rps"]
    tail = last["p95_ms"] / last["p50_ms"] if last["p50_ms"] else float("nan")
    n_slo = slo_ms / 1000.0 * plateau_x / tail                  # p95 ~ tail * N / X_plateau  <= SLO
    lines = [
        f"* No-load service time: R_min = 1/X(N=1) = 1000/{x1:.1f} = **{r1:.2f} ms**.",
        f"* Peak throughput X_max = **{xmax:.1f} req/s** (at N = {xmax_row['concurrency']}).",
        f"* Little's-Law knee: N* = X_max x R_min = {xmax:.1f} x {r1 / 1000:.5f} s = **{n_star:.2f} clients**. "
        "Above N* the server is busy all the time, so extra clients can only queue: X stays flat and R grows ~linearly "
        "with N (compare the `Little R=N/X` column with p50).",
        f"* Empirical knee (first N whose throughput is < 1.15x the previous step): "
        f"**N = {knee if knee is not None else 'not reached'}**.",
    ]
    if best:
        lines.append(f"* Highest measured throughput that meets p95 <= {slo_ms:g} ms with 0 errors: "
                     f"**{best['rps']:.1f} req/s** (N = {best['concurrency']}, p95 = {best['p95_ms']:.1f} ms).")
    else:
        lines.append(f"* **No** measured point meets p95 <= {slo_ms:g} ms.")
    lines += [
        f"* Sustained (plateau) throughput beyond the knee: **~{plateau_x:.0f} req/s** (minimum of the post-knee points).",
        f"* At N = {last['concurrency']} the tail ratio p95/p50 = {tail:.2f}; with R ~ N/X the SLO would be crossed near "
        f"N ~ SLO x X_plateau / ratio = {slo_ms / 1000:.3f} x {plateau_x:.0f} / {tail:.2f} = **{n_slo:.0f} concurrent "
        "clients** (extrapolation, not measured).",
    ]
    return "\n".join(lines)


def batch_cost(b1, b100):
    out = ["| batch | X (req/s) | rows/s | mean ms/request = 1000/X | **ms/row** | p50 ms/request |",
           "|---:|---:|---:|---:|---:|---:|"]
    per_row = {}
    for size, res in ((1, b1), (100, b100)):
        r = res[0]
        ms_req = 1000.0 / r["rps"]
        per_row[size] = ms_req / size
        out.append(f"| {size} | {r['rps']:.1f} | {r['rps'] * size:.0f} | {ms_req:.2f} | **{per_row[size]:.4f}** | "
                   f"{r['p50_ms']:.1f} |")
    out.append(f"\nPer-row cost ratio (batch 1 / batch 100): **{per_row[1] / per_row[100]:.0f}x**.")
    return "\n".join(out)


def compare(before, after, label):
    a = {r["concurrency"]: r for r in after}
    out = [f"| clients N | X before (req/s) | X after: {label} | speed-up | p95 before ms | p95 after ms |",
           "|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(before, key=lambda r: r["concurrency"]):
        if r["concurrency"] in a:
            s = a[r["concurrency"]]
            out.append(f"| {r['concurrency']} | {r['rps']:.1f} | {s['rps']:.1f} | {s['rps'] / r['rps']:.2f}x | "
                       f"{r['p95_ms']:.1f} | {s['p95_ms']:.1f} |")
    xb, xa = max(r["rps"] for r in before), max(r["rps"] for r in after)
    out.append(f"\nPeak throughput: {xb:.1f} -> {xa:.1f} req/s = **{xa / xb:.2f}x**.")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--batch1"); ap.add_argument("--batch100")
    ap.add_argument("--after"); ap.add_argument("--after-label", default="after the change")
    ap.add_argument("--slo-ms", type=float, default=80.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    sweep = load(a.sweep)
    parts = ["### A3.1 Load-test sweep (v1, batch 1, 4 s per level)", table(sweep, a.slo_ms),
             "", "### A3.2 Saturation and capacity", saturation(sweep, a.slo_ms)]
    if a.batch1 and a.batch100:
        parts += ["", "### A3.3 Cost per row, concurrency 1", batch_cost(load(a.batch1), load(a.batch100))]
    if a.after:
        after = load(a.after)
        parts += ["", f"### A3.4 Change: {a.after_label}", table(after, a.slo_ms), "",
                  compare(sweep, after, a.after_label)]
    text = "\n".join(parts) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
