"""
mutation_check.py -- evidence that test_eta_app.py FAILS when a required behaviour is broken (rubric A2).

    python partA/mutation_check.py

For each mutation: copy eta_app.py + test_eta_app.py into a temp folder, break ONE behaviour with a text
replacement, run pytest there and record how many tests fail. A mutation that no test catches is "SURVIVED".
eta_app.py itself is never modified.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = Path(os.environ.get("ETA_MODEL", HERE.parent / "data/eta_v1.joblib")).resolve()

MUTATIONS = [  # (behaviour that gets broken, original text, replacement)
    ("cross-field rule removed", "if self.distance_km > 150 and self.n_stops > 20:", "if False:"),
    ("no rounding to 1 decimal", "round(float(m), 1)", "round(float(m), 3)"),
    ("batch order reversed", "for m in minutes]", "for m in minutes][::-1]"),
    ("hour range widened to 24", "hour: int = Field(ge=0, le=23)", "hour: int = Field(ge=0, le=24)"),
    ("rain accepts 2", "rain: Literal[0, 1]", "rain: Literal[0, 1, 2]"),
    ("max batch 500 removed", "max_length=MAX_BATCH", "max_length=100000"),
    ("empty batch allowed", "min_length=1, max_length=MAX_BATCH", "min_length=0, max_length=MAX_BATCH"),
    ("X-Request-ID header dropped", 'MutableHeaders(scope=message)["X-Request-ID"] = rid', "pass"),
    ("client request id ignored", "rid = _client_request_id(scope) or str(uuid.uuid4())", "rid = str(uuid.uuid4())"),
    ("422 body shape changed", '"error": "validation_failed"', '"error": "bad_request"'),
    ("/metrics counted", 'if path != "/metrics":', "if True:"),
    ("histogram +Inf bucket removed", "out.append(f'eta_request_latency_seconds_bucket{{le=\"+Inf\"}} {self.latency_count}')", "pass"),
    ("model not read from module variable", "np.asarray(model.predict(X)", 'np.asarray(bundle["model"].predict(X)'),
    ("exception text leaked in 500", '"message": "prediction failed"', '"message": traceback.format_exc()'),
]


def run_case(tmp, source, old, new):
    if old not in source:
        return "PATTERN NOT FOUND", ""
    mutated = source.replace(old, new, 1)
    if "traceback.format_exc" in new:
        mutated = "import traceback\n" + mutated
    (tmp / "eta_app.py").write_text(mutated)
    env = {**os.environ, "ETA_MODEL": str(MODEL), "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_eta_app.py"],
                       cwd=tmp, env=env, capture_output=True, text=True)
    summary = (p.stdout.strip().splitlines() or ["?"])[-1]
    failed = re.search(r"(\d+) failed", summary)
    return ("CAUGHT" if failed else "SURVIVED"), summary


def main():
    source = (HERE / "eta_app.py").read_text()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        shutil.copy(HERE / "test_eta_app.py", tmp)
        verdict, summary = run_case(tmp, source, "", "")             # unmutated baseline must pass
        print(f"{'baseline (no mutation)':40s} {summary}")
        survived = 0
        for name, old, new in MUTATIONS:
            verdict, summary = run_case(tmp, source, old, new)
            survived += verdict != "CAUGHT"
            print(f"{name:40s} {verdict:9s} {summary}")
    print(f"\n{len(MUTATIONS) - survived}/{len(MUTATIONS)} mutations caught by the test suite")
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
