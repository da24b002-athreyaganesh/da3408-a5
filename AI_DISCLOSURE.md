# AI disclosure (DA3408 Module 4, Assignment 5)

## 1. Tools used
**Claude Code** (Anthropic, model Claude Opus 5.5).

## 2. How the tool was used
**What the AI generated (first drafts that I then reviewed):**
* The code in `partA/` to `partD/`: `eta_app.py`, `test_eta_app.py`, `mutation_check.py`, `analyze_loadtest.py`,
  `eta_mlflow.py`, `test_gate.py`, `eta_ray.py`, `verify_ray.py` and `smoke_eta.py`.
* While drafting, the tool ran the test suites and a trial of each part on my laptop to check the code works. None of the numbers in the report come from those trial runs.
* After I had run everything, the tool read my saved output files and my terminal logs, and transcribed the measured numbers into `REPORT.md`. 

**What I did myself:**
* I read and reviewed every file before running it, and I can explain each design decision: the request-id middleware, the metrics format, the pure `decide()` function, alias resolution, SHA-256 bucketing and the autoscaling parameters.
* I ran **every** command for the final results myself in my own terminal, as listed in `README.md`: the tests, the load tests, MLflow registration, the gate, the shadow test, the Ray verification and the smoke tests.
* **All numbers in `REPORT.md` and every `*_output.txt` / `*.json` file come from my own runs.** No metric was invented, edited or simulated.
* I checked every number in `REPORT.md` against my output files and terminal logs, and I agree with and can explain the interpretation: the saturation point, capacity, whether the change doubled capacity, and the promotion decision.



## 3. Impact
The AI shortened the boilerplate (FastAPI and Ray scaffolding, MLflow logging calls, test scaffolding) and suggested the overall structure. My time went into running the experiments, checking the results, and making sure I understand and can defend every part of the submission.
