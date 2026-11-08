### A3.1 Load-test sweep (v1, batch 1, 4 s per level)
| clients N | requests | X (req/s) | p50 ms | p95 ms | p99 ms | errors | Little R=N/X ms | p95 <= SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 2241 | 560.2 | 1.7 | 2.2 | 2.7 | 0 | 1.8 | yes |
| 2 | 3161 | 790.2 | 2.4 | 3.6 | 4.3 | 0 | 2.5 | yes |
| 4 | 3061 | 765.2 | 4.9 | 7.8 | 11.2 | 0 | 5.2 | yes |
| 8 | 2670 | 667.5 | 11.3 | 19.0 | 24.9 | 0 | 12.0 | yes |
| 16 | 2377 | 594.2 | 25.6 | 40.9 | 49.6 | 0 | 26.9 | yes |

### A3.2 Saturation and capacity
* No-load service time: R_min = 1/X(N=1) = 1000/560.2 = **1.79 ms**.
* Peak throughput X_max = **790.2 req/s** (at N = 2).
* Little's-Law knee: N* = X_max x R_min = 790.2 x 0.00179 s = **1.41 clients**. Above N* the server is busy all the time, so extra clients can only queue: X stays flat and R grows ~linearly with N (compare the `Little R=N/X` column with p50).
* Empirical knee (first N whose throughput is < 1.15x the previous step): **N = 4**.
* Highest measured throughput that meets p95 <= 80 ms with 0 errors: **790.2 req/s** (N = 2, p95 = 3.6 ms).
* Sustained (plateau) throughput beyond the knee: **~594 req/s** (minimum of the post-knee points).
* At N = 16 the tail ratio p95/p50 = 1.60; with R ~ N/X the SLO would be crossed near N ~ SLO x X_plateau / ratio = 0.080 x 594 / 1.60 = **30 concurrent clients** (extrapolation, not measured).

### A3.3 Cost per row, concurrency 1
| batch | X (req/s) | rows/s | mean ms/request = 1000/X | **ms/row** | p50 ms/request |
|---:|---:|---:|---:|---:|---:|
| 1 | 487.8 | 488 | 2.05 | **2.0500** | 1.9 |
| 100 | 386.2 | 38620 | 2.59 | **0.0259** | 2.4 |

Per-row cost ratio (batch 1 / batch 100): **79x**.

### A3.4 Change: 2 uvicorn workers
| clients N | requests | X (req/s) | p50 ms | p95 ms | p99 ms | errors | Little R=N/X ms | p95 <= SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 2075 | 518.8 | 1.8 | 2.6 | 3.1 | 0 | 1.9 | yes |
| 2 | 3893 | 973.2 | 2.0 | 2.8 | 3.3 | 0 | 2.1 | yes |
| 4 | 5457 | 1364.2 | 2.7 | 4.5 | 5.6 | 0 | 2.9 | yes |
| 8 | 5212 | 1303.0 | 5.9 | 10.1 | 12.4 | 0 | 6.1 | yes |
| 16 | 5172 | 1293.0 | 12.1 | 17.9 | 21.1 | 0 | 12.4 | yes |

| clients N | X before (req/s) | X after: 2 uvicorn workers | speed-up | p95 before ms | p95 after ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 560.2 | 518.8 | 0.93x | 2.2 | 2.6 |
| 2 | 790.2 | 973.2 | 1.23x | 3.6 | 2.8 |
| 4 | 765.2 | 1364.2 | 1.78x | 7.8 | 4.5 |
| 8 | 667.5 | 1303.0 | 1.95x | 19.0 | 10.1 |
| 16 | 594.2 | 1293.0 | 2.18x | 40.9 | 17.9 |

Peak throughput: 790.2 -> 1364.2 req/s = **1.73x**.
