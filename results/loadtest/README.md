# Load test: `POST /v2/rul`

`make loadtest` (Locust, `scripts/locustfile.py`). Each request carries the last
30 cycles of a random FD001 test engine; the server is one uvicorn worker
serving the 5-member Transformer bundle (`models/FD001`) on CPU. Locust ran on
the same 4-core machine.

| Scenario | Requests | Failures | Throughput | p50 | p95 | p99 |
|---|---|---|---|---|---|---|
| 1 client, 20 s | 149 | 0 | sequential | 12 ms | 17 ms | 21 ms |
| 20 clients, 60 s | 2,597 | 0 | 43 req/s | 350 ms | 460 ms | 500 ms |

One request (normalization, windowing, 5 forward passes, conformal interval,
risk and policy) takes about 12 ms. With 20 concurrent clients a single worker
saturates at about 43 requests per second and latency is queueing time; more
uvicorn workers or batching across engines would scale it. Raw Locust output:
`locust_stats.csv` and `locust_single_stats.csv`.
