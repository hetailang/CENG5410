# Open-loop H100 results

Status: passed. 9/9 independent processes, 18 windows, 7074 requests.

Throughput: emitted tokens in [10,40) seconds / 30 seconds; drain excluded. Latencies: arrivals in [10,40), including subsequent drain. Mean ± sample SD across independent processes.

| Profile | Budget | Load | Block | Output tok/s | Backlog slope req/s | Backlog at 40s | TTFT p95 ms |
|---|---|---|---:|---:|---:|---:|---:|
| mixed | ample_bound | high | 16 | 1687.8 ± 22.5 | 2.77 | 124.0 | 8027.1 |
| mixed | ample_bound | high | 32 | 1696.4 ± 12.3 | 2.69 | 120.7 | 7796.7 |
| mixed | ample_bound | high | 64 | 1704.2 ± 16.0 | 2.64 | 118.7 | 7632.2 |
| mixed | ample_bound | low | 16 | 505.4 ± 0.1 | -0.05 | 2.3 | 39.5 |
| mixed | ample_bound | low | 32 | 505.5 ± 0.1 | -0.05 | 3.0 | 39.6 |
| mixed | ample_bound | low | 64 | 505.5 ± 0.1 | -0.05 | 2.7 | 39.8 |

Synchronous engine; admissions quantized to step boundaries, measured lateness included in TTFT. Finite 30-second observation windows do not prove long-term stationarity. No HTTP or detokenization. Prompt content is replayed from 16 frozen validation requests per profile. HBM traffic is not measured here.
