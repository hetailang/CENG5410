# Open-loop H100 results

Status: passed. 54/54 independent processes, 108 windows, 43956 requests.

Throughput: emitted tokens in [10,40) seconds / 30 seconds; drain excluded. Latencies: arrivals in [10,40), including subsequent drain. Mean ± sample SD across independent processes.

| Profile | Budget | Load | Block | Output tok/s | Backlog slope req/s | Backlog at 40s | TTFT p95 ms |
|---|---|---|---:|---:|---:|---:|---:|
| long | ample | high | 16 | 1417.6 ± 31.1 | 2.31 | 132.7 | 9822.6 |
| long | ample | high | 32 | 1452.4 ± 8.7 | 2.00 | 121.0 | 8653.4 |
| long | ample | high | 64 | 1437.5 ± 14.2 | 2.18 | 131.3 | 9342.9 |
| long | ample | low | 16 | 472.4 ± 0.3 | 0.01 | 6.3 | 46.5 |
| long | ample | low | 32 | 472.3 ± 0.2 | 0.01 | 6.0 | 46.9 |
| long | ample | low | 64 | 472.1 ± 0.2 | 0.02 | 6.0 | 47.3 |
| long | tight | high | 16 | 1146.0 ± 34.5 | 4.51 | 217.0 | 21541.1 |
| long | tight | high | 32 | 1166.9 ± 13.5 | 4.36 | 209.3 | 20392.2 |
| long | tight | high | 64 | 1171.7 ± 7.4 | 4.28 | 207.3 | 20648.4 |
| long | tight | low | 16 | 471.9 ± 0.2 | 0.02 | 6.7 | 46.0 |
| long | tight | low | 32 | 472.0 ± 0.1 | 0.02 | 5.7 | 46.8 |
| long | tight | low | 64 | 471.9 ± 0.2 | 0.02 | 6.3 | 46.9 |
| mixed | ample | high | 16 | 1662.0 ± 15.3 | 2.94 | 130.7 | 8708.5 |
| mixed | ample | high | 32 | 1612.0 ± 46.2 | 3.36 | 146.3 | 9997.3 |
| mixed | ample | high | 64 | 1647.0 ± 34.3 | 3.08 | 138.3 | 9179.8 |
| mixed | ample | low | 16 | 505.4 ± 0.3 | -0.05 | 3.0 | 40.6 |
| mixed | ample | low | 32 | 505.2 ± 0.2 | -0.05 | 3.0 | 41.2 |
| mixed | ample | low | 64 | 505.5 ± 0.1 | -0.06 | 2.3 | 40.3 |
| mixed | tight | high | 16 | 1448.5 ± 14.9 | 4.64 | 196.0 | 15432.0 |
| mixed | tight | high | 32 | 1451.2 ± 24.5 | 4.58 | 192.3 | 15336.7 |
| mixed | tight | high | 64 | 1438.9 ± 10.1 | 4.67 | 200.7 | 16038.0 |
| mixed | tight | low | 16 | 505.2 ± 0.1 | -0.05 | 3.0 | 40.7 |
| mixed | tight | low | 32 | 505.3 ± 0.4 | -0.06 | 2.7 | 40.5 |
| mixed | tight | low | 64 | 505.3 ± 0.0 | -0.05 | 3.0 | 40.1 |
| short | ample | high | 16 | 1960.2 ± 60.2 | 3.17 | 176.7 | 9840.8 |
| short | ample | high | 32 | 1969.1 ± 44.4 | 3.16 | 173.7 | 9464.3 |
| short | ample | high | 64 | 1996.6 ± 22.7 | 2.90 | 165.0 | 8964.5 |
| short | ample | low | 16 | 493.6 ± 0.1 | 0.02 | 3.0 | 21.7 |
| short | ample | low | 32 | 493.7 ± 0.3 | 0.01 | 3.0 | 22.3 |
| short | ample | low | 64 | 493.7 ± 0.1 | 0.01 | 3.0 | 20.7 |
| short | tight | high | 16 | 1617.6 ± 6.2 | 5.85 | 281.3 | 19698.3 |
| short | tight | high | 32 | 1583.7 ± 12.3 | 6.15 | 288.3 | 21160.4 |
| short | tight | high | 64 | 1502.9 ± 41.0 | 6.76 | 313.3 | 24347.4 |
| short | tight | low | 16 | 493.7 ± 0.1 | 0.01 | 3.0 | 20.1 |
| short | tight | low | 32 | 493.6 ± 0.1 | 0.02 | 3.0 | 21.5 |
| short | tight | low | 64 | 493.5 ± 0.2 | 0.01 | 3.0 | 22.9 |

Synchronous engine; admissions quantized to step boundaries, measured lateness included in TTFT. Finite 30-second observation windows do not prove long-term stationarity. No HTTP or detokenization. Prompt content is replayed from 16 frozen validation requests per profile. HBM traffic is not measured here.
