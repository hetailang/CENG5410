# KV budget pressure experiment

Status: **passed**. Completed processes: 81/81. Dataset split: **validation**.

3888 timed requests; 14469 allocator steps checked; zero allocation mismatches in successful runs; failed attempts: 0.

Frozen trace SHA-256: `ebfa80a9e0c9f1e20d33824343c6590449efb81a75003512115ecc1105309861`. GPU: `NVIDIA H100 80GB HBM3, GPU-0dfa8abf-a893-c87d-f50a-8927414eb31e, 580.95.05, 81559, 0, 0`.

| Workload | Budget MiB | B | Processes | Output tok/s ± process SD | Preemptions / burst | Recomputed tokens / burst | Mean running / waiting | TTFT p95 ms | TPOT p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| long | 1536 | 16 | 3 | 1350.1 ± 8.2 | 0.00 | 0.0 | 13.34 / 2.30 | 517.3 | 10.92 |
| long | 1536 | 32 | 3 | 1323.9 ± 29.9 | 0.00 | 0.0 | 13.34 / 2.29 | 524.5 | 11.13 |
| long | 1536 | 64 | 3 | 1339.3 ± 21.9 | 0.00 | 0.0 | 13.34 / 2.30 | 521.4 | 10.96 |
| long | 1376 | 16 | 3 | 1339.8 ± 18.9 | 0.00 | 0.0 | 13.34 / 2.30 | 518.0 | 10.98 |
| long | 1376 | 32 | 3 | 1348.2 ± 5.5 | 0.00 | 0.0 | 13.33 / 2.30 | 518.2 | 10.95 |
| long | 1376 | 64 | 3 | 1356.6 ± 10.2 | 0.00 | 0.0 | 13.32 / 2.31 | 516.3 | 10.83 |
| long | 1024 | 16 | 3 | 843.4 ± 16.6 | 1.00 | 1414.0 | 8.25 / 2.97 | 1510.3 | 13.12 |
| long | 1024 | 32 | 3 | 857.9 ± 4.0 | 1.00 | 1404.0 | 8.23 / 3.00 | 1476.2 | 13.71 |
| long | 1024 | 64 | 3 | 857.3 ± 3.1 | 1.00 | 1382.0 | 8.22 / 3.06 | 1474.0 | 14.94 |
| mixed | 1024 | 16 | 3 | 1559.6 ± 11.3 | 0.00 | 0.0 | 14.24 / 1.49 | 324.9 | 9.67 |
| mixed | 1024 | 32 | 3 | 1570.6 ± 5.7 | 0.00 | 0.0 | 14.24 / 1.49 | 321.8 | 9.57 |
| mixed | 1024 | 64 | 3 | 1564.6 ± 30.3 | 0.00 | 0.0 | 14.23 / 1.50 | 326.8 | 9.75 |
| mixed | 864 | 16 | 3 | 1433.3 ± 24.3 | 1.00 | 1511.0 | 13.38 / 1.44 | 324.9 | 9.82 |
| mixed | 864 | 32 | 3 | 1348.8 ± 16.1 | 1.00 | 1498.0 | 12.58 / 1.41 | 325.0 | 9.74 |
| mixed | 864 | 64 | 3 | 1275.7 ± 7.9 | 1.00 | 1483.0 | 11.74 / 1.40 | 320.7 | 10.03 |
| mixed | 768 | 16 | 3 | 927.1 ± 15.2 | 2.00 | 1911.0 | 8.54 / 1.44 | 1303.3 | 9.69 |
| mixed | 768 | 32 | 3 | 929.5 ± 14.6 | 2.00 | 1890.0 | 8.55 / 1.52 | 1284.1 | 10.03 |
| mixed | 768 | 64 | 3 | 920.9 ± 7.4 | 2.00 | 1853.0 | 8.50 / 1.64 | 1304.4 | 11.38 |
| short | 512 | 16 | 3 | 1888.4 ± 32.4 | 0.00 | 0.0 | 15.56 / 0.28 | 101.2 | 8.22 |
| short | 512 | 32 | 3 | 1913.0 ± 21.2 | 0.00 | 0.0 | 15.56 / 0.29 | 102.4 | 8.10 |
| short | 512 | 64 | 3 | 1916.6 ± 40.2 | 0.00 | 0.0 | 15.56 / 0.29 | 99.9 | 8.19 |
| short | 352 | 16 | 3 | 1892.5 ± 25.6 | 0.00 | 0.0 | 15.56 / 0.28 | 100.5 | 8.88 |
| short | 352 | 32 | 3 | 1817.5 ± 10.0 | 1.00 | 426.0 | 14.66 / 0.33 | 100.0 | 8.02 |
| short | 352 | 64 | 3 | 1614.9 ± 26.9 | 1.00 | 406.0 | 13.04 / 0.41 | 100.0 | 9.02 |
| short | 256 | 16 | 3 | 1101.4 ± 18.9 | 5.00 | 1806.0 | 8.93 / 1.46 | 102.2 | 13.56 |
| short | 256 | 32 | 3 | 1051.7 ± 3.0 | 5.00 | 1768.0 | 8.47 / 1.53 | 101.5 | 14.41 |
| short | 256 | 64 | 3 | 1042.5 ± 5.4 | 4.00 | 1390.0 | 8.29 / 1.81 | 1061.5 | 14.24 |

## Method and interpretation

Each condition uses an actual fixed KV allocation, BF16 Qwen2.5-7B-Instruct, FA3, CUDA graphs, synchronous in-process vLLM, max_num_seqs=16, max_model_len=2048, max_num_batched_tokens=2048, no prefix caching or speculation. Frozen requests are unchanged; run configuration is separate. Startup and complete warmup/probe bursts are excluded from timing. A process then runs three timed bursts. Full mode uses three independent process launches per condition; initial critical diagnostics precede the other conditions, with seeded randomized order within the phases. No concurrent GPU model workers run.

Timing instrumentation captures only scalar schedule state and token counts. Recomputed tokens = total scheduled positions − sum(prompt+output−1), valid for this no-cache/no-speculation configuration after all requests complete. A separate detailed probe independently counts replayed position intervals after preemption, including chunked replay. Native block tables and pool counts are checked against the allocation formula at every probe step. Mean running/waiting counts are weighted by engine-step wall duration using the post-schedule/pre-execution state; initial queue time is vLLM first-scheduled minus queued time. Neither is a sustainable online queue-growth metric.

Throughput is finite-burst output tokens divided by elapsed wall time, including enqueue and drain. TTFT is from common logical burst arrival; TPOT is per-request (last−first token)/(output−1), including any mid-generation stalls. Latency p95 pools requests across successful repetitions; throughput SD uses independent process means, not all within-process bursts as independent observations. Prediction rows are static upper bounds and do not predict throughput or guarantee a particular number of preemptions.

No HTTP or detokenization is included. This phase uses a frozen validation trace. Budgets retain their train-derived labels; a budget labelled critical need not be critical for a new trace. This single trace does not establish generalization across the dataset. Continuous open-loop arrivals and kernel profiling remain separate experiments. A scratch copy of the identical runtime/model may accelerate startup; its model checksums and package inventory are recorded. Absolute throughput should be compared within this matrix, since timing instrumentation was expanded relative to the earlier ample-budget pilot. Separate experiment directories may also use different physical GPUs; consult their UUIDs before making comparisons.

Raw evidence: experiment.json, predictions.json, source/, and runs/<condition>/attempt-*/ containing run_config.json, settings.json, report.json, worker.log, gpu.csv, probe-*.json and timing-*.json. Partial outputs are explicitly suffixed -partial; failed attempts are retained and excluded from successful-run means.
