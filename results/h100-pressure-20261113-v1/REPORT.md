# KV budget pressure experiment

Status: **passed**. Completed processes: 81/81.

3888 timed requests; 13977 allocator steps checked; zero allocation mismatches in successful runs; failed attempts: 0.

Frozen trace SHA-256: `a64734b9e19427fa69065994b415ab6b2d0c9a120a780141a10e219f49b3ca45`. GPU: `NVIDIA H100 80GB HBM3, GPU-c6c439dd-10e0-07b0-e469-474abd96fb81, 580.95.05, 81559, 0, 0`.

| Workload | Budget MiB | B | Processes | Output tok/s ± process SD | Preemptions / burst | Recomputed tokens / burst | Mean running / waiting | TTFT p95 ms | TPOT p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| long | 1536 | 16 | 3 | 1352.0 ± 10.5 | 0.00 | 0.0 | 13.27 / 2.31 | 517.3 | 10.82 |
| long | 1536 | 32 | 3 | 1360.0 ± 9.0 | 0.00 | 0.0 | 13.26 / 2.31 | 515.2 | 10.77 |
| long | 1536 | 64 | 3 | 1361.8 ± 12.6 | 0.00 | 0.0 | 13.25 / 2.32 | 517.5 | 10.77 |
| long | 1376 | 16 | 3 | 1354.9 ± 4.4 | 0.00 | 0.0 | 13.28 / 2.30 | 516.3 | 10.85 |
| long | 1376 | 32 | 3 | 1356.6 ± 20.5 | 0.00 | 0.0 | 13.26 / 2.32 | 517.6 | 10.75 |
| long | 1376 | 64 | 3 | 1312.5 ± 2.3 | 1.00 | 1536.0 | 13.00 / 2.25 | 514.8 | 10.78 |
| long | 1024 | 16 | 3 | 877.6 ± 4.7 | 0.00 | 0.0 | 8.16 / 3.10 | 1431.5 | 9.90 |
| long | 1024 | 32 | 3 | 857.1 ± 6.8 | 1.00 | 1419.0 | 8.18 / 3.11 | 1492.7 | 10.11 |
| long | 1024 | 64 | 3 | 853.6 ± 13.3 | 1.00 | 1401.0 | 8.12 / 3.16 | 1481.3 | 10.65 |
| mixed | 1024 | 16 | 3 | 1607.5 ± 8.8 | 0.00 | 0.0 | 14.34 / 1.37 | 300.6 | 9.32 |
| mixed | 1024 | 32 | 3 | 1594.6 ± 11.0 | 0.00 | 0.0 | 14.34 / 1.37 | 301.6 | 9.41 |
| mixed | 1024 | 64 | 3 | 1607.6 ± 28.5 | 0.00 | 0.0 | 14.34 / 1.36 | 297.9 | 9.41 |
| mixed | 864 | 16 | 3 | 1604.5 ± 24.9 | 0.00 | 0.0 | 14.34 / 1.37 | 300.5 | 9.42 |
| mixed | 864 | 32 | 3 | 1612.6 ± 13.7 | 0.00 | 0.0 | 14.34 / 1.37 | 300.1 | 9.36 |
| mixed | 864 | 64 | 3 | 1437.5 ± 24.0 | 1.00 | 1558.0 | 13.12 / 1.34 | 300.4 | 9.41 |
| mixed | 768 | 16 | 3 | 1054.7 ± 10.4 | 1.00 | 1478.0 | 9.44 / 1.28 | 299.4 | 12.74 |
| mixed | 768 | 32 | 3 | 1020.4 ± 6.9 | 2.00 | 1784.0 | 9.24 / 1.28 | 299.7 | 13.29 |
| mixed | 768 | 64 | 3 | 949.3 ± 24.8 | 2.00 | 1846.0 | 8.51 / 1.35 | 1250.0 | 9.69 |
| short | 512 | 16 | 3 | 1990.1 ± 9.0 | 0.00 | 0.0 | 15.65 / 0.29 | 89.8 | 7.75 |
| short | 512 | 32 | 3 | 1983.1 ± 9.3 | 0.00 | 0.0 | 15.66 / 0.29 | 87.9 | 7.79 |
| short | 512 | 64 | 3 | 1981.0 ± 19.4 | 0.00 | 0.0 | 15.65 / 0.29 | 90.1 | 7.82 |
| short | 352 | 16 | 3 | 1938.0 ± 56.0 | 0.00 | 0.0 | 15.66 / 0.29 | 93.1 | 8.52 |
| short | 352 | 32 | 3 | 1963.4 ± 32.5 | 0.00 | 0.0 | 15.66 / 0.28 | 88.4 | 7.93 |
| short | 352 | 64 | 3 | 1842.5 ± 23.5 | 1.00 | 420.0 | 14.54 / 0.34 | 89.4 | 7.98 |
| short | 256 | 16 | 3 | 1182.6 ± 5.6 | 5.00 | 1628.0 | 9.34 / 1.25 | 91.7 | 12.86 |
| short | 256 | 32 | 3 | 1141.1 ± 16.0 | 5.00 | 1575.0 | 9.01 / 1.43 | 88.7 | 13.30 |
| short | 256 | 64 | 3 | 1106.6 ± 4.6 | 5.00 | 1511.0 | 8.61 / 1.62 | 89.7 | 13.83 |

## Method and interpretation

Each condition uses an actual fixed KV allocation, BF16 Qwen2.5-7B-Instruct, FA3, CUDA graphs, synchronous in-process vLLM, max_num_seqs=16, max_model_len=2048, max_num_batched_tokens=2048, no prefix caching or speculation. Frozen requests are unchanged; run configuration is separate. Startup and complete warmup/probe bursts are excluded from timing. A process then runs three timed bursts. Full mode uses three independent process launches per condition; initial critical diagnostics precede the other conditions, with seeded randomized order within the phases. No concurrent GPU model workers run.

Timing instrumentation captures only scalar schedule state and token counts. Recomputed tokens = total scheduled positions − sum(prompt+output−1), valid for this no-cache/no-speculation configuration after all requests complete. A separate detailed probe independently counts replayed position intervals after preemption, including chunked replay. Native block tables and pool counts are checked against the allocation formula at every probe step. Mean running/waiting counts are weighted by engine-step wall duration using the post-schedule/pre-execution state; initial queue time is vLLM first-scheduled minus queued time. Neither is a sustainable online queue-growth metric.

Throughput is finite-burst output tokens divided by elapsed wall time, including enqueue and drain. TTFT is from common logical burst arrival; TPOT is per-request (last−first token)/(output−1), including any mid-generation stalls. Latency p95 pools requests across successful repetitions; throughput SD uses independent process means, not all within-process bursts as independent observations. Prediction rows are static upper bounds and do not predict throughput or guarantee a particular number of preemptions.

No HTTP or detokenization is included. This phase reuses the pilot train trace for mechanism diagnosis and budget selection. Held-out trace validation, continuous open-loop arrivals and kernel profiling remain separate experiments. A scratch copy of the identical runtime/model may accelerate startup; its model checksums and package inventory are recorded. Absolute throughput should be compared within this matrix, since timing instrumentation was expanded relative to the earlier ample-budget pilot.

Raw evidence: experiment.json, predictions.json, source/, and runs/<condition>/attempt-*/ containing run_config.json, settings.json, report.json, worker.log, gpu.csv, probe-*.json and timing-*.json. Partial outputs are explicitly suffixed -partial; failed attempts are retained and excluded from successful-run means.
