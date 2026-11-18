# H100 pilot: reproducible requests → KV prediction → measurement

Trace SHA-256: `a64734b9e19427fa69065994b415ab6b2d0c9a120a780141a10e219f49b3ca45`

GPU: `NVIDIA H100 80GB HBM3, GPU-c6c439dd-10e0-07b0-e469-474abd96fb81, 580.95.05, 81559, 0, 0`. Block launch order: [32, 16, 64].

Qwen2.5-7B-Instruct, BF16 KV, FlashAttention 3, TP=1, CUDA graphs, 2 GiB explicit KV budget; synchronous vLLM 0.32.0+cu129 engine. Prefix caching, speculation, sliding windows and async scheduling are off.

432 timed requests completed; 0 preemptions; 0 unfinished. 1206 separately instrumented scheduler steps, 0 allocation mismatches.

| Workload | Block | Output tok/s (mean ± SD) | TTFT mean / p95 (ms) | TPOT mean / p95 (ms) | Peak occupied MiB (probe) | Max waste MiB (probe) |
|---|---:|---:|---:|---:|---:|---:|
| short | 16 | 1960.7 ± 10.3 | 66.9 / 90.6 | 7.67 / 7.86 | 340.38 | 8.91 |
| long | 16 | 1338.5 ± 9.6 | 296.7 / 518.0 | 9.38 / 10.90 | 1361.50 | 8.09 |
| mixed | 16 | 1597.1 ± 5.9 | 173.8 / 294.0 | 8.54 / 9.41 | 851.38 | 7.93 |
| short | 32 | 1974.5 ± 3.5 | 66.2 / 90.6 | 7.61 / 7.76 | 350.00 | 18.54 |
| long | 32 | 1347.1 ± 4.7 | 297.7 / 516.4 | 9.31 / 10.86 | 1370.25 | 15.97 |
| mixed | 32 | 1602.5 ± 2.5 | 173.7 / 294.9 | 8.51 / 9.36 | 859.25 | 16.68 |
| short | 64 | 1981.8 ± 2.6 | 65.9 / 88.0 | 7.59 / 7.74 | 364.00 | 34.29 |
| long | 64 | 1346.8 ± 1.7 | 299.2 / 520.7 | 9.30 / 10.86 | 1382.50 | 36.97 |
| mixed | 64 | 1607.3 ± 2.5 | 173.7 / 295.2 | 8.48 / 9.33 | 875.00 | 35.00 |

## Measurement contract

Each workload has 16 requests with a common logical arrival before the first engine step. Short prompts are 192–319 tokens, long prompts 1280–1535, mixed alternates both. Each emits exactly 128 tokens with ignore_eos=True and temperature=0. Train articles are a convenience sample; exact IDs, article row boundaries, source hashes and offsets are frozen. No chat template, BOS/EOS insertion, HTTP or detokenization is included.

Each block configuration uses a fresh process. Each workload is warmed once, then separately probed, then timed three times; workload order is deterministically shuffled each repetition. Repetitions share one engine process per block size; SD describes these repetitions, not independent machine/process replicates. TTFT includes enqueue and batch queueing from the common burst start. TPOT=(last-token time−first-token time)/(128−1) per request, not a distribution of individual token gaps. Throughput=completed output tokens / wall time from first enqueue until all requests drain. Latency p95 is pooled over 48 requests per workload/block, with no statistical-significance claim.

The predictor uses 28 layers × 4 KV heads × 128 head dimension × K/V × 2 bytes = 57,344 bytes/token. Each request rounds up independently to blocks. Its individual maximum is prompt+output−1; the last emitted token never becomes KV. predictions.json reports static all-resident upper bounds, not a promise that requests reach those maxima simultaneously.

The separate allocator probe runs after schedule() has advanced the target token count and before GPU execution / finished-request freeing. It compares per-request native block-table counts and independent pool free-block counts against ceil(target length / block size), every step. Byte values are derived from these block counts and the BF16 geometry; they are not direct DRAM byte-traffic measurements. The reserved null block is excluded from request occupancy and usable capacity. Metadata, graph/workspace/weight memory and budget-rounding remainder are excluded. gpu.csv records whole-process GPU memory/utilization/power/clocks separately.

## Limits and next experiment

This ample-budget pilot validates the length/block accounting and finite-burst engine behavior. It does not establish sustainable online throughput, queue stability, capacity under pressure, or a globally optimal block size. Timing includes identical lightweight scalar sampling per engine step; detailed allocator probing is removed. One GPU, one fixed launch order and only three within-process repetitions leave clock/temperature/order effects unresolved. Nsight Compute hardware-counter permission is still unavailable.

Next: retain the frozen requests and backend, reduce KV budgets to expose admission/preemption differences, then add deterministic open-loop arrivals, longer measurement windows and randomized independent process repetitions. Capture profiler traces separately from latency runs.

Raw evidence: experiment.json, per-block settings.json / worker.log / gpu.csv / report.json, probe-*.json and timing-*.json. Plot: pilot.png / pilot.pdf; machine-readable summaries: summary.csv / summary.json.
