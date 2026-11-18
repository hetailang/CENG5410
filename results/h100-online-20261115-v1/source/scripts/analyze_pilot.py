#!/usr/bin/env python3
"""Summarize saved H100 pilot evidence; no GPU or model loading required."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from experiment_common import load_trace, write_json


def analyze(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    manifest, _ = load_trace(directory)
    config = manifest["config"]
    experiment = json.loads((directory / "experiment.json").read_text())
    if experiment["status"] != "passed":
        raise ValueError("Cannot summarize an incomplete experiment as passed")
    rows, reports, probes = [], [], {}
    for size in config["block_sizes"]:
        block_dir = directory / f"block-{size}"
        report = json.loads((block_dir / "report.json").read_text())
        if report["status"] != "passed" or report["trace_sha256"] != manifest["requests_sha256"]:
            raise ValueError("Failed report or different request trace")
        reports.append(report)
        for workload in config["workloads"]:
            runs = [json.loads((block_dir / f"timing-{i}-{workload}.json").read_text()) for i in range(config["repetitions"])]
            probe = json.loads((block_dir / f"probe-{workload}.json").read_text())
            probes[size, workload] = probe
            throughput = [r["output_tokens_per_s"] for r in runs]
            latency = [r for run in runs for r in run["requests"]]
            snapshots = probe["snapshots"]
            row = {"block_size": size, "workload": workload, "repetitions": len(runs),
                   "completed_requests": len(latency), "output_tokens_per_s_mean": float(np.mean(throughput)),
                   "output_tokens_per_s_std": float(np.std(throughput, ddof=1)),
                   "output_tokens_per_s_min": min(throughput), "output_tokens_per_s_max": max(throughput),
                   "ttft_ms_mean": float(np.mean([r["ttft_ms"] for r in latency])),
                   "ttft_ms_p95": float(np.percentile([r["ttft_ms"] for r in latency], 95)),
                   "tpot_ms_mean": float(np.mean([r["tpot_ms"] for r in latency])),
                   "tpot_ms_p95": float(np.percentile([r["tpot_ms"] for r in latency], 95)),
                   "e2e_ms_p95": float(np.percentile([r["e2e_ms"] for r in latency], 95)),
                   "preemptions": sum(r["preemptions"] for r in runs),
                   "unfinished": sum(r["unfinished"] for r in runs),
                   "peak_running_probe": max(s["running"] for s in snapshots),
                   "peak_waiting_probe": max(s["waiting"] for s in snapshots),
                   "peak_occupied_blocks_probe": max(s["observed_blocks"] for s in snapshots),
                   "peak_allocated_mib_probe": max(s["observed_allocated_bytes"] for s in snapshots) / 2**20,
                   "max_internal_waste_mib_probe": max(s["predicted"]["waste_bytes"] for s in snapshots) / 2**20,
                   "checked_steps": len(snapshots), "mismatched_steps": probe["mismatched_steps"]}
            rows.append(row)
    with (directory / "summary.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"trace_sha256": manifest["requests_sha256"], "gpu": experiment["gpu_before"],
               "rows": rows, "total_checked_steps": sum(r["checked_steps"] for r in rows),
               "total_mismatched_steps": sum(r["mismatched_steps"] for r in rows),
               "timed_requests": sum(r["completed_requests"] for r in rows),
               "preemptions": sum(r["preemptions"] for r in rows), "unfinished": sum(r["unfinished"] for r in rows)}
    write_json(directory / "summary.json", summary)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    colors = ["#3269ab", "#dc8b36", "#369c80"]
    positions = np.arange(len(config["workloads"]))
    for i, size in enumerate(config["block_sizes"]):
        group = [next(r for r in rows if r["block_size"] == size and r["workload"] == w) for w in config["workloads"]]
        axes[0].bar(positions + (i - 1) * .25, [r["output_tokens_per_s_mean"] for r in group], .24,
                    yerr=[r["output_tokens_per_s_std"] for r in group], capsize=3, label=f"B={size}", color=colors[i])
        axes[1].bar(positions + (i - 1) * .25, [r["max_internal_waste_mib_probe"] for r in group], .24, color=colors[i])
        snapshots = probes[size, "mixed"]["snapshots"]
        axes[2].plot([s["step"] for s in snapshots], [s["predicted"]["allocated_bytes"] / 2**20 for s in snapshots], color=colors[i], label=f"B={size} prediction")
        subset = snapshots[::8]
        axes[2].scatter([s["step"] for s in subset], [s["observed_allocated_bytes"] / 2**20 for s in subset], color=colors[i], s=16, marker="x")
    for ax in axes[:2]:
        ax.set_xticks(positions, config["workloads"])
    axes[0].set(title="Finite-burst output throughput", ylabel="Output tokens / second")
    axes[0].legend()
    axes[1].set(title="Maximum internal waste (probe)", ylabel="MiB")
    axes[2].set(title="Mixed: predicted lines / observed crosses", xlabel="Scheduler step", ylabel="Occupied KV payload (MiB)")
    axes[2].legend(fontsize=8)
    fig.savefig(directory / "pilot.png", dpi=180)
    fig.savefig(directory / "pilot.pdf")
    plt.close(fig)
    text = ["# H100 pilot: reproducible requests → KV prediction → measurement", "",
            f"Trace SHA-256: `{manifest['requests_sha256']}`", "",
            f"GPU: `{experiment['gpu_before']}`. Block launch order: {experiment['block_order']}.", "",
            "Qwen2.5-7B-Instruct, BF16 KV, FlashAttention 3, TP=1, CUDA graphs, 2 GiB explicit KV budget; synchronous vLLM 0.32.0+cu129 engine. Prefix caching, speculation, sliding windows and async scheduling are off.", "",
            f"{summary['timed_requests']} timed requests completed; {summary['preemptions']} preemptions; {summary['unfinished']} unfinished. {summary['total_checked_steps']} separately instrumented scheduler steps, {summary['total_mismatched_steps']} allocation mismatches.", "",
            "| Workload | Block | Output tok/s (mean ± SD) | TTFT mean / p95 (ms) | TPOT mean / p95 (ms) | Peak occupied MiB (probe) | Max waste MiB (probe) |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        text.append(f"| {r['workload']} | {r['block_size']} | {r['output_tokens_per_s_mean']:.1f} ± {r['output_tokens_per_s_std']:.1f} | {r['ttft_ms_mean']:.1f} / {r['ttft_ms_p95']:.1f} | {r['tpot_ms_mean']:.2f} / {r['tpot_ms_p95']:.2f} | {r['peak_allocated_mib_probe']:.2f} | {r['max_internal_waste_mib_probe']:.2f} |")
    text.extend(["", "## Measurement contract", "",
        "Each workload has 16 requests with a common logical arrival before the first engine step. Short prompts are 192–319 tokens, long prompts 1280–1535, mixed alternates both. Each emits exactly 128 tokens with ignore_eos=True and temperature=0. Train articles are a convenience sample; exact IDs, article row boundaries, source hashes and offsets are frozen. No chat template, BOS/EOS insertion, HTTP or detokenization is included.", "",
        "Each block configuration uses a fresh process. Each workload is warmed once, then separately probed, then timed three times; workload order is deterministically shuffled each repetition. Repetitions share one engine process per block size; SD describes these repetitions, not independent machine/process replicates. TTFT includes enqueue and batch queueing from the common burst start. TPOT=(last-token time−first-token time)/(128−1) per request, not a distribution of individual token gaps. Throughput=completed output tokens / wall time from first enqueue until all requests drain. Latency p95 is pooled over 48 requests per workload/block, with no statistical-significance claim.", "",
        "The predictor uses 28 layers × 4 KV heads × 128 head dimension × K/V × 2 bytes = 57,344 bytes/token. Each request rounds up independently to blocks. Its individual maximum is prompt+output−1; the last emitted token never becomes KV. predictions.json reports static all-resident upper bounds, not a promise that requests reach those maxima simultaneously.", "",
        "The separate allocator probe runs after schedule() has advanced the target token count and before GPU execution / finished-request freeing. It compares per-request native block-table counts and independent pool free-block counts against ceil(target length / block size), every step. Byte values are derived from these block counts and the BF16 geometry; they are not direct DRAM byte-traffic measurements. The reserved null block is excluded from request occupancy and usable capacity. Metadata, graph/workspace/weight memory and budget-rounding remainder are excluded. gpu.csv records whole-process GPU memory/utilization/power/clocks separately.", "",
        "## Limits and next experiment", "",
        "This ample-budget pilot validates the length/block accounting and finite-burst engine behavior. It does not establish sustainable online throughput, queue stability, capacity under pressure, or a globally optimal block size. Timing includes identical lightweight scalar sampling per engine step; detailed allocator probing is removed. One GPU, one fixed launch order and only three within-process repetitions leave clock/temperature/order effects unresolved. Nsight Compute hardware-counter permission is still unavailable.", "",
        "Next: retain the frozen requests and backend, reduce KV budgets to expose admission/preemption differences, then add deterministic open-loop arrivals, longer measurement windows and randomized independent process repetitions. Capture profiler traces separately from latency runs.", "",
        "Raw evidence: experiment.json, per-block settings.json / worker.log / gpu.csv / report.json, probe-*.json and timing-*.json. Plot: pilot.png / pilot.pdf; machine-readable summaries: summary.csv / summary.json."])
    (directory / "REPORT.md").write_text("\n".join(text) + "\n")
    print(f"Saved {directory / 'REPORT.md'}; {summary['total_checked_steps']} KV checks, {summary['timed_requests']} timed requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    analyze(parser.parse_args().directory)
