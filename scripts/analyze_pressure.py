#!/usr/bin/env python3
"""Aggregate independent-process KV budget experiments, with explicit partial status."""
import argparse
import csv
import json
from pathlib import Path
import statistics
from experiment_common import load_trace, write_json


def mean(values):
    return statistics.mean(values)


def percentile(values, q):
    import numpy as np
    return float(np.percentile(values, q))


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(directory, partial=False):
    inventory = json.loads((directory / "experiment.json").read_text())
    if not partial and inventory["status"] != "passed":
        raise ValueError("Incomplete experiment: use --partial for an explicitly interim report")
    manifest, requests = load_trace(directory)
    groups = {}
    process_rows = []
    seen = set()
    for entry in inventory["runs"]:
        if entry["status"] != "passed":
            continue
        if entry["run_id"] in seen:
            raise ValueError("Duplicate successful independent run")
        seen.add(entry["run_id"])
        path = directory / entry["path"]
        report = json.loads((path / "report.json").read_text())
        if report["status"] != "passed" or report["trace_sha256"] != manifest["requests_sha256"]:
            raise ValueError("Invalid worker report")
        w = entry["workload"]
        expected = {r["id"]: r for r in requests if r["workload"] == w}
        timings = []
        for repeat in range(entry["timing_repetitions"]):
            run = json.loads((path / f"timing-{repeat}-{w}.json").read_text())
            if {r["id"] for r in run["requests"]} != set(expected):
                raise ValueError("Timing run differs from frozen request set")
            if any(len(r["output_token_ids"]) != expected[r["id"]]["output_tokens"] for r in run["requests"]):
                raise ValueError("Incomplete output tokens")
            timings.append(run)
        probe = json.loads((path / f"probe-{w}.json").read_text())
        if probe["mismatched_steps"]:
            raise ValueError("Allocator prediction mismatch")
        counter = probe["work_accounting"]
        intrinsic = sum(r["prompt_tokens"] + r["output_tokens"] - 1 for r in expected.values())
        if counter["unique_token_positions"] != intrinsic or counter["scheduled_tokens"] != intrinsic + counter["recomputed_tokens"]:
            raise ValueError("Probe recomputation conservation failed")
        snapshots = probe["snapshots"]
        row = {"run_id": entry["run_id"], "workload": w, "regime": entry["regime"],
               "budget_mib": entry["budget_mib"], "block_size": entry["block_size"],
               "process_repeat": entry["process_repeat"], "process_id": report["process_id"],
               "timing_bursts": len(timings), "completed_requests": sum(len(t["requests"]) for t in timings),
               "output_tokens_per_s_mean": mean([r["output_tokens_per_s"] for r in timings]),
               "preemptions_per_burst": mean([r["preemptions"] for r in timings]),
               "recomputed_tokens_per_burst": mean([r["recomputed_tokens"] for r in timings]),
               "mean_running": mean([r["mean_running_step_weighted"] for r in timings]),
               "mean_waiting": mean([r["mean_waiting_step_weighted"] for r in timings]),
               "probe_steps": len(snapshots), "probe_recomputed_tokens": counter["recomputed_tokens"],
               "peak_occupied_blocks_probe": max(s["observed_blocks"] for s in snapshots),
               "peak_kv_mib_probe": max(s["observed_allocated_bytes"] for s in snapshots) / 2**20,
               "max_waste_mib_probe": max(s["predicted"]["waste_bytes"] for s in snapshots) / 2**20,
               "pool_usable_blocks": report["usable_blocks"], "unfinished": sum(r["unfinished"] for r in timings),
               "max_pool_occupancy_fraction_probe": max(s["observed_blocks"] for s in snapshots) / report["usable_blocks"],
               "wall_seconds_including_startup": entry["wall_seconds_including_startup"]}
        process_rows.append(row)
        groups.setdefault((w, entry["regime"], entry["block_size"]), []).append((row, timings))
    rows = []
    for (w, regime, block), instances in sorted(groups.items()):
        processes = [p for p, _ in instances]
        latencies = [r for _, runs in instances for run in runs for r in run["requests"]]
        rates = [p["output_tokens_per_s_mean"] for p in processes]
        row = {"workload": w, "regime": regime, "budget_mib": processes[0]["budget_mib"],
               "block_size": block, "independent_processes": len(processes),
               "completed_requests": len(latencies), "output_tokens_per_s_mean": mean(rates),
               "output_tokens_per_s_process_sd": statistics.stdev(rates) if len(rates) > 1 else None,
               "ttft_ms_mean": mean([r["ttft_ms"] for r in latencies]),
               "ttft_ms_p95": percentile([r["ttft_ms"] for r in latencies], 95),
               "tpot_ms_mean": mean([r["tpot_ms"] for r in latencies]),
               "tpot_ms_p95": percentile([r["tpot_ms"] for r in latencies], 95),
               "e2e_ms_p95": percentile([r["e2e_ms"] for r in latencies], 95),
               "initial_queue_ms_mean": mean([r["initial_queue_ms"] for r in latencies])}
        for field in ["preemptions_per_burst", "recomputed_tokens_per_burst", "mean_running", "mean_waiting",
                      "peak_kv_mib_probe", "max_waste_mib_probe", "max_pool_occupancy_fraction_probe"]:
            row[field] = mean([p[field] for p in processes])
        rows.append(row)
    suffix = "-partial" if partial else ""
    summary = {"status": "partial" if partial else "passed", "trace_sha256": manifest["requests_sha256"],
               "dataset_split": manifest["split"],
               "planned_processes": len(inventory["plan"]), "completed_processes": len(process_rows),
               "completed_conditions": len(rows), "timed_requests": sum(r["completed_requests"] for r in process_rows),
               "checked_steps": sum(r["probe_steps"] for r in process_rows), "mismatched_steps": 0,
               "failed_attempts": sum(r["status"] == "failed" for r in inventory["runs"]),
               "unfinished_successful_runs": sum(r["unfinished"] for r in process_rows),
               "sd_definition": "Sample SD across independent process means; each process mean averages its three timed bursts.", "rows": rows}
    if not partial and len(process_rows) != len(inventory["plan"]):
        raise ValueError("Missing planned process results")
    write_json(directory / f"summary{suffix}.json", summary)
    save_csv(directory / f"summary{suffix}.csv", rows)
    save_csv(directory / f"processes{suffix}.csv", process_rows)
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    colors = {16: "#3269ab", 32: "#dc8b36", 64: "#369c80"}
    for i, workload in enumerate(["short", "mixed", "long"]):
        for block, color in colors.items():
            data = sorted([r for r in rows if r["workload"] == workload and r["block_size"] == block], key=lambda r: r["budget_mib"])
            if not data:
                continue
            budgets = [r["budget_mib"] for r in data]
            axes[i, 0].errorbar(budgets, [r["output_tokens_per_s_mean"] for r in data],
                 yerr=[r["output_tokens_per_s_process_sd"] or 0 for r in data], marker="o", color=color, capsize=3, label=f"B={block}")
            axes[i, 1].plot(budgets, [r["preemptions_per_burst"] for r in data], "o-", color=color)
            axes[i, 2].plot(budgets, [r["ttft_ms_p95"] for r in data], "o-", color=color)
        for j, label in enumerate(["Output tokens / s", "Preemptions / burst", "TTFT p95 (ms)"]):
            axes[i, j].set(title=f"{workload}: {label}", xlabel="KV budget (MiB)")
            axes[i, j].grid(alpha=.2)
        axes[i, 0].legend()
    fig.savefig(directory / f"pressure{suffix}.png", dpi=180)
    fig.savefig(directory / f"pressure{suffix}.pdf")
    plt.close(fig)
    trace_scope = ("This phase reuses the pilot train trace for mechanism diagnosis and budget selection. Held-out trace validation remains a separate experiment."
                   if manifest["split"] == "train" else
                   f"This phase uses a frozen {manifest['split']} trace. Budgets retain their train-derived labels; a budget labelled critical need not be critical for a new trace. This single trace does not establish generalization across the dataset.")
    lines = ["# KV budget pressure experiment", "", f"Status: **{summary['status']}**. Completed processes: {len(process_rows)}/{len(inventory['plan'])}. Dataset split: **{manifest['split']}**.", "",
        f"{summary['timed_requests']} timed requests; {summary['checked_steps']} allocator steps checked; zero allocation mismatches in successful runs; failed attempts: {summary['failed_attempts']}.", "",
        f"Frozen trace SHA-256: `{manifest['requests_sha256']}`. GPU: `{inventory['gpu_before']}`.", "",
        "| Workload | Budget MiB | B | Processes | Output tok/s ± process SD | Preemptions / burst | Recomputed tokens / burst | Mean running / waiting | TTFT p95 ms | TPOT p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        sd = f"{r['output_tokens_per_s_process_sd']:.1f}" if r["output_tokens_per_s_process_sd"] is not None else "n/a"
        lines.append(f"| {r['workload']} | {r['budget_mib']} | {r['block_size']} | {r['independent_processes']} | {r['output_tokens_per_s_mean']:.1f} ± {sd} | {r['preemptions_per_burst']:.2f} | {r['recomputed_tokens_per_burst']:.1f} | {r['mean_running']:.2f} / {r['mean_waiting']:.2f} | {r['ttft_ms_p95']:.1f} | {r['tpot_ms_p95']:.2f} |")
    lines += ["", "## Method and interpretation", "",
        "Each condition uses an actual fixed KV allocation, BF16 Qwen2.5-7B-Instruct, FA3, CUDA graphs, synchronous in-process vLLM, max_num_seqs=16, max_model_len=2048, max_num_batched_tokens=2048, no prefix caching or speculation. Frozen requests are unchanged; run configuration is separate. Startup and complete warmup/probe bursts are excluded from timing. A process then runs three timed bursts. Full mode uses three independent process launches per condition; initial critical diagnostics precede the other conditions, with seeded randomized order within the phases. No concurrent GPU model workers run.", "",
        "Timing instrumentation captures only scalar schedule state and token counts. Recomputed tokens = total scheduled positions − sum(prompt+output−1), valid for this no-cache/no-speculation configuration after all requests complete. A separate detailed probe independently counts replayed position intervals after preemption, including chunked replay. Native block tables and pool counts are checked against the allocation formula at every probe step. Mean running/waiting counts are weighted by engine-step wall duration using the post-schedule/pre-execution state; initial queue time is vLLM first-scheduled minus queued time. Neither is a sustainable online queue-growth metric.", "",
        "Throughput is finite-burst output tokens divided by elapsed wall time, including enqueue and drain. TTFT is from common logical burst arrival; TPOT is per-request (last−first token)/(output−1), including any mid-generation stalls. Latency p95 pools requests across successful repetitions; throughput SD uses independent process means, not all within-process bursts as independent observations. Prediction rows are static upper bounds and do not predict throughput or guarantee a particular number of preemptions.", "",
        f"No HTTP or detokenization is included. {trace_scope} Continuous open-loop arrivals and kernel profiling remain separate experiments. A scratch copy of the identical runtime/model may accelerate startup; its model checksums and package inventory are recorded. Absolute throughput should be compared within this matrix, since timing instrumentation was expanded relative to the earlier ample-budget pilot. Separate experiment directories may also use different physical GPUs; consult their UUIDs before making comparisons.", "",
        "Raw evidence: experiment.json, predictions.json, source/, and runs/<condition>/attempt-*/ containing run_config.json, settings.json, report.json, worker.log, gpu.csv, probe-*.json and timing-*.json. Partial outputs are explicitly suffixed -partial; failed attempts are retained and excluded from successful-run means."]
    (directory / f"REPORT{suffix}.md").write_text("\n".join(lines) + "\n")
    print(f"{summary['status']}: {len(process_rows)} processes, {len(rows)} conditions, {summary['timed_requests']} timed requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    analyze(args.directory, args.partial)
