#!/usr/bin/env python3
"""Audit online traces and summarize independent process measurements."""
import argparse
import csv
import json
from pathlib import Path
import statistics

from experiment_common import json_bytes, load_trace, sha256, write_json
from online_metrics import arrivals, summarize
from run_online import plan_runs


def save_csv(path, rows):
    if rows:
        with path.open("w") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def window_state(samples, start, end, block_bytes):
    weighted = [(max(0, min(s["time_s"], end) - max(s["step_start_s"], start)), s) for s in samples]
    duration = sum(w for w, s in weighted)
    if duration <= 0:
        raise ValueError("No engine steps in measurement window")
    if duration > end - start + 1e-8:
        raise ValueError("Overlapping engine steps")
    result = {"window_step_time_fraction": duration / (end - start)}
    for field in ["running", "waiting", "occupied_blocks_before_step"]:
        result[f"window_mean_{field}_during_steps"] = sum(w * s[field] for w, s in weighted) / duration
    result["window_mean_kv_mib_during_steps"] = result["window_mean_occupied_blocks_before_step_during_steps"] * block_bytes / 2**20
    return result


def analyze(directory, partial=False):
    inventory = json.loads((directory / "experiment.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    rates = json.loads((directory / "rates.json").read_text())["rates_rps"]
    manifest, sources = load_trace(directory)
    source_by_id = {r["id"]: r for r in sources}
    assert partial or inventory["status"] == "passed", "Use --partial for an incomplete matrix"
    assert inventory["plan"] == plan_runs(config, "online")
    for name, digest in inventory["source_sha256"].items():
        assert sha256((directory / "source" / name).read_bytes()) == digest, name
    events_by_key = {}
    for wi, workload in enumerate(config["budgets_mib"]):
        for load in ["low", "high"]:
            file = directory / "arrivals" / f"{workload}-{load}.json"
            assert sha256(file.read_bytes()) == inventory["arrival_sha256"][file.name]
            events = json.loads(file.read_text())
            assert events == arrivals([r for r in sources if r["workload"] == workload], rates[workload][load],
                                      config["arrival_duration_s"], config["arrival_seed"] + wi * 100)
            events_by_key[workload, load] = events
    process_rows, grouped, raw_groups, seen, pids = [], {}, {}, set(), set()
    total_requests, total_tokens, total_steps, all_versions = 0, 0, 0, None
    checked_reports = []
    for entry in inventory["runs"]:
        if entry["status"] != "passed":
            continue
        assert entry["run_id"] not in seen
        seen.add(entry["run_id"])
        assert any(all(entry[k] == item[k] for k in item) for item in inventory["plan"])
        path = directory / entry["path"]
        report = json.loads((path / "report.json").read_text())
        assert report["status"] == "passed" and report["trace_sha256"] == manifest["requests_sha256"]
        assert report["process_id"] not in pids
        pids.add(report["process_id"])
        assert report["gpu"].split(",")[1] == inventory["gpu_before"].split(",")[1]
        if all_versions is None:
            all_versions = report["versions"]
        assert report["versions"] == all_versions
        settings = report["settings"]
        for k in ["dtype", "max_model_len", "max_num_seqs", "max_num_batched_tokens", "async_scheduling", "enable_prefix_caching", "enable_chunked_prefill", "enforce_eager"]:
            assert settings[k] == manifest["config"][k]
        assert settings["block_size"] == entry["block_size"] and settings["kv_cache_memory_bytes"] == entry["budget_mib"] * 2**20
        assert settings["attention_backend"] == "FLASH_ATTN" and settings["attention_config"]["flash_attn_version"] == 3
        expected_blocks = entry["budget_mib"] * 2**20 // (entry["block_size"] * report["geometry"]["bytes_per_token"])
        assert report["pool_blocks"] == expected_blocks and report["usable_blocks"] == expected_blocks - 1
        assert report["free_blocks_after_runs"] == expected_blocks - 1
        for load in entry["load_order"]:
            raw = json.loads((path / f"online-{load}.json").read_text())
            events = events_by_key[entry["workload"], load]
            assert raw["arrival_sha256"] == inventory["arrival_sha256"][f"{entry['workload']}-{load}.json"]
            rows, steps, metrics = raw["requests"], raw["step_samples"], raw["metrics"]
            assert [{k: r[k] for k in ["id", "source_id", "arrival_s"]} for r in rows] == events
            for row in rows:
                request = source_by_id[row["source_id"]]
                assert row["admitted_s"] >= row["arrival_s"]
                assert row["finish_reason"] == "length" and row.get("failure") is None
                assert len(row["output_token_ids"]) == len(row["token_times_s"]) == request["output_tokens"]
                assert sha256(json_bytes(row["output_token_ids"])) == row["output_ids_sha256"]
                assert row["token_times_s"] == sorted(row["token_times_s"])
                assert row["admitted_s"] <= row["token_times_s"][0] <= row["finished_s"]
                assert row["token_times_s"][-1] == row["finished_s"]
            assert sum(s["scheduled_tokens"] for s in steps) == raw["scheduled_tokens"]
            intrinsic = sum(source_by_id[r["source_id"]]["prompt_tokens"] + source_by_id[r["source_id"]]["output_tokens"] - 1 for r in rows)
            assert raw["intrinsic_tokens"] == intrinsic and raw["scheduled_tokens"] - intrinsic == raw["recomputed_tokens"] >= 0
            assert sum(s["preemptions"] for s in steps) == sum(r["preemptions"] for r in rows) == metrics["preemptions"]
            assert all(0 <= s["occupied_blocks_before_step"] <= expected_blocks - 1 and 0 <= s["running"] <= settings["max_num_seqs"] for s in steps)
            start, end = config["measurement_start_s"], config["arrival_duration_s"]
            # Direct independent conservation checks before recalculating all summary fields.
            count_tokens = sum(sum(start <= t < end for t in r["token_times_s"]) for r in rows)
            assert metrics["window_output_tokens"] == count_tokens
            assert metrics["window_output_tokens_per_s"] == count_tokens / (end - start)
            assert metrics["unfinished_at_arrival_stop"] == sum(r["finished_s"] > end for r in rows)
            assert metrics["unfinished_after_drain"] == metrics["failures"] == 0
            arrivals_between = sum(start < r["arrival_s"] <= end for r in rows)
            completions_between = sum(start < r["finished_s"] <= end for r in rows)
            assert metrics["backlog_end"] - metrics["backlog_start"] == arrivals_between - completions_between
            assert metrics == summarize(rows, steps, start, end, metrics["elapsed_including_drain_s"])
            report_metrics = next(m for m in report["timing_runs"] if m["load"] == load)
            assert all(report_metrics[k] == v for k, v in metrics.items())
            row = {k: entry[k] for k in ["run_id", "workload", "regime", "budget_mib", "block_size", "process_repeat"]}
            row.update(load=load, offered_rps=rates[entry["workload"]][load], process_id=report["process_id"], recomputed_tokens=raw["recomputed_tokens"])
            row.update({k: v for k, v in metrics.items() if k != "backlog_grid"})
            row.update(window_state(steps, start, end, entry["block_size"] * report["geometry"]["bytes_per_token"]))
            process_rows.append(row)
            key = (entry["workload"], entry["regime"], load, entry["block_size"])
            grouped.setdefault(key, []).append(row)
            raw_groups.setdefault(key, []).append(metrics["backlog_grid"])
            total_requests += len(rows)
            total_tokens += sum(len(r["output_token_ids"]) for r in rows)
            total_steps += len(steps)
        checked_reports.append(entry["run_id"])
    if not partial:
        assert seen == {r["run_id"] for r in inventory["plan"]}
        assert all(len(values) == config["process_repetitions"] for values in grouped.values())
    summary_rows = []
    fields = ["window_output_tokens_per_s", "window_completed_rps", "offered_rps_in_window", "backlog_slope_rps",
              "backlog_start", "backlog_end", "ttft_mean_ms", "ttft_p95_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p95_ms",
              "itl_p95_ms", "itl_p99_ms", "preemptions", "window_preemptions", "recomputed_tokens", "drain_s",
              "peak_running", "peak_waiting", "admission_lateness_p95_ms", "admission_lateness_max_ms",
              "window_mean_running_during_steps", "window_mean_waiting_during_steps", "window_mean_kv_mib_during_steps", "window_step_time_fraction"]
    for (w, regime, load, block), values in sorted(grouped.items()):
        result = dict(workload=w, regime=regime, load=load, block_size=block, budget_mib=values[0]["budget_mib"],
                      offered_rps=rates[w][load], independent_processes=len(values))
        for field in fields:
            numbers = [v[field] for v in values]
            result[field + "_mean"] = statistics.mean(numbers)
            result[field + "_sd"] = statistics.stdev(numbers) if len(numbers) > 1 else None
        summary_rows.append(result)
    suffix = "-partial" if partial else ""
    summary = dict(status="partial" if partial else "passed", completed_processes=len(seen), planned_processes=len(inventory["plan"]),
                   completed_windows=len(process_rows), conditions=len(summary_rows), timed_requests=total_requests,
                   output_tokens=total_tokens, scheduler_steps=total_steps, failures=0, unfinished_after_drain=0,
                   failed_attempts=sum(r["status"] == "failed" for r in inventory["runs"]),
                   sd_definition="Sample SD of three independent processes per condition. Latency summaries are means/SDs of per-process arrival-cohort quantiles.", rows=summary_rows)
    write_json(directory / f"summary{suffix}.json", summary)
    write_json(directory / f"verification{suffix}.json", {k: v for k, v in summary.items() if k != "rows"} |
               dict(checked_reports=checked_reports, versions=all_versions, gpu=inventory["gpu_before"], trace_sha256=manifest["requests_sha256"]))
    save_csv(directory / f"summary{suffix}.csv", summary_rows)
    save_csv(directory / f"processes{suffix}.csv", process_rows)
    lines = ["# Open-loop H100 results", "", f"Status: {summary['status']}. {len(seen)}/{len(inventory['plan'])} independent processes, {len(process_rows)} windows, {total_requests} requests.", "",
             "Throughput: emitted tokens in [10,40) seconds / 30 seconds; drain excluded. Latencies: arrivals in [10,40), including subsequent drain. Mean ± sample SD across independent processes.", "",
             "| Profile | Budget | Load | Block | Output tok/s | Backlog slope req/s | Backlog at 40s | TTFT p95 ms |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in summary_rows:
        lines.append(f"| {row['workload']} | {row['regime']} | {row['load']} | {row['block_size']} | {row['window_output_tokens_per_s_mean']:.1f} ± {row['window_output_tokens_per_s_sd'] or 0:.1f} | {row['backlog_slope_rps_mean']:.2f} | {row['backlog_end_mean']:.1f} | {row['ttft_p95_ms_mean']:.1f} |")
    lines += ["", "Synchronous engine; admissions quantized to step boundaries, measured lateness included in TTFT. Finite 30-second observation windows do not prove long-term stationarity. No HTTP or detokenization. Prompt content is replayed from 16 frozen validation requests per profile. HBM traffic is not measured here.", ""]
    (directory / f"REPORT{suffix}.md").write_text("\n".join(lines))
    if summary_rows:
        plot(directory, summary_rows, raw_groups, suffix)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


def plot(directory, rows, raw_groups, suffix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    profiles = [w for w in ["short", "mixed", "long"] if any(r["workload"] == w for r in rows)]
    regimes = [r for r in ["tight", "ample", "ample_bound"] if any(x["regime"] == r for x in rows)]
    colors = {"tight": "#d95f02", "ample": "#1b7c93", "ample_bound": "#7570b3"}
    fig, axes = plt.subplots(len(profiles), 3, figsize=(13, 3.4*len(profiles)), squeeze=False, constrained_layout=True)
    for i, w in enumerate(profiles):
        for j, (field, label) in enumerate([("window_output_tokens_per_s", "Output tokens/s"), ("backlog_slope_rps", "Backlog growth (requests/s)"), ("ttft_p95_ms", "Arrival-cohort TTFT p95 (ms)")]):
            ax = axes[i, j]
            for regime in regimes:
                color = colors[regime]
                for load, style in [("low", "--"), ("high", "-")]:
                    group = sorted([r for r in rows if (r["workload"], r["regime"], r["load"]) == (w, regime, load)], key=lambda r: r["block_size"])
                    if group:
                        ax.errorbar([r["block_size"] for r in group], [r[field+"_mean"] for r in group],
                                    yerr=[r[field+"_sd"] or 0 for r in group], marker="o", linestyle=style, color=color,
                                    capsize=3, label=f"{regime}, {load}")
            ax.set(title=w.capitalize(), xlabel="Block size (tokens)", ylabel=label, xticks=[16, 32, 64])
            if field == "ttft_p95_ms":
                ax.set_yscale("log")
            ax.grid(alpha=.2)
            if i == j == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Frozen Poisson arrivals: process mean ± SD; 30-second measurement windows")
    for ext in ["png", "pdf"]:
        fig.savefig(directory / f"online{suffix}.{ext}", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(len(profiles), len(regimes), figsize=(5.5*len(regimes), 3.2*len(profiles)), squeeze=False, constrained_layout=True)
    for i, w in enumerate(profiles):
        for j, regime in enumerate(regimes):
            ax = axes[i, j]
            for b, color in [(16, "#1b7c93"), (32, "#d95f02"), (64, "#7570b3")]:
                grids = raw_groups.get((w, regime, "high", b), [])
                if grids:
                    x = [p["time_s"] for p in grids[0]]
                    y = np.asarray([[p["outstanding"] for p in g] for g in grids])
                    avg = y.mean(axis=0)
                    sd = y.std(axis=0, ddof=1) if len(y) > 1 else np.zeros_like(avg)
                    ax.plot(x, avg, color=color, label=f"Block {b}")
                    ax.fill_between(x, avg-sd, avg+sd, color=color, alpha=.15)
            ax.set(title=f"{w.capitalize()}, {regime}, high load", xlabel="Seconds after arrival start", ylabel="Outstanding requests")
            ax.grid(alpha=.2)
            if i == j == 0:
                ax.legend()
    title = "Logical backlog includes arrivals awaiting admission; mean ± process SD"
    if len(regimes) == 1:
        title = "Backlog includes arrivals awaiting admission\nMean ± process SD"
    fig.suptitle(title)
    for ext in ["png", "pdf"]:
        fig.savefig(directory / f"queue{suffix}.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    analyze(args.directory, args.partial)
