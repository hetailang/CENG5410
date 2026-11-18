#!/usr/bin/env python3
"""Sweep actual KV budgets in fresh GPU processes, keeping the request file immutable."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import sys
import time

from experiment_common import ROOT, allocation, asset_record, final_kv_length, json_bytes, kv_geometry, load_trace, sha256, write_json
from run_h100_pilot import gpu_snapshot, stop_process


def make_plan(config, phase="full"):
    if phase not in {"critical", "full"} or config["process_repetitions"] < 3 or config["timing_repetitions"] < 1:
        raise ValueError("Expected critical/full phase and at least three independent repetitions")
    conditions = []
    for workload, budgets in config["budgets_mib"].items():
        if set(budgets) != {"tight", "critical", "ample"} or not 0 < budgets["tight"] < budgets["critical"] < budgets["ample"]:
            raise ValueError("Each workload needs ordered positive tight/critical/ample budgets")
        for regime, mib in budgets.items():
            for block in config["block_sizes"]:
                if block not in {16, 32, 64}:
                    raise ValueError("Unverified block size")
                conditions.append({"workload": workload, "regime": regime, "block_size": block,
                                   "kv_cache_memory_bytes": mib * 2**20, "budget_mib": mib})
    rng = random.Random(config["seed"])
    first = [c for c in conditions if c["regime"] == "critical"]
    rng.shuffle(first)
    phases = [(0, first)]
    if phase == "full":
        remaining = [c for c in conditions if c["regime"] != "critical"]
        rng.shuffle(remaining)
        phases.append((0, remaining))
        for repeat in range(1, config["process_repetitions"]):
            order = list(conditions)
            rng.shuffle(order)
            phases.append((repeat, order))
    return [c | {"process_repeat": repeat, "timing_repetitions": config["timing_repetitions"],
                 "run_id": f"r{repeat}-{c['workload']}-{c['regime']}-b{c['block_size']}"}
            for repeat, conditions in phases for c in conditions]


def budget_predictions(manifest, requests, plan):
    record = asset_record("model")
    geometry = kv_geometry(json.loads((Path(record["snapshot_path"]) / "config.json").read_text()), manifest["config"]["dtype"])
    predictions = []
    seen = set()
    for run in plan:
        key = (run["workload"], run["regime"], run["block_size"])
        if key in seen:
            continue
        seen.add(key)
        group = [r for r in requests if r["workload"] == run["workload"]]
        if not group:
            raise ValueError(f"Workload absent from trace: {run['workload']}")
        length = [final_kv_length(r["prompt_tokens"], r["output_tokens"]) for r in group]
        block_bytes = run["block_size"] * geometry["bytes_per_token"]
        pool_blocks = run["kv_cache_memory_bytes"] // block_bytes
        demand = allocation(length, run["block_size"], geometry["bytes_per_token"])
        predictions.append({**{k: run[k] for k in ["workload", "regime", "block_size", "budget_mib"]},
                            "pool_blocks": pool_blocks, "usable_blocks": pool_blocks - 1,
                            "budget_rounding_bytes": run["kv_cache_memory_bytes"] % block_bytes,
                            "all_resident_final_upper_bound": demand,
                            "upper_bound_fits": demand["blocks"] <= pool_blocks - 1})
    return {"trace_sha256": manifest["requests_sha256"], "geometry": geometry, "rows": predictions,
            "scope": "Static all-resident maximum-length bound; actual admission/preemption measured separately."}


def run(args):
    config = json.loads(args.config.read_text())
    manifest, requests = load_trace(args.trace_dir)
    plan = make_plan(config, args.phase)
    predictions = budget_predictions(manifest, requests, plan)
    if args.dry_run:
        print(json.dumps({"process_runs": len(plan), "planned_timed_requests": sum(
            sum(r["workload"] == p["workload"] for r in requests) * p["timing_repetitions"] for p in plan),
            "plan": plan, "predictions": predictions}, indent=2))
        return
    stage = json.loads(args.stage_manifest.read_text()) if args.stage_manifest else None
    worker_python = stage["worker_python"] if stage else sys.executable
    code_hashes = {str(p.relative_to(ROOT)): sha256(p.read_bytes()) for p in sorted((ROOT / "scripts").glob("*.py"))}
    fingerprint = sha256(json_bytes({"config": config, "phase": args.phase, "trace": manifest["requests_sha256"], "sources": code_hashes, "stage": stage}))
    output = args.output_dir.resolve()
    if args.resume:
        inventory = json.loads((output / "experiment.json").read_text())
        if inventory["fingerprint"] != fingerprint:
            raise ValueError("Resume requires the same config, trace, runtime stage and source files")
    else:
        output.mkdir(parents=True, exist_ok=False)
        for name in ["manifest.json", "requests.jsonl"]:
            (output / name).write_bytes((args.trace_dir / name).read_bytes())
        inventory = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                     "fingerprint": fingerprint, "source_sha256": code_hashes,
                     "trace_sha256": manifest["requests_sha256"], "phase": args.phase, "sweep_config": config,
                     "runtime_stage": stage, "plan": plan, "runs": [], "status": "running"}
        for name in list(code_hashes) + ["configs/hf_assets.json", "requirements-gpu.lock.txt", ".python-version"]:
            target = output / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes())
        (output / "source/sweep_config.json").write_bytes(args.config.read_bytes())
        write_json(output / "source/workload_config.json", manifest["config"])
        write_json(output / "predictions.json", predictions)
    gpu = gpu_snapshot()
    if len(gpu.splitlines()) != 1 or "H100" not in gpu or int(gpu.split(",")[-2]) > 128:
        raise RuntimeError(f"Expected idle single H100: {gpu}")
    if inventory.get("gpu_before") and inventory["gpu_before"].split(",")[1] != gpu.split(",")[1]:
        raise ValueError("GPU UUID changed on resume")
    inventory.setdefault("gpu_before", gpu)
    inventory["status"] = "running"
    write_json(output / "experiment.json", inventory)
    succeeded = {r["run_id"] for r in inventory["runs"] if r["status"] == "passed"}
    for number, item in enumerate(plan, 1):
        if item["run_id"] in succeeded:
            continue
        trial = output / "runs" / item["run_id"]
        trial.mkdir(parents=True, exist_ok=True)
        attempt = trial / f"attempt-{len(list(trial.glob('attempt-*'))) + 1}"
        attempt.mkdir()
        run_config = item | {"trace_sha256": manifest["requests_sha256"],
                             "stage_manifest": str(args.stage_manifest.resolve()) if args.stage_manifest else None}
        write_json(attempt / "run_config.json", run_config)
        command = [worker_python, str(ROOT / "scripts/run_h100_pilot.py"), "--worker", "--block-size", str(item["block_size"]),
                   "--trace-dir", str(output), "--output-dir", str(attempt), "--run-config", str(attempt / "run_config.json")]
        record = item | {"path": str(attempt.relative_to(output)), "command": command,
                         "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat()}
        inventory["runs"].append(record)
        write_json(output / "experiment.json", inventory)
        print(f"[{number}/{len(plan)}] START {item['run_id']} budget={item['budget_mib']} MiB", flush=True)
        process = telemetry = None
        start = time.monotonic()
        try:
            with (attempt / "worker.log").open("w") as log, (attempt / "gpu.csv").open("w") as gpu_log:
                telemetry = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,uuid,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem",
                    "--format=csv", "--loop-ms=1000"], stdout=gpu_log, stderr=subprocess.STDOUT, start_new_session=True)
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
                code = process.wait(timeout=config["worker_timeout_s"])
            report_path = attempt / "report.json"
            report = json.loads(report_path.read_text()) if report_path.exists() else {}
            log_text = (attempt / "worker.log").read_text(errors="replace")
            verified = "Using FlashAttention version 3" in log_text and "Graph capturing finished" in log_text
            if code != 0 or report.get("status") != "passed" or not verified:
                raise RuntimeError(f"Worker failed (exit={code}); inspect {attempt / 'worker.log'}")
            if report["trace_sha256"] != manifest["requests_sha256"] or report["gpu"].split(",")[1] != inventory["gpu_before"].split(",")[1]:
                raise RuntimeError("Worker trace or GPU UUID mismatch")
            record.update({"status": "passed", "returncode": code, "backend_and_graphs_verified": verified})
            metrics = report["timing_runs"]
            print(f"[{number}/{len(plan)}] PASS {item['run_id']}: tok/s={sum(r['output_tokens_per_s'] for r in metrics)/len(metrics):.1f}, preemptions={[r['preemptions'] for r in metrics]}, recomputed={[r['recomputed_tokens'] for r in metrics]}", flush=True)
        except BaseException as exc:
            record.update({"status": "failed", "error": repr(exc)})
            inventory["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            raise
        finally:
            stop_process(process)
            stop_process(telemetry)
            record["wall_seconds_including_startup"] = time.monotonic() - start
            inventory["gpu_after_last_run"] = gpu_snapshot()
            write_json(output / "experiment.json", inventory)
        if int(inventory["gpu_after_last_run"].split(",")[-2]) > 128:
            raise RuntimeError("GPU memory not released after worker exit")
        if number == 9:
            print("CRITICAL DIAGNOSTIC COMPLETE: all 9 configurations passed; continuing planned matrix.", flush=True)
    inventory["status"] = "passed"
    inventory["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "experiment.json", inventory)
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_pressure.py"), str(output)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pressure_sweep.json")
    parser.add_argument("--trace-dir", type=Path, default=ROOT / "results/workloads/pilot-v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / datetime.now(timezone.utc).strftime("h100-pressure-%Y%m%dT%H%M%SZ"))
    parser.add_argument("--stage-manifest", type=Path)
    parser.add_argument("--phase", choices=["critical", "full"], default="full")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    run(parser.parse_args())
