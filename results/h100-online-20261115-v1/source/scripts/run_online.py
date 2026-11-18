#!/usr/bin/env python3
"""Calibrate and run frozen open-loop arrival experiments on a single H100."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

from experiment_common import ROOT, asset_record, json_bytes, kv_geometry, load_trace, sha256, write_json
from online_metrics import arrivals, summarize
from pressure_metrics import ScheduleCounters
from run_h100_pilot import burst, configure_environment, gpu_snapshot, stop_process


def build_engine(manifest, run, stage_path, output):
    environment = configure_environment()
    import torch
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine
    if importlib.metadata.version("vllm") != "0.32.0+cu129":
        raise RuntimeError("Instrumentation requires pinned vLLM")
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected one H100")
    model, config = asset_record("model"), manifest["config"]
    if model["revision"] != manifest["model"]["revision"]:
        raise ValueError("Model revision mismatch")
    stage = json.loads(Path(stage_path).read_text()) if stage_path else None
    if stage and (stage["model_revision"] != model["revision"] or stage["lock_sha256"] != sha256((ROOT / "requirements-gpu.lock.txt").read_bytes())):
        raise ValueError("Staged runtime mismatch")
    settings = {k: config[k] for k in ["dtype", "max_model_len", "max_num_seqs", "max_num_batched_tokens",
               "async_scheduling", "enable_prefix_caching", "enable_chunked_prefill", "enforce_eager"]}
    settings.update(model=stage["model_snapshot"] if stage else model["snapshot_path"],
                    tensor_parallel_size=1, seed=config["seed"], block_size=run["block_size"],
                    kv_cache_memory_bytes=run["budget_mib"] * 2**20,
                    attention_backend=config["attention_backend"],
                    attention_config={"flash_attn_version": config["flash_attn_version"]}, disable_log_stats=False)
    write_json(output / "settings.json", settings)
    engine = LLMEngine.from_engine_args(EngineArgs(**settings))
    scheduler = engine.engine_core.engine_core.scheduler
    geometry = kv_geometry(json.loads((Path(model["snapshot_path"]) / "config.json").read_text()), config["dtype"])
    pool = scheduler.kv_cache_manager.block_pool
    expected = settings["kv_cache_memory_bytes"] // (run["block_size"] * geometry["bytes_per_token"])
    if pool.num_gpu_blocks != expected or pool.get_num_free_blocks() != expected - 1:
        engine.engine_core.shutdown()
        raise RuntimeError("Unexpected KV pool geometry")
    metadata = {"settings": settings, "environment": environment, "geometry": geometry,
                "pool_blocks": expected, "usable_blocks": expected - 1, "gpu": gpu_snapshot(),
                "process_id": os.getpid(), "worker_python": sys.executable,
                "versions": {p: importlib.metadata.version(p) for p in ["torch", "vllm", "transformers", "triton"]},
                "resolved_cache_config": repr(engine.vllm_config.cache_config),
                "resolved_scheduler_config": repr(engine.vllm_config.scheduler_config),
                "resolved_attention_config": repr(engine.vllm_config.attention_config)}
    return engine, scheduler, metadata


def stream(engine, scheduler, requests, events, config, tag, seed, clock=time.perf_counter, sleep=time.sleep, params=None):
    if params is None:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        params = SamplingParams(temperature=0, max_tokens=requests[0]["output_tokens"], ignore_eos=True,
                                seed=seed, detokenize=False, output_kind=RequestOutputKind.CUMULATIVE)
    source = {r["id"]: r for r in requests}
    rows = {f"{tag}:{e['id']}": dict(e, admitted_s=None, token_times_s=[], output_token_ids=[]) for e in events}
    ordered = list(rows.items())
    index, samples, start = 0, [], clock()
    duration, deadline = config["arrival_duration_s"], config["arrival_duration_s"] + config["max_drain_s"]
    with ScheduleCounters(scheduler) as counter:
        while index < len(ordered) or engine.has_unfinished_requests() or clock() - start < duration:
            now = clock() - start
            if now >= deadline:
                break
            # The frozen arrival process never waits for a previous completion.
            while index < len(ordered) and ordered[index][1]["arrival_s"] <= now:
                request_id, row = ordered[index]
                row["admitted_s"] = clock() - start
                request = source[row["source_id"]]
                engine.add_request(request_id, {"prompt_token_ids": request["prompt_token_ids"]}, params)
                index += 1
            if not engine.has_unfinished_requests():
                target = ordered[index][1]["arrival_s"] if index < len(ordered) else duration
                sleep(max(0, target - (clock() - start)))
                continue
            step_start = clock() - start
            outputs = engine.step()
            now = clock() - start
            for output in outputs:
                row, completion = rows[output.request_id], output.outputs[0]
                ids = list(completion.token_ids)
                previous = len(row["token_times_s"])
                if len(ids) < previous:
                    raise RuntimeError("Cumulative output shrank")
                row["token_times_s"].extend([now] * (len(ids) - previous))
                if output.finished:
                    row.update(finished_s=now, output_token_ids=ids, output_ids_sha256=sha256(json_bytes(ids)),
                               finish_reason=completion.finish_reason,
                               preemptions=output.metrics.num_preemptions,
                               initial_queue_ms=1000 * (output.metrics.scheduled_ts - output.metrics.queued_ts))
                    if len(ids) != source[row["source_id"]]["output_tokens"] or completion.finish_reason != "length":
                        row["failure"] = "unexpected_completion"
            samples.append(dict(counter.latest, time_s=now, step_start_s=step_start, step_duration_s=now-step_start))
    elapsed = clock() - start
    unfinished = [rid for rid, row in rows.items() if row.get("finished_s") is None and row["admitted_s"] is not None]
    if unfinished:
        engine.abort_request(unfinished)
    result = {"tag": tag, "requests": list(rows.values()), "step_samples": samples,
              "scheduled_tokens": counter.scheduled_tokens,
              "metrics": summarize(list(rows.values()), samples, config["measurement_start_s"], duration, elapsed)}
    if result["metrics"]["unfinished_after_drain"] == 0 and result["metrics"]["failures"] == 0:
        intrinsic = sum(source[r["source_id"]]["prompt_tokens"] + source[r["source_id"]]["output_tokens"] - 1 for r in rows.values())
        if counter.preemptions != sum(r["preemptions"] for r in rows.values()) or counter.scheduled_tokens < intrinsic:
            raise RuntimeError("Scheduler conservation failed")
        result.update(intrinsic_tokens=intrinsic, recomputed_tokens=counter.scheduled_tokens-intrinsic)
    return result


def worker(args):
    manifest, requests = load_trace(args.trace_dir)
    config = json.loads(args.config.read_text())
    run = json.loads(args.run_config.read_text())
    group = [r for r in requests if r["workload"] == run["workload"]]
    engine, scheduler, report = build_engine(manifest, run, args.stage_manifest, args.output_dir)
    report.update(run_config=run, trace_sha256=manifest["requests_sha256"], timing_runs=[])
    try:
        burst(engine, scheduler, group, "warmup", manifest["config"]["seed"], capture_schedule=True)
        if args.mode == "calibrate":
            for repeat in range(config["calibration_repetitions"]):
                raw = burst(engine, scheduler, group, f"calibrate-{repeat}", manifest["config"]["seed"], capture_schedule=True)
                write_json(args.output_dir / f"calibration-{repeat}.json", raw)
                report["timing_runs"].append({k: v for k, v in raw.items() if k not in {"requests", "step_samples"}})
        else:
            for level in run["load_order"]:
                path = args.trace_dir / "arrivals" / f"{run['workload']}-{level}.json"
                events = json.loads(path.read_text())
                raw = stream(engine, scheduler, group, events, config, level, manifest["config"]["seed"])
                raw.update(load=level, arrival_sha256=sha256(path.read_bytes()))
                write_json(args.output_dir / f"online-{level}.json", raw)
                report["timing_runs"].append(dict(raw["metrics"], load=level, arrival_sha256=raw["arrival_sha256"]))
                print(f"MEASURED {level}: {json.dumps(raw['metrics'])}", flush=True)
                if raw["metrics"]["unfinished_after_drain"] or raw["metrics"]["failures"]:
                    raise RuntimeError("Drain deadline or failed completions; raw censored measurements preserved")
        pool = scheduler.kv_cache_manager.block_pool
        report["free_blocks_after_runs"] = pool.get_num_free_blocks()
        if report["free_blocks_after_runs"] != report["usable_blocks"]:
            raise RuntimeError("KV blocks not released")
        report["status"] = "passed"
        write_json(args.output_dir / "report.json", report)
    finally:
        engine.engine_core.shutdown()


def plan_runs(config, mode):
    plan, rng = [], random.Random(config["seed"])
    for repeat in range(1 if mode == "calibrate" else config["process_repetitions"]):
        batch = []
        for workload, budgets in config["budgets_mib"].items():
            for regime, budget in budgets.items():
                for block in [32] if mode == "calibrate" else config["block_sizes"]:
                    levels = ["low", "high"]
                    rng.shuffle(levels)
                    batch.append(dict(workload=workload, regime=regime, budget_mib=budget, block_size=block,
                                      process_repeat=repeat, load_order=levels,
                                      run_id=f"r{repeat}-{workload}-{regime}-b{block}"))
        rng.shuffle(batch)
        plan.extend(batch)
    return plan


def orchestrate(args):
    config = json.loads(args.config.read_text())
    manifest, requests = load_trace(args.trace_dir)
    if args.mode == "calibrate" and manifest["config"].get("split", "train") != "train":
        raise ValueError("Rates must be selected using train prompts only")
    stage = json.loads(args.stage_manifest.read_text()) if args.stage_manifest else None
    sources = {str(p.relative_to(ROOT)): sha256(p.read_bytes()) for p in sorted((ROOT / "scripts").glob("*.py"))}
    rates = json.loads(args.rates.read_text()) if args.rates else None
    if args.mode == "online" and rates is None:
        raise ValueError("Online experiments need frozen calibration rates")
    fingerprint = sha256(json_bytes(dict(config=config, trace=manifest["requests_sha256"], stage=stage, sources=sources, rates=rates, mode=args.mode)))
    output = args.output_dir.resolve()
    if args.resume:
        inventory = json.loads((output / "experiment.json").read_text())
        if inventory["fingerprint"] != fingerprint:
            raise ValueError("Config, sources, trace, stage or rates changed on resume")
    else:
        output.mkdir(parents=True, exist_ok=False)
        for name in ["manifest.json", "requests.jsonl"]:
            (output / name).write_bytes((args.trace_dir / name).read_bytes())
        for name in list(sources) + ["configs/hf_assets.json", "requirements-gpu.lock.txt", ".python-version"]:
            destination = output / "source" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / name).read_bytes())
        write_json(output / "config.json", config)
        if rates:
            write_json(output / "rates.json", rates)
            (output / "arrivals").mkdir()
            for wi, workload in enumerate(config["budgets_mib"]):
                for level in ["low", "high"]:
                    events = arrivals([r for r in requests if r["workload"] == workload], rates["rates_rps"][workload][level],
                                      config["arrival_duration_s"], config["arrival_seed"] + wi * 100)
                    write_json(output / "arrivals" / f"{workload}-{level}.json", events)
        inventory = dict(status="running", mode=args.mode, fingerprint=fingerprint, source_sha256=sources,
                         trace_sha256=manifest["requests_sha256"], runtime_stage=stage,
                         created_at_utc=datetime.now(timezone.utc).isoformat(), plan=plan_runs(config, args.mode), runs=[])
        inventory["arrival_sha256"] = {p.name: sha256(p.read_bytes()) for p in sorted((output / "arrivals").glob("*.json"))}
    gpu = gpu_snapshot()
    if len(gpu.splitlines()) != 1 or "H100" not in gpu or int(gpu.split(",")[-2]) > 128:
        raise RuntimeError(f"Expected idle H100: {gpu}")
    if inventory.get("gpu_before") and inventory["gpu_before"].split(",")[1] != gpu.split(",")[1]:
        raise RuntimeError("GPU changed on resume")
    inventory.setdefault("gpu_before", gpu)
    inventory["status"] = "running"
    write_json(output / "experiment.json", inventory)
    succeeded = {r["run_id"] for r in inventory["runs"] if r["status"] == "passed"}
    for number, run in enumerate(inventory["plan"], 1):
        if run["run_id"] in succeeded:
            continue
        base = output / "runs" / run["run_id"]
        trial = base / f"attempt-{len(list(base.glob('attempt-*'))) + 1}"
        trial.mkdir(parents=True)
        write_json(trial / "run_config.json", run)
        command = [stage["worker_python"] if stage else sys.executable, str(ROOT / "scripts/run_online.py"),
                   "--worker", "--mode", args.mode, "--config", str(output / "config.json"),
                   "--trace-dir", str(output), "--output-dir", str(trial), "--run-config", str(trial / "run_config.json")]
        if args.stage_manifest:
            command += ["--stage-manifest", str(args.stage_manifest.resolve())]
        record = dict(run, path=str(trial.relative_to(output)), status="running", command=command,
                      started_at_utc=datetime.now(timezone.utc).isoformat())
        inventory["runs"].append(record)
        write_json(output / "experiment.json", inventory)
        process = telemetry = None
        start = time.monotonic()
        print(f"[{number}/{len(inventory['plan'])}] START {run['run_id']}", flush=True)
        try:
            with (trial / "worker.log").open("w") as log, (trial / "gpu.csv").open("w") as gpu_log:
                telemetry = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,uuid,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem", "--format=csv", "--loop-ms=1000"], stdout=gpu_log, stderr=subprocess.STDOUT, start_new_session=True)
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
                code = process.wait(timeout=config["worker_timeout_s"])
            report = json.loads((trial / "report.json").read_text()) if (trial / "report.json").exists() else {}
            log_text = (trial / "worker.log").read_text(errors="replace")
            if code or report.get("status") != "passed" or "Using FlashAttention version 3" not in log_text or "Graph capturing finished" not in log_text:
                raise RuntimeError(f"Worker failed: {trial / 'worker.log'}")
            if report["trace_sha256"] != manifest["requests_sha256"] or report["gpu"].split(",")[1] != gpu.split(",")[1]:
                raise RuntimeError("Worker provenance mismatch")
            record.update(status="passed", returncode=code, backend_and_graphs_verified=True)
            print(f"[{number}/{len(inventory['plan'])}] PASS {run['run_id']}", flush=True)
        except BaseException as exc:
            record.update(status="failed", error=repr(exc))
            inventory["status"] = "failed"
            raise
        finally:
            stop_process(process)
            stop_process(telemetry)
            record["wall_seconds_including_startup"] = time.monotonic() - start
            inventory["gpu_after_last_run"] = gpu_snapshot()
            write_json(output / "experiment.json", inventory)
        if int(inventory["gpu_after_last_run"].split(",")[-2]) > 128:
            raise RuntimeError("GPU allocation remains after worker exit")
    inventory.update(status="passed", finished_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / "experiment.json", inventory)
    if args.mode == "calibrate":
        values = {}
        for run in inventory["runs"]:
            report = json.loads((output / run["path"] / "report.json").read_text())
            values.setdefault(run["workload"], {})[run["regime"]] = statistics.mean(x["requests_per_s"] for x in report["timing_runs"])
        selected = {w: {"low": round(min(v.values()) * config["low_capacity_fraction"], 1),
                        "high": round(max(v.values()) * config["high_capacity_fraction"], 1)} for w, v in values.items()}
        write_json(output / "rates.json", {"rates_rps": selected, "calibration_capacity_rps": values,
                   "calibration_fingerprint": fingerprint, "calibration_gpu": gpu, "trace_sha256": manifest["requests_sha256"],
                   "selection_rule": "low=0.5*minimum tight/ample burst rps; high=1.3*maximum, rounded to 0.1. Block 32 train only; frozen before online comparisons."})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["calibrate", "online"], default="online")
    p.add_argument("--config", type=Path, default=ROOT / "configs/online.json")
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--stage-manifest", type=Path)
    p.add_argument("--rates", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--run-config", type=Path)
    args = p.parse_args()
    worker(args) if args.worker else orchestrate(args)
