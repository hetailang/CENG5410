#!/usr/bin/env python3
"""Run a bounded, synchronous vLLM burst pilot; separate KV probing from timing."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

from experiment_common import ROOT, allocation, asset_record, json_bytes, kv_geometry, load_trace, sha256, write_json
from pressure_metrics import ScheduleCounters, replayed_tokens, weighted_state


def configure_environment():
    values = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
              "DO_NOT_TRACK": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "OMP_NUM_THREADS": "1",
              "VLLM_CACHE_ROOT": str(ROOT / ".cache/vllm"),
              "TRITON_CACHE_DIR": str(ROOT / ".cache/triton"),
              "TORCHINDUCTOR_CACHE_DIR": str(ROOT / ".cache/torchinductor"),
              "FLASHINFER_WORKSPACE_BASE": str(ROOT)}
    os.environ.update(values)
    return values


def gpu_snapshot():
    return subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True, timeout=20).strip()


def burst(engine, scheduler, requests, tag, seed, capture_schedule=False, failure_path=None):
    """Common logical arrival at t0; enqueue time is included in latency and throughput."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    states = {}
    start = time.perf_counter()
    for request in requests:
        request_id = f"{tag}:{request['id']}"
        states[request_id] = {"id": request["id"], "prompt_tokens": request["prompt_tokens"],
                              "expected_output_tokens": request["output_tokens"], "first_s": None,
                              "enqueue_offset_s": time.perf_counter() - start, "observed_tokens": 0}
        engine.add_request(request_id, {"prompt_token_ids": request["prompt_token_ids"]},
                           SamplingParams(temperature=0, max_tokens=request["output_tokens"],
                                          ignore_eos=True, seed=seed, detokenize=False,
                                          output_kind=RequestOutputKind.CUMULATIVE))
    enqueue_end = time.perf_counter() - start
    samples = []
    counter = ScheduleCounters(scheduler) if capture_schedule else None
    try:
        with counter if counter else nullcontext():
            while engine.has_unfinished_requests():
                if time.perf_counter() - start > 300:
                    raise TimeoutError(f"Burst {tag} did not drain in 300 seconds")
                step_start = time.perf_counter() - start
                outputs = engine.step()
                now = time.perf_counter() - start
                for output in outputs:
                    state = states[output.request_id]
                    completion = output.outputs[0]
                    count = len(completion.token_ids)
                    if count > state["observed_tokens"]:
                        if state["first_s"] is None:
                            state["first_s"] = now
                        state["last_token_s"] = now
                        state["observed_tokens"] = count
                    if output.finished:
                        if count != state["expected_output_tokens"] or completion.finish_reason != "length":
                            raise RuntimeError(f"Unexpected completion: {output.request_id}, {count}, {completion.finish_reason}")
                        if output.metrics is None:
                            raise RuntimeError("Missing vLLM request/preemption metrics")
                        state.update({"finished_s": now, "output_token_ids": list(completion.token_ids),
                                      "output_ids_sha256": sha256(json_bytes(list(completion.token_ids))),
                                      "finish_reason": completion.finish_reason,
                                      "initial_queue_ms": 1000 * (output.metrics.scheduled_ts - output.metrics.queued_ts),
                                      "preemptions": output.metrics.num_preemptions})
                pool = scheduler.kv_cache_manager.block_pool
                sample = {"time_s": now, "step_duration_s": now - step_start,
                          "running": len(scheduler.running), "waiting": len(scheduler.waiting),
                          "occupied_blocks_after_step": pool.num_gpu_blocks - 1 - pool.get_num_free_blocks()}
                if counter:
                    sample.update(counter.latest)
                samples.append(sample)
    except Exception as exc:
        if failure_path is not None:
            write_json(failure_path, {"tag": tag, "error": repr(exc), "duration_s": time.perf_counter() - start,
                                     "unfinished": sum("finished_s" not in x for x in states.values()),
                                     "requests": list(states.values()), "step_samples": samples})
        raise
    elapsed = time.perf_counter() - start
    if len(states) != sum("finished_s" in x for x in states.values()):
        raise RuntimeError("Some requests did not finish")
    rows = []
    for state in states.values():
        state["ttft_ms"] = 1000 * state["first_s"]
        state["tpot_ms"] = 1000 * (state["last_token_s"] - state["first_s"]) / (state["observed_tokens"] - 1)
        state["e2e_ms"] = 1000 * state["finished_s"]
        rows.append(state)
    result = {"tag": tag, "duration_s": elapsed, "enqueue_duration_s": enqueue_end,
            "output_tokens_per_s": sum(x["observed_tokens"] for x in rows) / elapsed,
            "requests_per_s": len(rows) / elapsed, "preemptions": sum(x["preemptions"] for x in rows),
            "unfinished": 0, "requests": rows, "step_samples": samples}
    if counter:
        intrinsic_tokens = sum(r["prompt_tokens"] + r["output_tokens"] - 1 for r in requests)
        if counter.preemptions != result["preemptions"] or counter.scheduled_tokens < intrinsic_tokens:
            raise RuntimeError("Scheduler work/preemption counters disagree with completed requests")
        result.update({"scheduled_tokens": counter.scheduled_tokens,
                       "intrinsic_tokens": intrinsic_tokens,
                       "recomputed_tokens": counter.scheduled_tokens - intrinsic_tokens,
                       "mean_running_step_weighted": weighted_state(samples, "running"),
                       "mean_waiting_step_weighted": weighted_state(samples, "waiting"),
                       "peak_running": max(s["running"] for s in samples),
                       "peak_waiting_after_schedule": max(s["waiting"] for s in samples),
                       "peak_occupied_blocks": max(s["occupied_blocks_before_step"] for s in samples),
                       "instrumentation": "Scalar schedule counters during timing; detailed allocator probe separate."})
    return result


def probe_workload(engine, scheduler, requests, block_size, bytes_per_token, workload, seed):
    original = scheduler.schedule
    snapshots = []

    def observe(*schedule_args, **schedule_kwargs):
        scheduled = original(*schedule_args, **schedule_kwargs)
        manager = scheduler.kv_cache_manager
        pool = manager.block_pool
        rows = []
        for request in scheduler.running:
            groups = manager.get_blocks(request.request_id).blocks
            if len(groups) != 1 or any(b.is_null for b in groups[0]):
                raise RuntimeError("Probe supports one full-attention KV group without null request slots")
            # schedule() has advanced num_computed_tokens to this step's target,
            # but the GPU has not executed this step yet. No speculative/async lookahead.
            length = request.num_computed_tokens
            prediction = allocation([length], block_size, bytes_per_token)
            rows.append({"id": request.request_id, "target_kv_tokens": length,
                         "scheduled_tokens": scheduled.num_scheduled_tokens.get(request.request_id, 0),
                         "observed_blocks": len(groups[0]), "predicted_blocks": prediction["blocks"]})
        predicted = allocation([r["target_kv_tokens"] for r in rows], block_size, bytes_per_token)
        occupied = pool.num_gpu_blocks - 1 - pool.get_num_free_blocks()
        snapshots.append({"step": len(snapshots), "requests": rows, "running": len(rows),
                          "waiting": len(scheduler.waiting), "observed_blocks": occupied,
                          "predicted": predicted,
                          "observed_allocated_bytes": occupied * block_size * bytes_per_token,
                          "preempted_ids": sorted(scheduled.preempted_req_ids or [])})
        return scheduled

    scheduler.schedule = observe
    try:
        output = burst(engine, scheduler, requests, f"probe-{workload}", seed)
    finally:
        scheduler.schedule = original
    errors = sum(s["observed_blocks"] != s["predicted"]["blocks"] or
                 sum(r["observed_blocks"] for r in s["requests"]) != s["observed_blocks"] or
                 any(r["observed_blocks"] != r["predicted_blocks"] for r in s["requests"])
                 for s in snapshots)
    accounting = replayed_tokens(snapshots)
    if requests and accounting["unique_token_positions"] != sum(r["prompt_tokens"] + r["output_tokens"] - 1 for r in requests):
        raise RuntimeError("Final KV token positions do not match frozen request lengths")
    return {"workload": workload, "snapshots": snapshots, "mismatched_steps": errors, "work_accounting": accounting,
            "probe_output_hashes": {r["id"]: r["output_ids_sha256"] for r in output["requests"]},
            "note": "Probe timings excluded; allocation sampled after scheduling, before GPU execution and completion/free."}


def worker(args):
    environment = configure_environment()
    manifest, requests = load_trace(args.trace_dir)
    config = dict(manifest["config"])
    run_config = json.loads(args.run_config.read_text()) if getattr(args, "run_config", None) else None
    if run_config:
        config.update({"kv_cache_memory_bytes": run_config["kv_cache_memory_bytes"],
                       "workloads": [run_config["workload"]], "repetitions": run_config["timing_repetitions"]})
        if run_config["block_size"] != args.block_size or run_config["trace_sha256"] != manifest["requests_sha256"]:
            raise ValueError("Run configuration does not match block size or frozen trace")
    if args.block_size not in config["block_sizes"]:
        raise ValueError("Block size is not in frozen config")
    model = asset_record("model")
    if manifest["model"]["revision"] != model["revision"]:
        raise ValueError("Model revision changed")
    model_config = json.loads((Path(model["snapshot_path"]) / "config.json").read_text())
    geometry = kv_geometry(model_config, config["dtype"])
    import torch
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine
    if importlib.metadata.version("vllm") != "0.32.0+cu129":
        raise RuntimeError("Allocator probe is pinned to vLLM 0.32.0+cu129 internals")
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Pilot expects exactly one visible H100")
    settings = {key: config[key] for key in ["dtype", "kv_cache_memory_bytes", "max_model_len", "max_num_seqs",
                "max_num_batched_tokens", "async_scheduling", "enable_prefix_caching", "enable_chunked_prefill", "enforce_eager"]}
    settings.update({"model": model["snapshot_path"], "tensor_parallel_size": 1, "seed": config["seed"],
                     "block_size": args.block_size, "attention_backend": config["attention_backend"],
                     "attention_config": {"flash_attn_version": config["flash_attn_version"]},
                     "disable_log_stats": False})
    if run_config and run_config.get("stage_manifest"):
        stage = json.loads(Path(run_config["stage_manifest"]).read_text())
        if stage["model_revision"] != model["revision"] or stage["lock_sha256"] != sha256((ROOT / "requirements-gpu.lock.txt").read_bytes()):
            raise ValueError("Staged model/runtime revision mismatch")
        settings["model"] = stage["model_snapshot"]
    write_json(args.output_dir / "settings.json", settings)
    print(f"INITIALIZING block={args.block_size}", flush=True)
    engine = LLMEngine.from_engine_args(EngineArgs(**settings))
    try:
        scheduler = engine.engine_core.engine_core.scheduler
        pool = scheduler.kv_cache_manager.block_pool
        block_bytes = args.block_size * geometry["bytes_per_token"]
        expected_pool_blocks = config["kv_cache_memory_bytes"] // block_bytes
        if pool.num_gpu_blocks != expected_pool_blocks or pool.get_num_free_blocks() != expected_pool_blocks - 1:
            raise RuntimeError("Runtime pool differs from full-attention prediction")
        report = {"schema_version": 1, "started_at_utc": datetime.now(timezone.utc).isoformat(),
                  "trace_sha256": manifest["requests_sha256"], "block_size": args.block_size,
                  "run_config": run_config, "worker_python": sys.executable, "process_id": os.getpid(),
                  "environment": environment, "gpu": gpu_snapshot(), "geometry": geometry,
                  "versions": {p: importlib.metadata.version(p) for p in ["torch", "vllm", "transformers", "triton"]},
                  "settings": settings, "pool_blocks": pool.num_gpu_blocks,
                  "usable_blocks": pool.num_gpu_blocks - 1, "reserved_null_blocks": 1,
                  "observed_pool_payload_bytes": pool.num_gpu_blocks * block_bytes,
                  "scheduler_class": type(scheduler).__name__,
                  "resolved_cache_config": repr(engine.vllm_config.cache_config),
                  "resolved_scheduler_config": repr(engine.vllm_config.scheduler_config),
                  "resolved_attention_config": repr(engine.vllm_config.attention_config),
                  "scope": "Synchronous in-process engine, finite bursts, no HTTP/detokenization. Detailed probing separate from timings.",
                  "probe_summaries": [], "timing_runs": []}
        groups = {w: [r for r in requests if r["workload"] == w] for w in config["workloads"]}
        for workload, group in groups.items():
            print(f"WARMUP {workload}", flush=True)
            burst(engine, scheduler, group, f"warmup-{workload}", config["seed"], capture_schedule=bool(run_config),
                  failure_path=args.output_dir / f"failed-warmup-{workload}.json")
        for workload, group in groups.items():
            print(f"PROBE {workload}", flush=True)
            probe = probe_workload(engine, scheduler, group, args.block_size, geometry["bytes_per_token"], workload, config["seed"])
            write_json(args.output_dir / f"probe-{workload}.json", probe)
            report["probe_summaries"].append({"workload": workload, "steps": len(probe["snapshots"]),
                "mismatched_steps": probe["mismatched_steps"],
                "work_accounting": probe["work_accounting"],
                "peak_occupied_blocks": max(s["observed_blocks"] for s in probe["snapshots"]),
                "peak_allocated_bytes": max(s["observed_allocated_bytes"] for s in probe["snapshots"]),
                "max_waste_bytes": max(s["predicted"]["waste_bytes"] for s in probe["snapshots"])})
        rng = random.Random(config["seed"])
        for repeat in range(config["repetitions"]):
            order = list(groups)
            rng.shuffle(order)
            for workload in order:
                print(f"TIMING repeat={repeat} workload={workload}", flush=True)
                run = burst(engine, scheduler, groups[workload], f"r{repeat}-{workload}", config["seed"],
                            capture_schedule=bool(run_config), failure_path=args.output_dir / f"failed-timing-{repeat}-{workload}.json")
                run.update({"repeat": repeat, "workload": workload})
                write_json(args.output_dir / f"timing-{repeat}-{workload}.json", run)
                report["timing_runs"].append({k: v for k, v in run.items() if k not in {"requests", "step_samples"}})
                print(f"MEASURED {workload}: {run['output_tokens_per_s']:.2f} output tokens/s, preemptions={run['preemptions']}", flush=True)
        if any(x["mismatched_steps"] for x in report["probe_summaries"]):
            report["status"] = "prediction_mismatch"
        else:
            report["status"] = "passed"
        report["free_blocks_after_runs"] = pool.get_num_free_blocks()
        if report["free_blocks_after_runs"] != report["usable_blocks"]:
            raise RuntimeError("KV blocks remain allocated after requests finish")
        write_json(args.output_dir / "report.json", report)
        if report["status"] != "passed":
            raise RuntimeError("KV prediction mismatch; inspect saved probe records")
        print(f"PASS block={args.block_size}", flush=True)
    finally:
        engine.engine_core.shutdown()


def stop_process(process):
    if process is None:
        return
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
    finally:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def orchestrate(args):
    manifest, _ = load_trace(args.trace_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name in ["requests.jsonl", "manifest.json", "predictions.json"]:
        source = args.trace_dir / name
        if source.exists():
            (args.output_dir / name).write_bytes(source.read_bytes())
    order = list(manifest["config"]["block_sizes"])
    random.Random(manifest["config"]["seed"]).shuffle(order)
    gpu = gpu_snapshot()
    if len(gpu.splitlines()) != 1 or "H100" not in gpu or int(gpu.split(",")[-2]) > 128:
        raise RuntimeError(f"Expected an idle single H100, observed: {gpu}")
    inventory = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "block_order": order,
                 "gpu_before": gpu, "source_sha256": {str(p.relative_to(ROOT)): sha256(p.read_bytes())
                     for p in sorted((ROOT / "scripts").glob("*.py"))}, "runs": []}
    for source in inventory["source_sha256"]:
        destination = args.output_dir / "source" / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / source).read_bytes())
    for source in [".python-version", "requirements-gpu.lock.txt", "configs/hf_assets.json", "configs/pilot.json"]:
        destination = args.output_dir / "source" / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / source).read_bytes())
    write_json(args.output_dir / "experiment.json", inventory)
    for size in order:
        destination = args.output_dir / f"block-{size}"
        destination.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--block-size", str(size),
                   "--trace-dir", str(args.output_dir.resolve()), "--output-dir", str(destination.resolve())]
        print(f"RUN block={size}: {destination / 'worker.log'}", flush=True)
        process = telemetry = None
        try:
            with (destination / "worker.log").open("w") as log, (destination / "gpu.csv").open("w") as gpu_log:
                telemetry = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,uuid,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem",
                    "--format=csv", "--loop-ms=1000"], stdout=gpu_log, stderr=subprocess.STDOUT, start_new_session=True)
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
                code = process.wait(timeout=args.worker_timeout)
        except subprocess.TimeoutExpired:
            code = -1
        finally:
            stop_process(process)
            stop_process(telemetry)
        log_text = (destination / "worker.log").read_text(errors="replace")
        verified = "Using FlashAttention version 3" in log_text and "Graph capturing finished" in log_text
        run = {"block_size": size, "command": command, "returncode": code,
               "flash_attention_3_and_cuda_graphs_verified": verified,
               "status": "passed" if code == 0 and verified else "failed"}
        inventory["runs"].append(run)
        write_json(args.output_dir / "experiment.json", inventory)
        print(f"{run['status'].upper()} block={size}", flush=True)
        if run["status"] != "passed":
            print("\n".join(log_text.splitlines()[-35:]), flush=True)
    inventory["gpu_after"] = gpu_snapshot()
    inventory["status"] = "passed" if all(x["status"] == "passed" for x in inventory["runs"]) else "failed"
    write_json(args.output_dir / "experiment.json", inventory)
    if inventory["status"] != "passed":
        raise RuntimeError("Some configurations failed; raw evidence preserved")
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_pilot.py"), str(args.output_dir)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=ROOT / "results/workloads/pilot-v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / datetime.now(timezone.utc).strftime("h100-pilot-%Y%m%dT%H%M%SZ"))
    parser.add_argument("--worker-timeout", type=int, default=1800)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--block-size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--run-config", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    worker(args) if args.worker else orchestrate(args)


if __name__ == "__main__":
    main()
