#!/usr/bin/env python3
"""Collect nine separate Nsight Systems captures after both online matrices pass."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import sqlite3
import subprocess
import sys
import time

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_common import load_trace, sha256, write_json
from profile_decode import classify_step  # Require the reviewed decode/replay classifier.
from run_h100_pilot import gpu_snapshot, stop_process


def main(args):
    predecessors = [json.loads((p / "experiment.json").read_text()) for p in [args.online_main, args.online_control]]
    if any(p["status"] != "passed" for p in predecessors):
        raise RuntimeError("Both online matrices must finish before profiling")
    gpu = gpu_snapshot()
    if int(gpu.split(",")[-2]) > 128 or any(p["gpu_before"].split(",")[1] != gpu.split(",")[1] for p in predecessors):
        raise RuntimeError("Expected the same idle H100")
    manifest, _ = load_trace(args.trace_dir)
    stage = json.loads(args.stage_manifest.read_text())
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ["manifest.json", "requests.jsonl"]:
        (output / name).write_bytes((args.trace_dir / name).read_bytes())
    (output / "protocol.md").write_bytes((ROOT / "docs/PROFILING_PLAN_20261115.md").read_bytes())
    sources = {str(p.relative_to(ROOT)): sha256(p.read_bytes()) for p in sorted((ROOT / "scripts").glob("*.py"))}
    for name in list(sources) + ["configs/hf_assets.json", "requirements-gpu.lock.txt"]:
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    (output / "source/run_profiles.py").write_bytes(Path(__file__).read_bytes())
    plan = [dict(workload=w, budget_mib=budget, block_size=b, run_id=f"{w}-{budget}-b{b}")
            for w, budget in [("mixed", 768), ("mixed", 1536), ("long", 1536)] for b in [16, 32, 64]]
    random.Random(5410).shuffle(plan)
    inventory = dict(status="running", scope="Nsight Systems timelines only; HBM counters tracked separately",
                     created_at_utc=datetime.now(timezone.utc).isoformat(), gpu_before=gpu, plan=plan, runs=[],
                     trace_sha256=manifest["requests_sha256"], runtime_stage=stage, source_sha256=sources,
                     nsys_version=subprocess.check_output(["nsys", "--version"], text=True).strip())
    write_json(output / "experiment.json", inventory)
    for index, run in enumerate(plan, 1):
        case = output / run["run_id"]
        case.mkdir()
        command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--cuda-graph-trace=node",
                   "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "-o", str(case / "capture"),
                   stage["worker_python"], str(ROOT / "scripts/profile_decode.py"), "--trace-dir", str(output),
                   "--output-dir", str(case), "--stage-manifest", str(args.stage_manifest.resolve()),
                   "--block-size", str(run["block_size"]), "--budget-mib", str(run["budget_mib"]), "--workload", run["workload"]]
        record = dict(run, path=run["run_id"], command=command, status="running", started_at_utc=datetime.now(timezone.utc).isoformat())
        inventory["runs"].append(record)
        write_json(output / "experiment.json", inventory)
        print(f"[{index}/9] PROFILE {run['run_id']}", flush=True)
        process = telemetry = None
        start = time.monotonic()
        try:
            with (case / "worker.log").open("w") as log, (case / "gpu.csv").open("w") as gpu_log:
                telemetry = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,uuid,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem", "--format=csv", "--loop-ms=1000"], stdout=gpu_log, stderr=subprocess.STDOUT, start_new_session=True)
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
                code = process.wait(timeout=900)
            report = json.loads((case / "report.json").read_text()) if (case / "report.json").exists() else {}
            text = (case / "worker.log").read_text(errors="replace")
            if code or report.get("status") != "passed" or not (case / "capture.nsys-rep").exists():
                raise RuntimeError(f"Profiling failed: {case / 'worker.log'}")
            if "Using FlashAttention version 3" not in text or "Graph capturing finished" not in text:
                raise RuntimeError("Backend or graph verification missing")
            if report["trace_sha256"] != manifest["requests_sha256"] or report["gpu"].split(",")[1] != gpu.split(",")[1]:
                raise RuntimeError("Profiling provenance mismatch")
            export = ["nsys", "export", "--type", "sqlite", "--output", str(case / "capture.sqlite"), str(case / "capture.nsys-rep")]
            with (case / "export.log").open("w") as log:
                subprocess.run(export, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
            connection = sqlite3.connect(f"file:{case / 'capture.sqlite'}?mode=ro", uri=True)
            kernel_rows = connection.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
            nvtx_rows = connection.execute("SELECT count(*) FROM NVTX_EVENTS").fetchone()[0]
            connection.close()
            if report["pure_decode_steps"] <= 0 or kernel_rows < report["pure_decode_steps"] * report["geometry"]["layers"] or nvtx_rows < len(report["steps"]):
                raise RuntimeError("Incomplete kernel-node or NVTX capture")
            record.update(status="passed", process_id=report["process_id"], pure_decode_steps=report["pure_decode_steps"],
                          gpu_kernel_rows=kernel_rows, nvtx_rows=nvtx_rows, export_command=export)
            print(f"[{index}/9] CAPTURE PASS: {report['pure_decode_steps']} decode steps, {kernel_rows} CUDA kernels", flush=True)
        except BaseException as exc:
            record.update(status="failed", error=repr(exc))
            inventory["status"] = "failed"
            raise
        finally:
            stop_process(process)
            stop_process(telemetry)
            record["wall_seconds_including_startup_and_export"] = time.monotonic() - start
            inventory["gpu_after_last_run"] = gpu_snapshot()
            write_json(output / "experiment.json", inventory)
        if int(inventory["gpu_after_last_run"].split(",")[-2]) > 128:
            raise RuntimeError("GPU memory not released after capture")
    inventory.update(status="passed", finished_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / "experiment.json", inventory)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online-main", type=Path, required=True)
    p.add_argument("--online-control", type=Path, required=True)
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--stage-manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    main(p.parse_args())
