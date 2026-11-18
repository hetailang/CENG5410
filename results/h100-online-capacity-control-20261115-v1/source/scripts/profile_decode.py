#!/usr/bin/env python3
"""Separate Nsight capture of a warmed-up mixed burst, with decode step labels."""
import argparse
import json
from pathlib import Path
import time

from experiment_common import load_trace, write_json
from run_h100_pilot import burst
from run_online import build_engine


def main(args):
    manifest, requests = load_trace(args.trace_dir)
    group = [r for r in requests if r["workload"] == "mixed"]
    run = dict(block_size=args.block_size, budget_mib=args.budget_mib, workload="mixed")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    engine, scheduler, report = build_engine(manifest, run, args.stage_manifest, args.output_dir)
    import torch
    original = scheduler.schedule
    steps, opened = [], False

    def observe(*a, **kw):
        nonlocal opened
        out = original(*a, **kw)
        active = {r.request_id: r for r in scheduler.running}
        counts = out.num_scheduled_tokens
        pure = bool(counts) and all(n == 1 and active[rid].num_computed_tokens > active[rid].num_prompt_tokens
                                    for rid, n in counts.items())
        row = dict(step=len(steps), kind="decode" if pure else "prefill_or_recompute", running=len(active),
                   scheduled_requests=len(counts), scheduled_tokens=sum(counts.values()),
                   context_lengths=[active[rid].num_computed_tokens for rid in counts],
                   preemptions=len(out.preempted_req_ids or []))
        row["label"] = f"ceng5410/{row['kind']}/step={row['step']}/n={len(counts)}"
        steps.append(row)
        torch.cuda.nvtx.range_push(row["label"])
        opened = True
        return out

    try:
        burst(engine, scheduler, group, "warmup", manifest["config"]["seed"], capture_schedule=True)
        scheduler.schedule = observe
        original_step = engine.step

        def labeled_step():
            nonlocal opened
            try:
                outputs = original_step()
                torch.cuda.synchronize()
                return outputs
            finally:
                if opened:
                    torch.cuda.nvtx.range_pop()
                    opened = False

        engine.step = labeled_step
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        try:
            raw = burst(engine, scheduler, group, "profile", manifest["config"]["seed"])
        finally:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        write_json(args.output_dir / "profile-burst.json", raw)
        report.update(status="passed", trace_sha256=manifest["requests_sha256"], run_config=run, steps=steps,
                      pure_decode_steps=sum(s["kind"] == "decode" for s in steps),
                      free_blocks_after_run=scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
                      scope="Separate instrumented profiling only. CUDA synchronized per step; never use these timings for serving throughput. Decode excludes scheduled prefill/recompute. HBM bytes require Nsight Compute permission.")
        if report["free_blocks_after_run"] != report["usable_blocks"]:
            raise RuntimeError("Blocks remain allocated")
        write_json(args.output_dir / "report.json", report)
    finally:
        scheduler.schedule = original
        engine.engine_core.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--stage-manifest", type=Path)
    p.add_argument("--block-size", type=int, choices=[16, 32, 64], required=True)
    p.add_argument("--budget-mib", type=int, required=True)
    main(p.parse_args())
