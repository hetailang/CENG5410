#!/usr/bin/env python3
"""Predict dense full-attention KV bytes and static demand bounds without a GPU."""

import argparse
import json
from pathlib import Path
from experiment_common import ROOT, allocation, asset_record, final_kv_length, kv_geometry, load_trace, write_json


def predict(manifest, requests, model_config):
    config = manifest["config"]
    geometry = kv_geometry(model_config, config["dtype"])
    rows = []
    for size in config["block_sizes"]:
        block_bytes = size * geometry["bytes_per_token"]
        pool_blocks = config["kv_cache_memory_bytes"] // block_bytes
        for workload in config["workloads"]:
            group = [r for r in requests if r["workload"] == workload]
            lengths = [final_kv_length(r["prompt_tokens"], r["output_tokens"]) for r in group]
            rows.append({"block_size": size, "workload": workload,
                         "pool_blocks": pool_blocks, "usable_blocks": pool_blocks - 1,
                         "reserved_null_blocks": 1, "pool_bytes": pool_blocks * block_bytes,
                         "budget_rounding_bytes": config["kv_cache_memory_bytes"] % block_bytes,
                         "prompt_all_resident": allocation([r["prompt_tokens"] for r in group], size, geometry["bytes_per_token"]),
                         "final_all_resident_upper_bound": allocation(lengths, size, geometry["bytes_per_token"])})
    return {"trace_sha256": manifest["requests_sha256"], "geometry": geometry, "rows": rows,
            "scope": "Ideal dense TP=1 payload. No metadata/padding; one vLLM null block excluded from usable pool. Final upper bound assumes all requests coexist at their individual maximum P+O-1, not a runtime peak prediction."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=ROOT / "results/workloads/pilot-v1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest, requests = load_trace(args.trace_dir)
    model = asset_record("model")
    if model["revision"] != manifest["model"]["revision"]:
        raise ValueError("Trace model revision mismatch")
    report = predict(manifest, requests, json.loads((Path(model["snapshot_path"]) / "config.json").read_text()))
    destination = args.output or args.trace_dir / "predictions.json"
    write_json(destination, report)
    print(f"KV = {report['geometry']['bytes_per_token']} bytes/token; saved {destination}")


if __name__ == "__main__":
    main()
