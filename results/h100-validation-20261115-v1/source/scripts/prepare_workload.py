#!/usr/bin/env python3
"""Freeze exact token IDs from a pinned WikiText split, preserving article boundaries."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import random
import re

from experiment_common import ROOT, asset_record, json_bytes, sha256, write_frozen

TITLE = re.compile(r"^=\s+(?![=\s])[^\n]*?(?<![=\s])\s+=$")


def articles(rows):
    """Rows are globally numbered across sorted split shards; nested headings stay inside articles."""
    start, lines, title = None, [], None
    end = 0
    for index, text in enumerate(rows):
        end = index + 1
        if TITLE.fullmatch(text.strip()):
            if start is not None:
                yield {"row_start": start, "row_end_exclusive": index, "title": title,
                       "text": "".join(lines)}
            start, lines, title = index, [], text.strip()
        if start is not None:
            lines.append(text)
    if start is not None:
        yield {"row_start": start, "row_end_exclusive": end, "title": title, "text": "".join(lines)}


def parquet_rows(files):
    import pyarrow.parquet as pq
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=4096, columns=["text"]):
            yield from batch.column(0).to_pylist()


def make_requests(config, pool):
    rng = random.Random(config.get("request_seed", config["seed"]))
    result = []
    for workload in config["workloads"]:
        for i in range(config["requests_per_workload"]):
            kind = ("short" if i % 2 == 0 else "long") if workload == "mixed" else workload
            length = rng.randint(*config["prompt_ranges"][kind])
            candidates = [doc for doc in pool if len(doc["ids"]) >= length]
            if not candidates:
                raise ValueError(f"No article contains {length} tokens")
            doc = rng.choice(candidates)
            offset = rng.randint(0, len(doc["ids"]) - length)
            ids = doc["ids"][offset:offset + length]
            result.append({"id": f"{workload}-{i:03d}", "workload": workload,
                           "length_class": kind, "arrival_offset_s": 0.0,
                           "prompt_tokens": length, "output_tokens": config["output_tokens"],
                           "prompt_token_ids": ids, "prompt_ids_sha256": sha256(json_bytes(ids)),
                           "source": {key: value for key, value in doc.items() if key != "ids"} | {
                               "token_offset": offset, "token_end_exclusive": offset + length}})
    return result


def split_parquet_files(raw, split):
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown dataset split: {split}")
    count = 2 if split == "train" else 1
    expected = {f"{split}-{i:05d}-of-{count:05d}.parquet" for i in range(count)}
    files = sorted(raw.glob(f"{split}-*.parquet"))
    if {f.name for f in files} != expected:
        raise ValueError(f"Expected all pinned {split} shards: {sorted(expected)}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/workloads/pilot-v1")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    model, dataset = asset_record("model"), asset_record("dataset")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model["snapshot_path"], local_files_only=True)
    raw = Path(dataset["snapshot_path"]) / "wikitext-103-raw-v1"
    split = config.get("split", "train")
    files = split_parquet_files(raw, split)
    pool_limit = config["document_pool_size"]
    if pool_limit is not None and (not isinstance(pool_limit, int) or pool_limit < 1):
        raise ValueError("document_pool_size must be positive or null for the whole split")
    pool = []
    for doc in articles(parquet_rows(files)):
        text = doc.pop("text")
        doc["text_sha256"] = sha256(text.encode())
        doc["ids"] = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        pool.append(doc)
        if len(pool) == pool_limit:
            break
    if not pool or (pool_limit is not None and len(pool) != pool_limit):
        raise ValueError("Not enough complete articles")
    requests = make_requests(config, pool)
    raw_requests = b"".join(json_bytes(row) for row in requests)
    manifest = {"schema_version": 1, "config": config, "request_count": len(requests),
                "requests_sha256": sha256(raw_requests),
                "model": {k: model[k] for k in ["repo_id", "revision"]},
                "dataset": {k: dataset[k] for k in ["repo_id", "revision"]},
                "subset": "wikitext-103-raw-v1", "split": split,
                "parquet_files": [x.name for x in files],
                "document_selection": "All complete articles in the specified split" if pool_limit is None else "First complete articles in shard/row order; pilot convenience sample",
                "document_pool_count": len(pool),
                "request_sampling_seed": config.get("request_seed", config["seed"]),
                "prompt_policy": "Raw continuation IDs, no chat template, no BOS/EOS insertion, no decode/re-encode",
                "arrival_policy": "One finite burst per workload; all requests admitted before first engine step",
                "sampling": {"temperature": 0, "ignore_eos": True, "seed": config["seed"]},
                "versions": {p: importlib.metadata.version(p) for p in ["transformers", "tokenizers", "pyarrow"]},
                "generator_sha256": sha256(Path(__file__).read_bytes())}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_frozen(args.output_dir / "requests.jsonl", raw_requests)
    write_frozen(args.output_dir / "manifest.json", json_bytes(manifest))
    print(f"Frozen {len(requests)} requests: {args.output_dir}; sha256={manifest['requests_sha256']}", flush=True)


if __name__ == "__main__":
    main()
