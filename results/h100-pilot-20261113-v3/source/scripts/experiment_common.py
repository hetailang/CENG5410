"""Small, CPU-only helpers shared by the reproducible H100 pilot."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_frozen(path, data):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace different frozen data: {path}")
    else:
        path.write_bytes(data)


def asset_record(name):
    record = json.loads((Path(os.environ["HF_HOME"]) / f"ceng5410/downloads/{name}.json").read_text())
    pinned = json.loads((ROOT / "configs/hf_assets.json").read_text())["assets"]
    expected = next(x for x in pinned if x["name"] == name)
    if (record["repo_id"], record["revision"]) != (expected["repo_id"], expected["revision"]):
        raise ValueError(f"{name} download record does not match pinned assets")
    return record


def kv_geometry(config, dtype="bfloat16"):
    if dtype not in {"bfloat16", "float16", "float32"}:
        raise ValueError("Only unquantized dense KV is supported")
    if config.get("use_sliding_window") or config.get("is_encoder_decoder"):
        raise ValueError("This predictor requires full decoder-only attention")
    if config.get("layer_types") and any(x != "full_attention" for x in config["layer_types"]):
        raise ValueError("Hybrid attention needs a different predictor")
    heads = config["num_attention_heads"]
    dim = config.get("head_dim", config["hidden_size"] // heads)
    geometry = {"layers": config["num_hidden_layers"],
                "kv_heads": config.get("num_key_value_heads", heads),
                "head_dim": dim, "bytes_per_element": 4 if dtype == "float32" else 2}
    if any(x <= 0 for x in geometry.values()):
        raise ValueError("Invalid model geometry")
    geometry["bytes_per_token"] = 2 * geometry["layers"] * geometry["kv_heads"] * dim * geometry["bytes_per_element"]
    return geometry


def allocation(lengths, block_size, bytes_per_token):
    if block_size <= 0 or bytes_per_token <= 0 or any(x < 0 for x in lengths):
        raise ValueError("Invalid allocation dimensions")
    blocks = sum((x + block_size - 1) // block_size for x in lengths)
    useful = sum(lengths) * bytes_per_token
    allocated = blocks * block_size * bytes_per_token
    return {"blocks": blocks, "useful_bytes": useful, "allocated_bytes": allocated,
            "waste_bytes": allocated - useful}


def final_kv_length(prompt_tokens, output_tokens):
    if prompt_tokens < 1 or output_tokens < 1:
        raise ValueError("Prompt and output must be nonempty")
    # The last emitted token is not fed back through the model.
    return prompt_tokens + output_tokens - 1


def load_trace(directory):
    directory = Path(directory)
    raw = (directory / "requests.jsonl").read_bytes()
    manifest = json.loads((directory / "manifest.json").read_text())
    if sha256(raw) != manifest["requests_sha256"]:
        raise ValueError("Request trace checksum mismatch")
    requests = [json.loads(line) for line in raw.splitlines()]
    if len({r["id"] for r in requests}) != len(requests):
        raise ValueError("Duplicate request IDs")
    if len(requests) != manifest["request_count"]:
        raise ValueError("Request count mismatch")
    for request in requests:
        ids = request["prompt_token_ids"]
        if len(ids) != request["prompt_tokens"] or sha256(json_bytes(ids)) != request["prompt_ids_sha256"]:
            raise ValueError(f"Corrupt token IDs: {request['id']}")
    return manifest, requests
