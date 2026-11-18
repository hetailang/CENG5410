#!/usr/bin/env python3
"""Validate the experiment environment with a real CUDA operation."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import io
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def command_output(command):
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
        return {"returncode": result.returncode, "output": (result.stdout + result.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"returncode": -1, "output": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/environment.json")
    args = parser.parse_args()
    cache = ROOT / ".cache"
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    import torch
    import pyarrow.parquet as pq
    import pandas
    import scipy
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from transformers import AutoTokenizer
    from datasets import Dataset

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run from an execution context with access to the "
            "container's NVIDIA devices; restricted sandboxes may hide /dev/nvidia*."
        )
    properties = torch.cuda.get_device_properties(0)
    matrix = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
    product = matrix @ matrix
    torch.cuda.synchronize()
    assert torch.all(product == 64).item(), "BF16 CUDA matrix product failed"

    hf_home = Path(os.environ["HF_HOME"])
    records = hf_home / "ceng5410/downloads"
    model_record = json.loads((records / "model.json").read_text())
    dataset_record = json.loads((records / "dataset.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(model_record["snapshot_path"], local_files_only=True)
    text = "CENG5410: PagedAttention on H100."
    tokens = tokenizer.encode(text, add_special_tokens=False)
    assert tokenizer.decode(tokens) == text
    assert Dataset.from_dict({"text": [text]})[0]["text"] == text
    raw = Path(dataset_record["snapshot_path"]) / "wikitext-103-raw-v1"
    rows = {}
    for split in ["train", "validation", "test"]:
        files = sorted(raw.glob(f"{split}-*.parquet"))
        assert files, f"No {split} files"
        rows[split] = 0
        for path in files:
            parquet = pq.ParquetFile(path)
            assert parquet.schema_arrow.names == ["text"]
            assert next(parquet.iter_batches(batch_size=8)).num_rows > 0
            rows[split] += parquet.metadata.num_rows

    figure = Figure()
    FigureCanvasAgg(figure)
    figure.subplots().plot([0, 1], [0, 1])
    image_bytes = io.BytesIO()
    figure.savefig(image_bytes, format="png")
    assert image_bytes.getvalue().startswith(b"\x89PNG")

    names = ["torch", "vllm", "transformers", "tokenizers", "huggingface-hub",
             "datasets", "pyarrow", "numpy", "pandas", "scipy", "matplotlib",
             "triton", "flashinfer-python"]
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "packages": {name: importlib.metadata.version(name) for name in names},
        "torch_cuda": torch.version.cuda,
        "gpu": {"name": properties.name, "capability": list(torch.cuda.get_device_capability(0)),
                "total_memory_bytes": properties.total_memory, "visible_count": torch.cuda.device_count()},
        "nvidia_smi": command_output(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total", "--format=csv,noheader"]),
        "nvcc": command_output(["nvcc", "--version"]),
        "nsys": command_output(["nsys", "--version"]),
        "ncu": command_output(["ncu", "--version"]),
        "model_revision": model_record["revision"],
        "dataset_revision": dataset_record["revision"],
        "dataset_rows": rows,
        "checks": {"cuda_bf16_matmul": "passed", "local_tokenizer": "passed",
                   "parquet_sample_reads": "passed", "datasets_arrow": "passed",
                   "png_render": "passed"},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
