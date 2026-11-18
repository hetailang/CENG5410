#!/usr/bin/env python3
"""Start a temporary local vLLM server, generate text, check metrics, then stop it."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--eager", action="store_true", help="Disable compilation/CUDA graphs for diagnostics")
    parser.add_argument("--startup-timeout", type=int, default=1200)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/smoke-vllm")
    args = parser.parse_args()
    if args.block_size < 1 or args.startup_timeout < 1:
        parser.error("Block size and startup timeout must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # A failed rerun must not leave a previous successful result in place.
    for name in ["report.json", "metrics.prom"]:
        (args.output_dir / name).unlink(missing_ok=True)
    record = json.loads((Path(os.environ["HF_HOME"]) / "ceng5410/downloads/model.json").read_text())
    model = record["snapshot_path"]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    # Local health checks must not go through the caller's HTTP/SOCKS proxy.
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    environment = os.environ.copy()
    for key, value in {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
        "VLLM_CACHE_ROOT": str(ROOT / ".cache/vllm"),
        "TRITON_CACHE_DIR": str(ROOT / ".cache/triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(ROOT / ".cache/torchinductor"),
        "FLASHINFER_WORKSPACE_BASE": str(ROOT),
    }.items():
        environment[key] = value
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model, "--served-model-name", "ceng5410-smoke",
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--tensor-parallel-size", "1",
        "--max-model-len", "2048", "--max-num-seqs", "8",
        "--max-num-batched-tokens", "2048",
        "--attention-backend", "FLASH_ATTN",
        "--attention-config.flash_attn_version", "3",
        "--block-size", str(args.block_size),
        "--kv-cache-memory-bytes", str(2 * 1024**3),
        "--no-enable-prefix-caching",
    ]
    if args.eager:
        command.append("--enforce-eager")
    log_path = args.output_dir / "server.log"
    print(f"Starting local server with block size {args.block_size}. Log: {log_path}", flush=True)
    process = None
    try:
        with log_path.open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       env=environment, cwd=ROOT, start_new_session=True)
            deadline = time.monotonic() + args.startup_timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited with code {process.returncode}")
                try:
                    with client.open(base_url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Server did not become ready")
                time.sleep(1)
            print("Server healthy. Checking generated output and /metrics.", flush=True)
            responses = []
            for question, expected in [("What is the capital of France? Answer briefly.", "Paris"),
                                       ("What is 2 + 2? Answer with the number only.", "4")]:
                prompt_ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": question}],
                    tokenize=True, add_generation_prompt=True, return_dict=False,
                )
                payload = {"model": "ceng5410-smoke", "prompt": prompt_ids,
                           "max_tokens": 32, "temperature": 0, "ignore_eos": True}
                request = urllib.request.Request(base_url + "/v1/completions",
                    data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                with client.open(request, timeout=180) as response:
                    result = json.load(response)
                assert result["usage"]["prompt_tokens"] == len(prompt_ids)
                assert result["usage"]["completion_tokens"] == 32
                assert expected.lower() in result["choices"][0]["text"].lower()
                responses.append({"question": question, "response": result})
            with client.open(base_url + "/metrics", timeout=10) as response:
                metrics = response.read().decode()
            assert "vllm:" in metrics, "vLLM metrics missing"
            server_log = log_path.read_text(errors="replace")
            assert "Using FlashAttention version 3" in server_log, "FlashAttention 3 was not confirmed"
            if not args.eager:
                assert "Graph capturing finished" in server_log, "CUDA graph capture was not confirmed"
            (args.output_dir / "metrics.prom").write_text(metrics)
            report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
                      "model_revision": record["revision"], "command": command,
                      "block_size": args.block_size, "enforce_eager": args.eager,
                      "backend_requested": "FLASH_ATTN", "flash_attention_version_requested": 3,
                      "flash_attention_3_observed": True,
                      "cuda_graph_capture": "disabled" if args.eager else "passed",
                      "kv_cache_memory_bytes": 2 * 1024**3,
                      "cache_environment": {key: environment[key] for key in [
                          "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                          "FLASHINFER_WORKSPACE_BASE"]},
                      "responses": responses, "metrics_endpoint": "passed", "status": "passed"}
            (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"PASS: both requests generated 32 tokens; /metrics available. Report: {args.output_dir / 'report.json'}", flush=True)
    except Exception:
        if log_path.exists():
            print("\nServer log tail:\n" + "\n".join(log_path.read_text(errors="replace").splitlines()[-50:]),
                  file=sys.stderr)
        raise
    finally:
        if process is not None:
            # Let the API server shut down its workers before signalling the
            # remaining process group; killing both at once creates engine errors.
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


if __name__ == "__main__":
    main()
