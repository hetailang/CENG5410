#!/usr/bin/env python3
"""Download the pinned experiment inputs into the current HF_HOME."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
import time


DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "configs/hf_assets.json"


def load_manifest(path):
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema")
    assets = manifest["assets"]
    if {asset["name"] for asset in assets} != {"model", "dataset"} or len(assets) != 2:
        raise ValueError("Manifest must contain one model and one dataset")
    for asset in assets:
        if asset["repo_type"] not in {"model", "dataset"}:
            raise ValueError("Invalid repository type")
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", asset["repo_id"]):
            raise ValueError("Invalid repository ID")
        if not re.fullmatch(r"[0-9a-f]{40}", asset["revision"]):
            raise ValueError("Each revision must be a full immutable commit SHA")
        if not asset["files"]:
            raise ValueError("Empty file selection")
        paths = set()
        for entry in asset["files"]:
            file_path = PurePosixPath(entry["path"])
            if (file_path.is_absolute() or ".." in file_path.parts
                    or not file_path.parts or entry["path"] in paths):
                raise ValueError(f"Invalid or duplicate file path: {entry['path']}")
            paths.add(entry["path"])
            if not isinstance(entry["size"], int) or entry["size"] < 0:
                raise ValueError("Invalid file size")
            key, length = ("sha256", 64) if "sha256" in entry else ("git_blob_sha1", 40)
            if not re.fullmatch(rf"[0-9a-f]{{{length}}}", entry.get(key, "")):
                raise ValueError(f"Missing or invalid checksum: {entry['path']}")
    return assets


def snapshot_path(cache_dir, asset):
    folder = f"{asset['repo_type']}s--{asset['repo_id'].replace('/', '--')}"
    return cache_dir / folder / "snapshots" / asset["revision"]


def file_digest(path, entry):
    if "sha256" in entry:
        digest = hashlib.sha256()
        expected = entry["sha256"]
    else:
        digest = hashlib.sha1()
        digest.update(f"blob {entry['size']}\0".encode())
        expected = entry["git_blob_sha1"]
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def inspect_files(snapshot, asset, verify_hashes=False):
    problems = []
    for entry in asset["files"]:
        path = snapshot / entry["path"]
        if not path.is_file():
            problems.append((entry, "missing"))
        elif path.stat().st_size != entry["size"]:
            problems.append((entry, "size mismatch"))
        elif verify_hashes and not file_digest(path, entry):
            problems.append((entry, "checksum mismatch"))
    return problems


def save_record(hf_home, asset, snapshot, verify_hashes):
    record_dir = hf_home / "ceng5410" / "downloads"
    record_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_id": asset["repo_id"],
        "repo_type": asset["repo_type"],
        "revision": asset["revision"],
        "snapshot_path": str(snapshot),
        "total_bytes": sum(entry["size"] for entry in asset["files"]),
        "verification": "checksums" if verify_hashes else "file_sizes",
        "files": asset["files"],
    }
    with tempfile.NamedTemporaryFile(mode="w", dir=record_dir, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(record, stream, indent=2)
        stream.write("\n")
    try:
        temporary.replace(record_dir / f"{asset['name']}.json")
    finally:
        temporary.unlink(missing_ok=True)


def download(asset, cache_dir, workers, attempts, missing_paths):
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("Install requirements-download.txt first") from exc
    for attempt in range(1, attempts + 1):
        try:
            snapshot_download(
                repo_id=asset["repo_id"],
                repo_type=asset["repo_type"],
                revision=asset["revision"],
                cache_dir=str(cache_dir),
                allow_patterns=missing_paths,
                max_workers=workers,
                etag_timeout=30,
            )
            return
        except Exception:
            if attempt == attempts:
                raise
            delay = min(2 ** attempt, 30)
            print(f"Download interrupted; retry {attempt + 1}/{attempts} in {delay}s.", flush=True)
            time.sleep(delay)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["all", "model", "dataset"], default="all")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Show the local download plan; no network or writes")
    mode.add_argument("--check", action="store_true", help="Check cached files only; no network or writes")
    parser.add_argument("--verify-hashes", action="store_true", help="Also verify SHA-256 / Git blob SHA-1 (reads every file)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.attempts < 1:
        parser.error("--workers and --attempts must be positive")
    if not os.environ.get("HF_HOME", "").strip():
        parser.error("HF_HOME is not set; export HF_HOME=/path/to/huggingface first")

    hf_home = Path(os.environ["HF_HOME"]).expanduser().resolve()
    cache_dir = hf_home / "hub"
    assets = [asset for asset in load_manifest(args.manifest)
              if args.only == "all" or asset["name"] == args.only]
    print(f"HF_HOME: {hf_home}\nHub cache: {cache_dir}", flush=True)
    failed = False
    for asset in assets:
        snapshot = snapshot_path(cache_dir, asset)
        total = sum(entry["size"] for entry in asset["files"])
        print(f"\n[{asset['name']}] {asset['repo_id']} @ {asset['revision']}", flush=True)
        print(f"{len(asset['files'])} files; {total / 2**30:.3f} GiB\nSnapshot: {snapshot}", flush=True)
        problems = inspect_files(snapshot, asset, args.verify_hashes)
        for entry, reason in problems:
            print(f"  {reason}: {entry['path']}", flush=True)

        if args.dry_run or args.check:
            print("OK" if not problems else f"{len(problems)} file(s) need attention.", flush=True)
            failed |= bool(problems)
            continue

        corrupt = [entry["path"] for entry, reason in problems if reason != "missing"]
        if corrupt:
            raise RuntimeError(
                "Existing cached files failed verification. Shared cache was not modified: "
                + ", ".join(corrupt)
            )
        if problems:
            cache_dir.mkdir(parents=True, exist_ok=True)
            needed = sum(entry["size"] for entry, _ in problems)
            if shutil.disk_usage(cache_dir).free < needed + 512 * 1024**2:
                raise RuntimeError(f"Insufficient disk space; need approximately {needed / 2**30:.2f} GiB plus 512 MiB")
            download(asset, cache_dir, args.workers, args.attempts,
                     [entry["path"] for entry, _ in problems])
            problems = inspect_files(snapshot, asset, args.verify_hashes)
            if problems:
                raise RuntimeError("Post-download verification failed: " + str(
                    [(entry["path"], reason) for entry, reason in problems]
                ))
        save_record(hf_home, asset, snapshot, args.verify_hashes)
        print("OK: " + ("checksums verified" if args.verify_hashes else "file sizes verified"), flush=True)

    return 1 if args.check and failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command to reuse completed files and resume supported transfers.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
