#!/usr/bin/env python3
"""Verify the checked-in result snapshot without GPU access or third-party packages."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "results/published-manifest.json").read_text())
    failures = []
    seen = set()
    for record in manifest["files"]:
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("results",):
            failures.append(f"Invalid result path: {relative}")
            continue
        if str(relative) in seen:
            failures.append(f"Duplicate path: {relative}")
            continue
        seen.add(str(relative))
        path = root / relative
        if not path.is_file():
            failures.append(f"Missing: {relative}")
            continue
        data = path.read_bytes()
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            failures.append(f"Changed: {relative}")
    if len(manifest["files"]) != manifest["file_count"]:
        failures.append("Manifest file count does not match")
    if sum(r["bytes"] for r in manifest["files"]) != manifest["total_bytes"]:
        failures.append("Manifest total size does not match")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Verified {len(seen)} published result files ({manifest['total_bytes']:,} bytes).")
    print("Snapshot integrity only; raw measurement audits are recorded separately.")


if __name__ == "__main__":
    main()
