#!/usr/bin/env python3
"""Optional local scratch copies to avoid repeated shared-filesystem startup I/O."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from experiment_common import ROOT, asset_record, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    target = args.output_dir.resolve()
    if (target / "stage.json").exists():
        print(f"Existing stage: {target / 'stage.json'}", flush=True)
        return
    target.mkdir(parents=True, exist_ok=False)
    print("Copying project Python and dependencies to local scratch", flush=True)
    python_home = (ROOT / ".venv/bin/python").resolve().parents[1]
    subprocess.run(["cp", "-a", "--no-preserve=ownership", str(python_home), str(target / "python")], check=True)
    subprocess.run(["cp", "-a", "--no-preserve=ownership", str(ROOT / ".venv"), str(target / ".venv")], check=True)
    python = target / ".venv/bin/python"
    python.unlink()
    python.symlink_to(target / "python/bin/python3.11")
    cfg = target / ".venv/pyvenv.cfg"
    cfg.write_text("\n".join(f"home = {target / 'python/bin'}" if line.startswith("home = ") else line
                             for line in cfg.read_text().splitlines()) + "\n")
    record = asset_record("model")
    destination = target / "model"
    destination.mkdir()
    pinned = next(a for a in json.loads((ROOT / "configs/hf_assets.json").read_text())["assets"] if a["name"] == "model")
    verified = {}
    for item in pinned["files"]:
        source = Path(record["snapshot_path"]) / item["path"]
        copied = destination / item["path"]
        copied.parent.mkdir(parents=True, exist_ok=True)
        print(f"Copying and verifying {item['path']}", flush=True)
        subprocess.run(["cp", "-L", "--preserve=timestamps", str(source), str(copied)], check=True)
        if copied.stat().st_size != item["size"]:
            raise ValueError(f"Size mismatch: {copied}")
        if "sha256" in item:
            with copied.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if digest != item["sha256"]:
                raise ValueError(f"Checksum mismatch: {copied}")
        else:
            raw = copied.read_bytes()
            digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
            if digest != item["git_blob_sha1"]:
                raise ValueError(f"Git blob mismatch: {copied}")
        verified[item["path"]] = digest
    code = "import importlib.metadata as m,json,sys; print(json.dumps({'python':sys.version,'packages':{d.metadata['Name'].lower():d.version for d in m.distributions()}},sort_keys=True))"
    original = json.loads(subprocess.check_output([str(ROOT / ".venv/bin/python"), "-c", code], text=True))
    local = json.loads(subprocess.check_output([str(python), "-c", code], text=True))
    if original != local:
        raise ValueError("Staged Python/package inventory differs")
    write_json(target / "stage.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
               "worker_python": str(python), "model_snapshot": str(destination),
               "model_revision": record["revision"], "verified_model_files": verified,
               "inventory": local, "lock_sha256": sha256((ROOT / "requirements-gpu.lock.txt").read_bytes()),
               "note": "Local scratch copies for startup only; canonical model remains in HF_HOME. No package upgrades."})
    print(f"Verified runtime stage: {target / 'stage.json'}", flush=True)


if __name__ == "__main__":
    main()
