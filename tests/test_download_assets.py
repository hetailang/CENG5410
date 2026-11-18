import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/download_assets.py"
spec = importlib.util.spec_from_file_location("download_assets", SCRIPT)
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


class DownloadAssetsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.hf_home = self.root / "hf"
        self.assets = []
        for kind in ["model", "dataset"]:
            content = kind.encode()
            checksum = ({"sha256": hashlib.sha256(content).hexdigest()}
                        if kind == "model" else
                        {"git_blob_sha1": hashlib.sha1(
                            f"blob {len(content)}\0".encode() + content).hexdigest()})
            self.assets.append({
                "name": kind, "repo_type": kind, "repo_id": f"example/{kind}",
                "revision": "a" * 40,
                "files": [{"path": "sample", "size": len(content), **checksum}],
            })
        self.manifest = self.root / "assets.json"
        self.manifest.write_text(json.dumps({"schema_version": 1, "assets": self.assets}))
        self.env = patch.dict(os.environ, {"HF_HOME": str(self.hf_home)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def invoke(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return downloader.main(["--manifest", str(self.manifest), *args])

    def populate(self, asset):
        snapshot = downloader.snapshot_path(self.hf_home / "hub", asset)
        snapshot.mkdir(parents=True)
        (snapshot / "sample").write_bytes(asset["name"].encode())
        return snapshot

    def test_dry_run_does_not_create_cache(self):
        self.assertEqual(self.invoke("--dry-run"), 0)
        self.assertFalse(self.hf_home.exists())

    def test_check_missing_files_fails_without_writes(self):
        self.assertEqual(self.invoke("--check"), 1)
        self.assertFalse(self.hf_home.exists())

    def test_only_dataset_checks_selected_asset(self):
        self.populate(self.assets[1])
        self.assertEqual(self.invoke("--only", "dataset", "--check", "--verify-hashes"), 0)
        self.assertEqual(self.invoke("--check"), 1)

    def test_same_size_corruption_is_detected_without_modifying_shared_cache(self):
        snapshot = self.populate(self.assets[0])
        path = snapshot / "sample"
        path.write_bytes(b"wrong")
        self.assertEqual(self.invoke("--only", "model", "--check", "--verify-hashes"), 1)
        with self.assertRaisesRegex(RuntimeError, "Shared cache was not modified"):
            self.invoke("--only", "model", "--verify-hashes")
        self.assertEqual(path.read_bytes(), b"wrong")

    def test_completed_cache_needs_no_network_and_records_pinned_paths(self):
        for asset in self.assets:
            self.populate(asset)
        with patch.object(downloader, "download", side_effect=AssertionError("Unexpected download")):
            self.assertEqual(self.invoke("--verify-hashes"), 0)
        record = json.loads((self.hf_home / "ceng5410/downloads/model.json").read_text())
        self.assertEqual(record["verification"], "checksums")
        self.assertEqual(record["revision"], "a" * 40)

    def test_download_verification_rejects_missing_files(self):
        with patch.object(downloader, "download", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Post-download verification failed"):
                self.invoke("--only", "model")
        self.assertFalse((self.hf_home / "ceng5410/downloads/model.json").exists())


if __name__ == "__main__":
    unittest.main()
