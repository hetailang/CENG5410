import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_common import allocation, final_kv_length, json_bytes, kv_geometry, load_trace, sha256
from prepare_workload import articles, make_requests, split_parquet_files
from run_h100_pilot import probe_workload


class ExperimentTests(unittest.TestCase):
    def test_gqa_counts_kv_heads_and_both_k_and_v(self):
        g = kv_geometry({"num_hidden_layers": 28, "num_attention_heads": 28,
                         "num_key_value_heads": 4, "hidden_size": 3584})
        self.assertEqual(g["bytes_per_token"], 57344)
        self.assertEqual(g["head_dim"], 128)

    def test_allocation_rounds_each_request_separately(self):
        a = allocation([0, 1, 15, 16, 17], 16, 2)
        self.assertEqual(a, {"blocks": 5, "useful_bytes": 98, "allocated_bytes": 160, "waste_bytes": 62})
        self.assertEqual(allocation([16, 32], 16, 2)["waste_bytes"], 0)
        with self.assertRaises(ValueError):
            allocation([-1], 16, 2)

    def test_last_output_is_not_materialized(self):
        self.assertEqual(final_kv_length(16, 1), 16)
        self.assertEqual(final_kv_length(16, 2), 17)
        self.assertEqual(allocation([final_kv_length(16, 1)], 16, 2)["blocks"], 1)

    def test_rejects_sliding_window(self):
        with self.assertRaises(ValueError):
            kv_geometry({"use_sliding_window": True})

    def test_nested_headings_do_not_split_documents(self):
        rows = ["", " = A = \n", "abc\n", " = = Detail = = \n", "def\n", " = B = \n", "xyz\n"]
        docs = list(articles(rows))
        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0]["row_start"], 1)
        self.assertEqual(docs[0]["row_end_exclusive"], 5)
        self.assertIn("Detail", docs[0]["text"])
        self.assertNotIn("xyz", docs[0]["text"])

    def test_trace_is_deterministic_and_within_one_document(self):
        config = {"seed": 5410, "requests_per_workload": 8, "workloads": ["short", "long", "mixed"],
                  "prompt_ranges": {"short": [2, 5], "long": [9, 13]}, "output_tokens": 8}
        pool = [{"title": "A", "ids": list(range(100, 120))}, {"title": "B", "ids": list(range(300, 320))}]
        first = make_requests(config, pool)
        self.assertEqual(json_bytes(first), json_bytes(make_requests(config, pool)))
        config["seed"] += 1
        self.assertNotEqual(json_bytes(first), json_bytes(make_requests(config, pool)))
        for r in first:
            self.assertEqual(len(r["prompt_token_ids"]), r["prompt_tokens"])
            self.assertTrue(all(x < 120 for x in r["prompt_token_ids"]) or all(x >= 300 for x in r["prompt_token_ids"]))

    def test_trace_checksum_detects_tampering(self):
        row = {"id": "one", "prompt_token_ids": [1, 2], "prompt_tokens": 2,
               "prompt_ids_sha256": sha256(json_bytes([1, 2]))}
        raw = json_bytes(row)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "requests.jsonl").write_bytes(raw)
            (directory / "manifest.json").write_text(json.dumps({"requests_sha256": sha256(raw), "request_count": 1}))
            self.assertEqual(load_trace(directory)[1], [row])
            (directory / "requests.jsonl").write_bytes(raw.replace(b'"one"', b'"two"'))
            with self.assertRaises(ValueError):
                load_trace(directory)

    def test_validation_reads_only_its_own_complete_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            names = ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet",
                     "validation-00000-of-00001.parquet", "test-00000-of-00001.parquet"]
            for name in names:
                (raw / name).touch()
            self.assertEqual([p.name for p in split_parquet_files(raw, "validation")], [names[2]])
            (raw / names[2]).unlink()
            with self.assertRaises(ValueError):
                split_parquet_files(raw, "validation")
            with self.assertRaises(ValueError):
                split_parquet_files(raw, "unknown")

    def test_request_sampling_seed_is_independent_of_engine_seed(self):
        config = {"seed": 5410, "request_seed": 5411, "requests_per_workload": 8,
                  "workloads": ["short"], "prompt_ranges": {"short": [2, 5]}, "output_tokens": 8}
        pool = [{"title": "A", "ids": list(range(100))}]
        first = make_requests(config, pool)
        config["seed"] += 1
        self.assertEqual(first, make_requests(config, pool))
        config["request_seed"] += 1
        self.assertNotEqual(first, make_requests(config, pool))

    def test_probe_forwards_scheduler_arguments_and_restores_hook(self):
        called = []
        def schedule(throttle_prefills=False):
            called.append(throttle_prefills)
            return SimpleNamespace(num_scheduled_tokens={"req": 1}, preempted_req_ids=None)
        blocks = [SimpleNamespace(is_null=False), SimpleNamespace(is_null=False)]
        pool = SimpleNamespace(num_gpu_blocks=10, get_num_free_blocks=lambda: 7)
        manager = SimpleNamespace(block_pool=pool, get_blocks=lambda _: SimpleNamespace(blocks=(blocks,)))
        scheduler = SimpleNamespace(schedule=schedule, kv_cache_manager=manager, waiting=[],
                                    running=[SimpleNamespace(request_id="req", num_computed_tokens=17)])
        def fake_burst(*args):
            scheduler.schedule(True)
            return {"requests": []}
        with patch("run_h100_pilot.burst", side_effect=fake_burst):
            probe = probe_workload(None, scheduler, [], 16, 2, "short", 5410)
        self.assertEqual(called, [True])
        self.assertIs(scheduler.schedule, schedule)
        self.assertEqual(probe["mismatched_steps"], 0)
        self.assertEqual(probe["snapshots"][0]["observed_allocated_bytes"], 64)
        with patch("run_h100_pilot.burst", side_effect=RuntimeError("failed GPU step")):
            with self.assertRaises(RuntimeError):
                probe_workload(None, scheduler, [], 16, 2, "short", 5410)
        self.assertIs(scheduler.schedule, schedule)


if __name__ == "__main__":
    unittest.main()
