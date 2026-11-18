import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pressure_metrics import replayed_tokens, ScheduleCounters
from run_pressure_sweep import make_plan


class PressureTests(unittest.TestCase):
    def test_recomputed_positions_across_chunked_replay(self):
        def snap(end, count):
            return {"requests": [{"id": "a", "target_kv_tokens": end, "scheduled_tokens": count}]}
        # Compute 8 tokens, preempt, replay 4 then 4, and compute 2 fresh tokens.
        result = replayed_tokens([snap(8, 8), snap(4, 4), snap(8, 4), snap(10, 2)])
        self.assertEqual(result, {"scheduled_tokens": 18, "recomputed_tokens": 8, "unique_token_positions": 10})

    def test_interval_that_crosses_previous_high_water(self):
        result = replayed_tokens([
            {"requests": [{"id": "a", "target_kv_tokens": 8, "scheduled_tokens": 8}]},
            {"requests": [{"id": "a", "target_kv_tokens": 12, "scheduled_tokens": 12}]}])
        self.assertEqual(result["recomputed_tokens"], 8)
        self.assertEqual(result["scheduled_tokens"], result["unique_token_positions"] + result["recomputed_tokens"])

    def test_same_positions_in_distinct_requests_are_not_replays(self):
        result = replayed_tokens([{"requests": [
            {"id": x, "target_kv_tokens": 16, "scheduled_tokens": 16} for x in ["a", "b"]]}])
        self.assertEqual(result["recomputed_tokens"], 0)
        self.assertEqual(result["unique_token_positions"], 32)

    def test_counters_restore_scheduler_on_failure(self):
        called = []
        def schedule(flag):
            called.append(flag)
            return SimpleNamespace(num_scheduled_tokens={"a": 3, "b": 5}, preempted_req_ids={"c"})
        pool = SimpleNamespace(num_gpu_blocks=10, get_num_free_blocks=lambda: 6)
        scheduler = SimpleNamespace(schedule=schedule, running=[1, 2], waiting=[3],
                                    kv_cache_manager=SimpleNamespace(block_pool=pool))
        with self.assertRaises(RuntimeError):
            with ScheduleCounters(scheduler) as counter:
                scheduler.schedule(True)
                self.assertEqual(counter.scheduled_tokens, 8)
                self.assertEqual(counter.preemptions, 1)
                self.assertEqual(counter.latest["occupied_blocks_before_step"], 3)
                raise RuntimeError("GPU error")
        self.assertIs(scheduler.schedule, schedule)
        self.assertEqual(called, [True])

    def test_plan_covers_matrix_once_per_independent_repeat(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "configs/pressure_sweep.json").read_text())
        plan = make_plan(config)
        self.assertEqual(len(plan), 81)
        self.assertEqual(len({x["run_id"] for x in plan}), 81)
        self.assertTrue(all(x["regime"] == "critical" and x["process_repeat"] == 0 for x in plan[:9]))
        for repeat in range(3):
            subset = [x for x in plan if x["process_repeat"] == repeat]
            self.assertEqual(len(subset), 27)
            self.assertEqual(len({(x["workload"], x["regime"], x["block_size"]) for x in subset}), 27)
        self.assertEqual(plan, make_plan(config))
        config["seed"] += 1
        self.assertNotEqual(plan, make_plan(config))
        self.assertEqual(len(make_plan(config, "critical")), 9)


if __name__ == "__main__":
    unittest.main()
