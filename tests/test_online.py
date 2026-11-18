import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from online_metrics import arrivals, summarize
from run_online import plan_runs, stream


class FakeEngine:
    def __init__(self, output_tokens=2):
        self.now, self.active, self.admissions, self.output_tokens = 0., {}, [], output_tokens
        self.scheduler = NS(running=[], waiting=[], kv_cache_manager=NS(
            block_pool=NS(num_gpu_blocks=100, get_num_free_blocks=lambda: 99)))
        self.scheduler.schedule = lambda: NS(num_scheduled_tokens={k: 1 for k in self.active}, preempted_req_ids=[])

    def add_request(self, request_id, prompt, params):
        self.active[request_id] = 0
        self.admissions.append((request_id, self.now))

    def has_unfinished_requests(self):
        return bool(self.active)

    def abort_request(self, request_ids):
        for rid in request_ids:
            self.active.pop(rid)

    def step(self):
        self.scheduler.running = list(self.active)
        self.scheduler.schedule()
        self.now += 1
        out = []
        for rid in list(self.active):
            self.active[rid] += 1
            n = self.active[rid]
            finished = n == self.output_tokens
            out.append(NS(request_id=rid, finished=finished,
                          outputs=[NS(token_ids=[7]*n, finish_reason="length" if finished else None)],
                          metrics=NS(num_preemptions=0, scheduled_ts=0, queued_ts=0)))
            if finished:
                del self.active[rid]
        return out

    def sleep(self, delay):
        self.now += delay


class OnlineTests(unittest.TestCase):
    def test_arrivals_reproducible_balanced_and_rate_scaled(self):
        requests = [{"id": str(i)} for i in range(4)]
        low = arrivals(requests, 2, 20, 5412)
        self.assertEqual(low, arrivals(requests, 2, 20, 5412))
        high = arrivals(requests, 4, 20, 5412)
        self.assertTrue(all(e["arrival_s"] < 20 for e in high))
        for a, b in zip(low, high):
            self.assertEqual(a["arrival_s"], b["arrival_s"] * 2)
            self.assertEqual(a["source_id"], b["source_id"])
        self.assertEqual(len({e["source_id"] for e in low[:4]}), 4)

    def test_arrivals_continue_before_completion_and_include_lateness(self):
        engine = FakeEngine()
        events = [{"id": str(i), "source_id": "s", "arrival_s": t} for i, t in enumerate([0, .25, .4])]
        raw = stream(engine, engine.scheduler, [{"id": "s", "prompt_tokens": 1, "prompt_token_ids": [1], "output_tokens": 2}],
                     events, {"arrival_duration_s": 2, "measurement_start_s": 0, "max_drain_s": 5}, "x", 1,
                     clock=lambda: engine.now, sleep=engine.sleep, params=object())
        self.assertEqual([a[1] for a in engine.admissions], [0, 1, 1])
        self.assertEqual(raw["requests"][0]["finished_s"], 2)
        self.assertEqual(raw["requests"][1]["token_times_s"][0] - .25, 1.75)
        self.assertEqual(raw["metrics"]["window_output_tokens"], 1)
        self.assertEqual(raw["metrics"]["window_completed_requests"], 0)
        self.assertEqual(raw["metrics"]["unfinished_at_arrival_stop"], 2)
        self.assertEqual(raw["metrics"]["unfinished_after_drain"], 0)
        self.assertEqual(raw["scheduled_tokens"], 6)
        self.assertEqual(raw["recomputed_tokens"], 0)

    def test_drain_timeout_preserves_censored_requests(self):
        engine = FakeEngine(output_tokens=10)
        raw = stream(engine, engine.scheduler, [{"id": "s", "prompt_tokens": 1, "prompt_token_ids": [1], "output_tokens": 10}],
                     [{"id": "0", "source_id": "s", "arrival_s": 0}],
                     {"arrival_duration_s": 1, "measurement_start_s": 0, "max_drain_s": 1}, "x", 1,
                     clock=lambda: engine.now, sleep=engine.sleep, params=object())
        self.assertEqual(raw["metrics"]["unfinished_after_drain"], 1)
        self.assertEqual(raw["metrics"]["cohort_unfinished"], 1)
        self.assertIsNone(raw["metrics"]["ttft_mean_ms"])
        self.assertFalse(engine.has_unfinished_requests())
        self.assertNotIn("recomputed_tokens", raw)

    def test_full_matrix_has_three_independent_repetitions(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/online.json").read_text())
        plan = plan_runs(cfg, "online")
        self.assertEqual(len(plan), 54)
        self.assertEqual(len({p["run_id"] for p in plan}), 54)
        for repeat in range(3):
            rows = [p for p in plan if p["process_repeat"] == repeat]
            self.assertEqual(len({(p["workload"], p["regime"], p["block_size"]) for p in rows}), 18)
            self.assertTrue(all(set(p["load_order"]) == {"low", "high"} for p in rows))


if __name__ == "__main__":
    unittest.main()
