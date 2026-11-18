from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_decode import classify_step
from analyze_online import window_state


class ProfilingTests(unittest.TestCase):
    def test_single_token_replay_is_not_new_decode(self):
        water = {}
        active = {"r": NS(num_computed_tokens=4, num_prompt_tokens=4)}
        self.assertEqual(classify_step({"r": 4}, active, water), "prefill_or_recompute")
        active["r"].num_computed_tokens = 5
        self.assertEqual(classify_step({"r": 1}, active, water), "decode")
        active["r"].num_computed_tokens = 4
        self.assertEqual(classify_step({"r": 4}, active, water), "prefill_or_recompute")
        active["r"].num_computed_tokens = 5
        self.assertEqual(classify_step({"r": 1}, active, water), "prefill_or_recompute")
        active["r"].num_computed_tokens = 6
        self.assertEqual(classify_step({"r": 1}, active, water), "decode")

    def test_one_token_prefill_tail_and_empty_step_are_excluded(self):
        active = {"r": NS(num_computed_tokens=4, num_prompt_tokens=4)}
        self.assertEqual(classify_step({"r": 1}, active, {}), "prefill_or_recompute")
        self.assertEqual(classify_step({}, {}, {}), "prefill_or_recompute")

    def test_mixed_prefill_and_decode_updates_both_high_water_marks(self):
        active = {"a": NS(num_computed_tokens=8, num_prompt_tokens=8),
                  "b": NS(num_computed_tokens=12, num_prompt_tokens=8)}
        water = {"a": 4, "b": 11}
        self.assertEqual(classify_step({"a": 4, "b": 1}, active, water), "prefill_or_recompute")
        self.assertEqual(water, {"a": 8, "b": 12})

    def test_state_weighting_clips_window_boundary_and_reports_idle_fraction(self):
        samples = [{"step_start_s": 8, "time_s": 12, "running": 4, "waiting": 2, "occupied_blocks_before_step": 4},
                   {"step_start_s": 20, "time_s": 22, "running": 8, "waiting": 0, "occupied_blocks_before_step": 8}]
        result = window_state(samples, 10, 30, 2**20)
        self.assertEqual(result["window_mean_running_during_steps"], 6)
        self.assertEqual(result["window_mean_waiting_during_steps"], 1)
        self.assertEqual(result["window_mean_kv_mib_during_steps"], 6)
        self.assertEqual(result["window_step_time_fraction"], .2)


if __name__ == "__main__":
    unittest.main()
