"""Allocation/work accounting for synchronous, non-speculative dense attention."""

class ScheduleCounters:
    """Collect scalars at the scheduling boundary, identically in every timing run."""
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.latest = None
        self.scheduled_tokens = 0
        self.preemptions = 0

    def __enter__(self):
        self.original = self.scheduler.schedule
        def observe(*args, **kwargs):
            output = self.original(*args, **kwargs)
            pool = self.scheduler.kv_cache_manager.block_pool
            tokens = sum(output.num_scheduled_tokens.values())
            preemptions = len(output.preempted_req_ids or ())
            self.latest = {"running": len(self.scheduler.running), "waiting": len(self.scheduler.waiting),
                           "occupied_blocks_before_step": pool.num_gpu_blocks - 1 - pool.get_num_free_blocks(),
                           "scheduled_tokens": tokens, "preemptions": preemptions}
            self.scheduled_tokens += tokens
            self.preemptions += preemptions
            return output
        self.scheduler.schedule = observe
        return self

    def __exit__(self, *exc):
        self.scheduler.schedule = self.original


def replayed_tokens(snapshots):
    """Count repeated token positions, including replay split across prefill chunks."""
    high_water = {}
    repeated = total = 0
    for snapshot in snapshots:
        for request in snapshot["requests"]:
            count = request["scheduled_tokens"]
            end = request["target_kv_tokens"]
            start = end - count
            if count < 0 or start < 0:
                raise ValueError("Invalid scheduled token interval")
            previous = high_water.get(request["id"], 0)
            repeated += max(0, min(end, previous) - start)
            total += count
            high_water[request["id"]] = max(previous, end)
    return {"scheduled_tokens": total, "recomputed_tokens": repeated,
            "unique_token_positions": sum(high_water.values())}


def weighted_state(samples, field):
    duration = sum(s["step_duration_s"] for s in samples)
    return sum(s[field] * s["step_duration_s"] for s in samples) / duration if duration else 0.0
