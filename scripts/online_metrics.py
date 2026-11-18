"""Frozen open-loop arrivals and metrics independent of the GPU implementation."""
import math
import random
import statistics


def arrivals(requests, rate, duration, seed):
    if rate <= 0 or duration <= 0 or not requests:
        raise ValueError("Positive rate, duration, and nonempty requests required")
    clock_rng, order_rng = random.Random(seed), random.Random(seed + 1)
    time_s, result, order = 0.0, [], []
    while True:
        time_s += clock_rng.expovariate(rate)
        if time_s >= duration:
            break
        if not order:
            order = list(requests)
            order_rng.shuffle(order)
        request = order.pop()
        result.append({"id": f"a{len(result):06d}", "source_id": request["id"], "arrival_s": time_s})
    return result


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    x = (len(values) - 1) * q
    lo, hi = math.floor(x), math.ceil(x)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


def backlog(rows, time_s):
    return sum(r["arrival_s"] <= time_s and (r.get("finished_s") is None or r["finished_s"] > time_s)
               for r in rows)


def summarize(rows, samples, start, end, elapsed):
    """Throughput uses a wall-clock window; latency uses its arrival cohort, incl. drain."""
    cohort = [r for r in rows if start <= r["arrival_s"] < end]
    done = [r for r in cohort if r.get("finished_s") is not None and r.get("failure") is None]
    ttft = [1000 * (r["token_times_s"][0] - r["arrival_s"]) for r in done]
    tpot = [1000 * (r["token_times_s"][-1] - r["token_times_s"][0]) / (len(r["token_times_s"]) - 1)
            for r in done if len(r["token_times_s"]) > 1]
    itl = [1000 * (b - a) for r in done for a, b in zip(r["token_times_s"], r["token_times_s"][1:])]
    all_done = [r for r in rows if r.get("finished_s") is not None]
    observed = sum(start <= t < end for r in rows for t in r["token_times_s"])
    completed = sum(start <= r["finished_s"] < end for r in all_done)
    grid = [start + i for i in range(math.floor(end - start))] + [end]
    depths = [backlog(rows, t) for t in grid]
    mean_x, mean_y = statistics.mean(grid), statistics.mean(depths)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(grid, depths)) / sum((x - mean_x)**2 for x in grid)
    late = [1000 * (r["admitted_s"] - r["arrival_s"]) for r in rows if r.get("admitted_s") is not None]
    active = [s for s in samples if start <= s["time_s"] < end]
    result = {
        "offered_requests": len(rows), "measurement_arrivals": len(cohort),
        "offered_rps_in_window": len(cohort) / (end - start),
        "window_output_tokens": observed, "window_output_tokens_per_s": observed / (end - start),
        "window_completed_requests": completed, "window_completed_rps": completed / (end - start),
        "backlog_start": depths[0], "backlog_end": depths[-1], "backlog_slope_rps": slope,
        "backlog_grid": [{"time_s": x, "outstanding": y} for x, y in zip(grid, depths)],
        "unfinished_at_arrival_stop": backlog(rows, end),
        "unfinished_after_drain": sum(r.get("finished_s") is None for r in rows),
        "failures": sum(r.get("failure") is not None for r in rows),
        "cohort_completed": len(done), "cohort_unfinished": len(cohort) - len(done),
        "all_output_tokens": sum(len(r["token_times_s"]) for r in rows),
        "elapsed_including_drain_s": elapsed, "drain_s": max(0, elapsed - end),
        "preemptions": sum(s["preemptions"] for s in samples),
        "window_preemptions": sum(s["preemptions"] for s in active),
        "peak_running": max((s["running"] for s in samples), default=0),
        "peak_waiting": max((s["waiting"] for s in samples), default=0),
        "peak_occupied_blocks": max((s["occupied_blocks_before_step"] for s in samples), default=0),
        "admission_lateness_p95_ms": percentile(late, .95),
        "admission_lateness_max_ms": max(late, default=0),
    }
    for name, values in [("ttft", ttft), ("tpot", tpot), ("itl", itl)]:
        result.update({f"{name}_mean_ms": statistics.mean(values) if values else None,
                       f"{name}_p95_ms": percentile(values, .95), f"{name}_p99_ms": percentile(values, .99)})
    return result
