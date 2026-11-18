"""Independent post-run audit of the frozen pressure experiment's raw records."""
import collections
import hashlib
import json
import math
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("--trace-dir", type=Path)
parser.add_argument("--check-current-source", action="store_true")
parser.add_argument("--partial", action="store_true")
parser.add_argument("--output", type=Path, help="Alternate output path when auditing historical results")
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
directory = args.directory.resolve()
partial = args.partial
read = lambda path: json.loads(path.read_text())
digest = lambda data: hashlib.sha256(data).hexdigest()
inventory = read(directory / 'experiment.json')
assert partial or inventory['status'] == 'passed'
trace_bytes = (directory / 'requests.jsonl').read_bytes()
assert digest(trace_bytes) == inventory['trace_sha256']
if args.trace_dir:
    assert trace_bytes == (args.trace_dir / 'requests.jsonl').read_bytes()
trace = [json.loads(line) for line in trace_bytes.splitlines()]
for source, expected_hash in inventory['source_sha256'].items():
    if args.check_current_source:
        assert digest((root / source).read_bytes()) == expected_hash, source
    assert digest((directory / 'source' / source).read_bytes()) == expected_hash, source
plan = {r['run_id']: r for r in inventory['plan']}
runs = [r for r in inventory['runs'] if r['status'] == 'passed']
assert len({r['run_id'] for r in runs}) == len(runs)
assert partial or {r['run_id'] for r in runs} == set(plan)
gpu_uuid = inventory['gpu_before'].split(',')[1].strip()
pids = set()
condition_hashes = collections.defaultdict(lambda: collections.defaultdict(set))
condition_counts = collections.defaultdict(set)
conditions = collections.Counter()
checked_steps = timed_requests = timed_tokens = timed_preemptions = timed_recomputed = 0
versions = None
reference_settings = None
for entry in runs:
    for key, value in plan[entry['run_id']].items():
        assert entry[key] == value, (entry['run_id'], key)
    assert entry['returncode'] == 0 and entry['backend_and_graphs_verified']
    path = directory / entry['path']
    report = read(path / 'report.json')
    assert report['status'] == 'passed'
    assert report['trace_sha256'] == inventory['trace_sha256']
    assert report['gpu'].split(',')[1].strip() == gpu_uuid
    assert report['process_id'] not in pids
    pids.add(report['process_id'])
    settings = dict(report['settings'])
    block = settings.pop('block_size')
    budget = settings.pop('kv_cache_memory_bytes')
    assert block == entry['block_size'] and budget == entry['kv_cache_memory_bytes']
    if reference_settings is None:
        reference_settings, versions = settings, report['versions']
    assert settings == reference_settings and report['versions'] == versions
    assert report['geometry']['bytes_per_token'] == 57344
    pool = budget // (block * 57344)
    usable = pool - 1
    assert report['pool_blocks'] == pool and report['reserved_null_blocks'] == 1
    assert report['usable_blocks'] == usable == report['free_blocks_after_runs']
    workload = entry['workload']
    expected = {r['id']: r for r in trace if r['workload'] == workload}
    intrinsic = sum(r['prompt_tokens'] + r['output_tokens'] - 1 for r in expected.values())
    condition = (workload, entry['regime'], block)
    conditions[condition] += 1
    probe = read(path / f'probe-{workload}.json')
    assert probe['mismatched_steps'] == 0
    positions = collections.defaultdict(set)
    scheduled = 0
    for snapshot in probe['snapshots']:
        blocks = useful = 0
        for request in snapshot['requests']:
            target, count = request['target_kv_tokens'], request['scheduled_tokens']
            assert 0 <= count <= target
            nblocks = (target + block - 1) // block
            assert request['observed_blocks'] == request['predicted_blocks'] == nblocks
            blocks += nblocks
            useful += target * 57344
            positions[request['id']].update(range(target - count, target))
            scheduled += count
        allocated = blocks * block * 57344
        assert snapshot['observed_blocks'] == blocks <= usable
        assert snapshot['observed_allocated_bytes'] == allocated
        assert snapshot['predicted'] == dict(blocks=blocks, useful_bytes=useful,
                                             allocated_bytes=allocated, waste_bytes=allocated-useful)
        checked_steps += 1
    unique = sum(len(value) for value in positions.values())
    assert unique == intrinsic and len(positions) == len(expected)
    for name, value in positions.items():
        request_id = name.split(':', 1)[1].rsplit('-', 1)[0]
        length = expected[request_id]['prompt_tokens'] + expected[request_id]['output_tokens'] - 1
        assert value == set(range(length))
    account = probe['work_accounting']
    assert account['scheduled_tokens'] == scheduled
    assert account['unique_token_positions'] == unique
    assert account['recomputed_tokens'] == scheduled - unique
    for repeat in range(entry['timing_repetitions']):
        timing = read(path / f'timing-{repeat}-{workload}.json')
        assert timing['unfinished'] == 0
        assert len(timing['requests']) == len(expected)
        assert {r['id'] for r in timing['requests']} == set(expected)
        tokens = 0
        for request in timing['requests']:
            spec = expected[request['id']]
            assert request['prompt_tokens'] == spec['prompt_tokens']
            assert request['finish_reason'] == 'length'
            output = request['output_token_ids']
            assert len(output) == request['observed_tokens'] == spec['output_tokens']
            checksum = digest((json.dumps(output, separators=(',', ':')) + '\n').encode())
            assert checksum == request['output_ids_sha256']
            condition_hashes[condition][request['id']].add(checksum)
            tokens += len(output)
        samples = timing['step_samples']
        executed = sum(s['scheduled_tokens'] for s in samples)
        preemptions = sum(s['preemptions'] for s in samples)
        assert timing['preemptions'] == preemptions == sum(r['preemptions'] for r in timing['requests'])
        assert timing['scheduled_tokens'] == executed
        assert timing['intrinsic_tokens'] == intrinsic
        assert timing['recomputed_tokens'] == executed - intrinsic >= 0
        assert math.isclose(timing['output_tokens_per_s'], tokens / timing['duration_s'], rel_tol=1e-12)
        assert all(0 <= s['occupied_blocks_before_step'] <= usable for s in samples)
        assert all(0 <= s['occupied_blocks_after_step'] <= usable for s in samples)
        condition_counts[condition].add((preemptions, executed - intrinsic))
        timed_requests += len(timing['requests'])
        timed_tokens += tokens
        timed_preemptions += preemptions
        timed_recomputed += executed - intrinsic
expected_conditions = collections.Counter((r['workload'], r['regime'], r['block_size']) for r in plan.values())
assert partial or conditions == expected_conditions
verification = dict(status='partial' if partial else 'passed', independent_processes=len(runs),
    conditions=len(conditions), timed_requests=timed_requests, timed_output_tokens=timed_tokens,
    allocator_steps_independently_recomputed=checked_steps, probe_replay_check='explicit token-position sets',
    timed_preemptions=timed_preemptions, timed_recomputed_tokens=timed_recomputed,
    same_condition_output_hash_variants=[dict(condition=k, request=q, variants=len(h))
        for k, qs in condition_hashes.items() for q, h in qs.items() if len(h) > 1],
    conditions_with_variable_preemption_or_recompute_counts=[k for k,v in condition_counts.items() if len(v)>1],
    all_final_kv_pools_fully_free=True, archived_source_hashes_match=True,
    current_sources_checked=args.check_current_source, trace_reference_checked=str(args.trace_dir) if args.trace_dir else None,
    trace_sha256=inventory['trace_sha256'], gpu_uuid=gpu_uuid, versions=versions,
    verifier_sha256=digest(Path(__file__).read_bytes()))
output = args.output or directory / ('verification-partial.json' if partial else 'verification.json')
output.write_text(json.dumps(verification, indent=2) + '\n')
print(json.dumps(verification, indent=2))
