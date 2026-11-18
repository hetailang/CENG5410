#!/usr/bin/env python3
"""Audit completed decode captures and compare identical ordered context vectors."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

from experiment_common import sha256, write_json


def state_key(step):
    return step['scheduled_requests'], tuple(step['context_lengths'])


def kernel_shape(step):
    return {name: (v['calls'], sorted(map(tuple, v['grid_block_shapes'])))
            for name, v in step['attention_kernels'].items()}


def main(directory):
    experiment = json.loads((directory / 'experiment.json').read_text())
    assert experiment['status'] == 'passed'
    assert len(experiment['plan']) == len(experiment['runs']) == 9
    assert {r['run_id'] for r in experiment['plan']} == {r['run_id'] for r in experiment['runs']}
    for name, expected in experiment['source_sha256'].items():
        assert sha256((directory / 'source' / name).read_bytes()) == expected, name
    assert sha256((directory / 'requests.jsonl').read_bytes()) == experiment['trace_sha256']
    inputs, records, rows = {}, {}, []
    for run in experiment['runs']:
        assert run['status'] == 'passed'
        path = directory / run['path'] / 'kernel-analysis.json'
        inputs[str(path.relative_to(directory))] = sha256(path.read_bytes())
        data = json.loads(path.read_text())
        assert data['status'] == 'passed' and data['unmatched_kernels'] == 0
        assert data['trace_sha256'] == experiment['trace_sha256']
        assert data['gpu'].split(',')[1] == experiment['gpu_before'].split(',')[1]
        assert data['pure_decode_steps'] == run['pure_decode_steps']
        assert all(data['run_config'][k] == run[k] for k in ('workload', 'budget_mib', 'block_size'))
        records[run['run_id']] = data
        rows.append(dict(run_id=run['run_id'], **data['run_config'],
                         pure_decode_steps=data['pure_decode_steps'],
                         mean_scheduled_batch=data['mean_scheduled_decode_batch'],
                         mean_total_context_tokens=data['mean_total_context_tokens'],
                         attention_mean_us_per_step=data['decode_attention_mean_us_per_step'],
                         attention_kernel_calls=data['decode_attention_kernel_calls']))
    groups, matched_rows = [], []
    for workload, budget in [('mixed', 768), ('mixed', 1536), ('long', 1536)]:
        selected = {b: records[f'{workload}-{budget}-b{b}'] for b in (16, 32, 64)}
        maps = {b: {state_key(s): s for s in d['decode_steps']} for b, d in selected.items()}
        assert all(len(maps[b]) == len(selected[b]['decode_steps']) for b in maps), 'Ambiguous matching'
        common = sorted(set.intersection(*(set(m) for m in maps.values())))
        assert common, 'No common context vectors'
        full_batch = [key for key in common if key[0] == 16]
        same_shapes = all(kernel_shape(maps[b][key]) == kernel_shape(maps[16][key])
                          for key in common for b in (32, 64))
        group = dict(workload=workload, budget_mib=budget,
                     matching_key='scheduled_requests + ordered context_lengths',
                     matched_context_vectors=len(common), full_batch_16_vectors=len(full_batch),
                     same_symbols=all(set(d['attention_kernel_names']) == set(selected[16]['attention_kernel_names'])
                                      for d in selected.values()),
                     same_calls_and_launch_shapes_at_matched_vectors=same_shapes,
                     means=[])
        for b in (16, 32, 64):
            def mean_at(keys):
                return statistics.mean(maps[b][k]['attention_time_us'] for k in keys) if keys else None
            group['means'].append(dict(block_size=b, matched_mean_us=mean_at(common),
                                       full_batch_16_mean_us=mean_at(full_batch)))
            for index, key in enumerate(common):
                step = maps[b][key]
                matched_rows.append(dict(workload=workload, budget_mib=budget, block_size=b,
                                         matched_vector_index=index, step=step['step'],
                                         scheduled_requests=key[0], total_context_tokens=sum(key[1]),
                                         ordered_context_lengths=json.dumps(key[1]),
                                         attention_time_us=step['attention_time_us']))
        groups.append(group)
    symbols = sorted(set.union(*(set(d['attention_kernel_names']) for d in records.values())))
    result = dict(status='passed', analyzed_at_utc=datetime.now(timezone.utc).isoformat(),
                  captures=len(rows), pure_decode_steps=sum(r['pure_decode_steps'] for r in rows),
                  attention_kernel_calls=sum(r['attention_kernel_calls'] for r in rows),
                  unmatched_kernels=0, source_sha256_verified=True,
                  gpu=experiment['gpu_before'], trace_sha256=experiment['trace_sha256'],
                  input_sha256=inputs, rows=rows, matched_groups=groups,
                  same_symbols_across_all_captures=all(set(d['attention_kernel_names']) == set(symbols)
                                                     for d in records.values()),
                  attention_kernel_symbols=symbols,
                  caveat='One capture per configuration. Steps are not independent process replicates. '
                         'Ordered context matching does not match physical KV layout or all runtime branches. '
                         'Kernel duration sums exclude other kernels and are not service latency. No HBM counters.')
    write_json(directory / 'summary.json', result)
    for name, data in [('summary.csv', rows), ('matched-steps.csv', matched_rows)]:
        with (directory / name).open('w') as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (directory / 'attention-kernel-symbols.txt').write_text('\n\n'.join(symbols) + '\n')
    analysis_dir = directory / 'analysis_source'
    analysis_dir.mkdir(exist_ok=True)
    for name in ['analyze_profile.py', 'summarize_profiles.py']:
        (analysis_dir / name).write_bytes((Path(__file__).parent / name).read_bytes())
    write_json(directory / 'verification.json', {k: v for k, v in result.items()
                                               if k not in {'rows', 'matched_groups', 'attention_kernel_symbols'}})
    plot(directory, groups)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in {'rows', 'attention_kernel_symbols', 'input_sha256'}}, indent=2))


def plot(directory, groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#3178a8', '#d58123', '#398660']
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.3), sharey=True)
    for ax, group in zip(axes, groups):
        values = [r['matched_mean_us'] for r in group['means']]
        ax.bar(range(3), values, width=.65, color=colors)
        for index, value in enumerate(values):
            ax.text(index, value + 12, f'{value:.1f}', ha='center')
        ax.set_xticks(range(3), ['16', '32', '64'])
        ax.set_xlabel('KV block size (tokens)')
        ax.set_title(f"{group['workload']} / {group['budget_mib']} MiB\n"
                     f"{group['matched_context_vectors']} matched context vectors")
        ax.set_ylim(0, 960)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Attention GPU kernel sum per step (µs)')
    fig.suptitle('Decode attention at identical ordered batch/context shapes', fontsize=13)
    fig.text(.5, .02, 'One capture per configuration; no confidence intervals. Forward + combine only. HBM counters unavailable.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .94))
    for extension in ('png', 'pdf'):
        fig.savefig(directory / f'decode-attention.{extension}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    main(parser.parse_args().directory)
