#!/usr/bin/env python3
"""Read Nsight SQLite exports; separate attention kernels inside verified decode ranges."""
import argparse
import bisect
import csv
import json
from pathlib import Path
import sqlite3
import statistics

from experiment_common import write_json


def inspect_capture(directory):
    report = json.loads((directory / 'report.json').read_text())
    con = sqlite3.connect(f'file:{directory / "capture.sqlite"}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    names = {r['id']: r['value'] for r in con.execute('SELECT id,value FROM StringIds')}
    nvtx = []
    for row in con.execute('SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL'):
        keys = set(row.keys())
        label = row['text'] if 'text' in keys else None
        if not label and 'textId' in keys:
            label = names.get(row['textId'])
        if label and label.startswith('ceng5410/'):
            nvtx.append(dict(start=row['start'], end=row['end'], label=label))
    nvtx.sort(key=lambda r: r['start'])
    assert len(nvtx) == len(report['steps']), (len(nvtx), len(report['steps']))
    assert all(a['end'] <= b['start'] for a,b in zip(nvtx,nvtx[1:])), 'Overlapping step labels'
    starts = [r['start'] for r in nvtx]
    by_label = {s['label']: s for s in report['steps']}
    records = {s['label']: dict(s, cuda_kernel_count=0, cuda_kernel_time_us=0., attention_calls=0,
                               attention_time_us=0., attention_kernels={}) for s in report['steps']}
    kernel_names, unmatched = set(), 0
    for kernel in con.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start'):
        name = names[kernel['demangledName']]
        kernel_names.add(name)
        index = bisect.bisect_right(starts,kernel['start']) - 1
        if index < 0 or kernel['end'] > nvtx[index]['end']:
            unmatched += 1
            continue
        label = nvtx[index]['label']
        row = records[label]
        duration = (kernel['end'] - kernel['start']) / 1000
        row['cuda_kernel_count'] += 1
        row['cuda_kernel_time_us'] += duration
        lower = name.lower()
        attention = ('flash' in lower and ('fwd' in lower or 'forward' in lower))
        if attention:
            row['attention_calls'] += 1
            row['attention_time_us'] += duration
            group = row['attention_kernels'].setdefault(name, {'calls':0,'total_us':0.,'grid_block_shapes':[]})
            group['calls'] += 1
            group['total_us'] += duration
            shape = [kernel[k] for k in ['gridX','gridY','gridZ','blockX','blockY','blockZ']]
            if shape not in group['grid_block_shapes']:
                group['grid_block_shapes'].append(shape)
    con.close()
    decode = [r for r in records.values() if r['kind'] == 'decode']
    assert decode and all(r['attention_calls'] >= report['geometry']['layers'] for r in decode), 'Missing attention kernels'
    kernel_groups = {}
    for row in decode:
        for name, metrics in row['attention_kernels'].items():
            group = kernel_groups.setdefault(name, {'calls':0,'total_us':0.,'grid_block_shapes':[]})
            group['calls'] += metrics['calls']
            group['total_us'] += metrics['total_us']
            for shape in metrics['grid_block_shapes']:
                if shape not in group['grid_block_shapes']:
                    group['grid_block_shapes'].append(shape)
    result = dict(status='passed', run_config=report['run_config'], gpu=report['gpu'], trace_sha256=report['trace_sha256'],
                  pure_decode_steps=len(decode), captured_steps=len(records),
                  unmatched_kernels=unmatched,
                  decode_attention_total_us=sum(r['attention_time_us'] for r in decode),
                  decode_attention_mean_us_per_step=statistics.mean(r['attention_time_us'] for r in decode),
                  decode_attention_median_us_per_step=statistics.median(r['attention_time_us'] for r in decode),
                  mean_scheduled_decode_batch=statistics.mean(r['scheduled_requests'] for r in decode),
                  mean_total_context_tokens=statistics.mean(sum(r['context_lengths']) for r in decode),
                  decode_attention_kernel_calls=sum(r['attention_calls'] for r in decode),
                  attention_kernel_names=list(kernel_groups), attention_kernels=kernel_groups,
                  decode_steps=decode,
                  caveat='Profiler overhead and per-step synchronization; sums of GPU kernel durations, not end-to-end service latency. One capture per configuration. Batch/context can differ. No HBM counter measurements.')
    write_json(directory / 'kernel-analysis.json', result)
    (directory / 'all-kernel-names.txt').write_text('\n\n'.join(sorted(kernel_names))+'\n')
    rows = [{k:v for k,v in r.items() if k not in {'attention_kernels','context_lengths'}} |
            {'total_context_tokens':sum(r['context_lengths'])} for r in decode]
    with (directory / 'decode-steps.csv').open('w') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k not in {'decode_steps','attention_kernels','attention_kernel_names'}},indent=2))
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    inspect_capture(args.directory)
