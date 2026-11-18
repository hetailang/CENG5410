"""Compare held-out capacity observations; do not attribute cross-GPU absolute speed changes."""
import csv
import json
from pathlib import Path
import sys

train, validation = [Path(p).resolve() for p in sys.argv[1:3]]
read = lambda p: json.loads(p.read_text())
old, new = read(train / 'summary.json'), read(validation / 'summary.json')
assert old['status'] == new['status'] == 'passed'
old_manifest, new_manifest = read(train / 'manifest.json'), read(validation / 'manifest.json')
assert old_manifest['split'] == 'train' and new_manifest['split'] == 'validation'
assert old_manifest['model'] == new_manifest['model']
assert old_manifest['dataset'] == new_manifest['dataset']
old_inventory, new_inventory = read(train / 'experiment.json'), read(validation / 'experiment.json')
numeric_config = lambda d: {k:v for k,v in d['sweep_config'].items() if k != 'scope'}
assert numeric_config(old_inventory) == numeric_config(new_inventory)
for name in ['scripts/run_h100_pilot.py', 'scripts/pressure_metrics.py']:
    assert old_inventory['source_sha256'][name] == new_inventory['source_sha256'][name]
old_prediction, new_prediction = read(train / 'predictions.json'), read(validation / 'predictions.json')
assert old_prediction['geometry'] == new_prediction['geometry']
key = lambda r: (r['workload'], r['regime'], r['block_size'])
index = lambda d: {key(r):r for r in d['rows']}
old_rows, new_rows = index(old), index(new)
old_bounds, new_bounds = index(old_prediction), index(new_prediction)
assert set(old_rows) == set(new_rows)
rows = []
for k, row in new_rows.items():
    previous = old_rows[k]
    block_bytes = row['block_size'] * new_prediction['geometry']['bytes_per_token']
    reference = (k[0], k[1], 32)
    rows.append(dict(workload=k[0], regime=k[1], block_size=k[2], budget_mib=row['budget_mib'],
        train_all_resident_bound_including_null_mib=(old_bounds[k]['all_resident_final_upper_bound']['allocated_bytes']+block_bytes)/2**20,
        validation_all_resident_bound_including_null_mib=(new_bounds[k]['all_resident_final_upper_bound']['allocated_bytes']+block_bytes)/2**20,
        train_preemptions_per_burst=previous['preemptions_per_burst'],
        validation_preemptions_per_burst=row['preemptions_per_burst'],
        train_recomputed_tokens_per_burst=previous['recomputed_tokens_per_burst'],
        validation_recomputed_tokens_per_burst=row['recomputed_tokens_per_burst'],
        train_throughput_relative_to_own_block32=previous['output_tokens_per_s_mean']/old_rows[reference]['output_tokens_per_s_mean'],
        validation_throughput_relative_to_own_block32=row['output_tokens_per_s_mean']/new_rows[reference]['output_tokens_per_s_mean']))
comparison = dict(train_trace_sha256=old['trace_sha256'], validation_trace_sha256=new['trace_sha256'],
    train_gpu=old_inventory['gpu_before'], validation_gpu=new_inventory['gpu_before'],
    scope='Single new trace with train-derived budgets. Compare capacity patterns and within-matrix performance; GPUs differ. Static demand bounds do not guarantee a preemption count.', rows=rows)
(validation/'train-validation-comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
with (validation/'train-validation-comparison.csv').open('w') as file:
    writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(3,2,figsize=(10,10),constrained_layout=True)
for i,workload in enumerate(['short','mixed','long']):
    data=sorted([r for r in rows if r['workload']==workload and r['regime']=='critical'],key=lambda r:r['block_size'])
    for label,color,offset in [('train','#3269ab',-.17),('validation','#d57a2a',.17)]:
        axes[i,0].plot([0,1,2],[r[f'{label}_all_resident_bound_including_null_mib'] for r in data],
                       'o-',color=color,label=label)
        axes[i,1].bar([x+offset for x in range(3)],[r[f'{label}_preemptions_per_burst'] for r in data],
                     width=.32,color=color,label=label)
    axes[i,0].axhline(data[0]['budget_mib'],color='#333333',linestyle='--',label='frozen KV budget')
    axes[i,0].set(title=f'{workload}: static all-resident bound + null',ylabel='MiB')
    peak=max(1,max(r[f'{label}_preemptions_per_burst'] for r in data for label in ['train','validation']))
    axes[i,1].set(title=f'{workload}: measured preemptions',ylabel='Preemptions / burst',ylim=(0,peak+.25),yticks=list(range(int(peak)+1)))
    for ax in axes[i]:
        ax.set(xticks=[0,1,2],xticklabels=['16','32','64'],xlabel='Block size (tokens)')
        ax.grid(axis='y',alpha=.2)
    axes[i,0].legend(fontsize=8)
    axes[i,1].legend(fontsize=8)
fig.suptitle('Train-derived critical budgets on one independent validation trace\nDemand is a static bound; preemption counts are measured. Different physical H100 GPUs.',fontsize=11)
fig.savefig(validation/'train-validation-capacity.png',dpi=180)
fig.savefig(validation/'train-validation-capacity.pdf')
plt.close(fig)

# A representative scheduler trace explains why a smaller total can still preempt.
examples = {}
fig, axes = plt.subplots(2,1,figsize=(10,6),sharex=True,constrained_layout=True)
for label,directory,color in [('train',train,'#3269ab'),('validation',validation,'#d57a2a')]:
    repeated = []
    for repeat in range(3):
        path=directory/f'runs/r{repeat}-long-tight-b16/attempt-1'
        probe=read(path/'probe-long.json')
        snapshots=probe['snapshots']
        repeated.append(dict(process_repeat=repeat, path=str(path),
            peak_running=max(s['running'] for s in snapshots),
            peak_occupied_blocks=max(s['observed_blocks'] for s in snapshots),
            usable_blocks=read(path/'report.json')['usable_blocks'],
            preemption_steps=[s['step'] for s in snapshots if s['preempted_ids']]))
        if repeat == 0:
            shown=snapshots[:70]
            axes[0].step([s['step'] for s in shown],[s['running'] for s in shown],where='post',color=color,label=label)
            axes[1].step([s['step'] for s in shown],[s['observed_blocks'] for s in shown],where='post',color=color,label=label)
            for step in repeated[-1]['preemption_steps']:
                if step < 70:
                    for ax in axes: ax.axvline(step,color=color,linestyle=':',alpha=.8,label=f'{label} preemption')
    examples[label]=repeated
    assert len({(r['peak_running'],r['peak_occupied_blocks'],tuple(r['preemption_steps'])) for r in repeated})==1
assert examples['train'][0]['usable_blocks']==examples['validation'][0]['usable_blocks']
axes[1].axhline(examples['validation'][0]['usable_blocks'],color='#333333',linestyle='--',label='usable KV blocks')
axes[0].set(ylabel='Running requests',title='Long inputs, 1024 MiB KV, B=16: representative first-process probe')
axes[1].set(ylabel='Occupied KV blocks',xlabel='Scheduler step (post-schedule, before execution)')
for ax in axes:
    ax.grid(alpha=.2); ax.legend()
fig.savefig(validation/'admission-example.png',dpi=180)
fig.savefig(validation/'admission-example.pdf')
plt.close(fig)
(validation/'admission-example.json').write_text(json.dumps(examples,indent=2)+'\n')
print('Saved full comparison, critical-budget capacity figures, and admission example')
