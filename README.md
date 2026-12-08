# When Does KV-Cache Block Size Matter? A Measurement Study of PagedAttention on an NVIDIA H100

Code and data artifact for the CENG5410 (Advanced Computer Architecture, Fall 2026) final project of **Group 16**:
Zihao WANG (1155273149) and Anbo FENG (1155265412).

The final report is submitted separately on Blackboard. This repository contains the workload generators,
the analytical KV-cache model, the H100 experiment runners, the analysis scripts, and the published
result snapshot behind every number and figure in the report.

## Research Question

How does the PagedAttention KV-cache block size affect memory efficiency and serving performance on an
NVIDIA H100, and under what conditions do memory savings translate into higher throughput or lower latency?

## Main Findings

1. **The allocation model is exact.** A per-request block-rounding model, including pool truncation and
   vLLM's reserved null block, matched the scheduler's block tables in all 29,652 probed scheduling steps
   across two independent request traces.
2. **Block size matters mainly through capacity.** Going from 16- to 64-token blocks raises worst-case
   internal waste from 0.6–2.6% to 2.7–9.4% of request KV. This changes performance only when the
   KV budget is near the residency boundary, where it can decide whether requests are preempted
   (up to 11% throughput difference in bursts, 7% under sustained load).
3. **The boundary depends on the trace and on dynamic residency.** The same budgets produced different
   preemption patterns on an independent validation trace, and fewer preemptions did not imply higher throughput.
4. **With ample capacity, block size is nearly irrelevant.** Throughput differences were about 2% or less,
   decode attention used the same FlashAttention-3 kernels for every block size, and high offered load
   still caused queue growth even without any preemption.
5. **Limitation.** HBM traffic and bandwidth utilization could not be measured, because the host denied
   access to GPU hardware counters (`ERR_NVGPUCTRPERM`).

## Experimental Setup

| Item | Setting |
|---|---|
| Hardware | 1× NVIDIA H100 80GB HBM3 |
| Software | vLLM 0.32.0 (cu129), PyTorch 2.13.0, CUDA 12.9, Python 3.11.15 |
| Model | Qwen2.5-7B-Instruct, BF16, tensor parallel size 1 |
| Attention backend | FlashAttention-3 with CUDA Graphs |
| Scheduler | ≤16 running sequences, ≤2048 tokens per step, chunked prefill, 2048-token context |
| Disabled features | Prefix caching, speculative decoding, asynchronous scheduling |
| Block sizes | 16 (vLLM default), 32, 64 tokens |
| Workloads | WikiText-103; short (192–319), long (1280–1535) and mixed prompts; 128 output tokens |

| Phase | Scale |
|---|---|
| Pilot | 3 processes, 432 timed requests, 1,206 probed steps |
| Budget sweep (train trace) | 27 conditions, 81 processes, 3,888 timed requests |
| Budget sweep (validation trace) | 27 conditions, 81 processes, 3,888 timed requests |
| Sustained Poisson arrivals | 42 conditions, 63 processes, 126 windows, 51,030 requests |
| Decode kernel profiling | 9 configurations, 1,506 pure decode steps |

## Repository Structure

```text
configs/    Experiment configurations and pinned model/dataset manifest
scripts/    Workload generation, KV prediction, runners, analysis, verification
tests/      Unit tests for the CPU-side logic (no GPU required)
results/    Published result snapshot: summaries, figures, frozen traces, audits
docs/       Detailed per-phase protocols and result reports (in Chinese)
proposal/   Original project proposal
```

Key scripts:

| Script | Purpose |
|---|---|
| `scripts/prepare_workload.py` | Build exact token-ID request traces from WikiText-103 |
| `scripts/predict_kv.py` | Analytical KV allocation model and static capacity bounds |
| `scripts/run_h100_pilot.py` | Pilot run with per-step allocation probes |
| `scripts/run_pressure_sweep.py` | KV budget × block size sweep (train and validation traces) |
| `scripts/run_online.py` | Rate calibration and sustained-arrival experiments |
| `scripts/run_profiles.py`, `scripts/profile_decode.py` | Nsight Systems decode-attention captures |
| `scripts/analyze_*.py`, `scripts/summarize_profiles.py` | Recompute metrics, figures and reports |
| `scripts/verify_published_results.py` | Integrity check of the published snapshot |

## Quick Verification (no GPU required)

These checks need only a standard Python 3 installation:

```bash
# Check the integrity of all published result files against published-manifest.json
python3 scripts/verify_published_results.py

# Run the unit tests
python3 -m unittest discover -s tests -v
```

## Reproducing the Experiments

GPU experiments require a Linux x86_64 machine with an NVIDIA H100, CUDA 12.9 and
[uv](https://docs.astral.sh/uv/).

```bash
# 1. Create the pinned GPU environment (Python version from .python-version)
bash scripts/setup_gpu_env.sh
source .venv/bin/activate
python scripts/check_environment.py

# 2. Download the pinned model and dataset into the Hugging Face cache
export HF_HOME=/path/to/huggingface
python scripts/download_assets.py --verify-hashes

# 3. Build traces and static predictions (CPU)
python scripts/prepare_workload.py
python scripts/predict_kv.py

# 4. Run experiments (GPU); each run writes to a new results directory
python scripts/run_h100_pilot.py
python scripts/run_pressure_sweep.py
```

The validation sweep, rate calibration, sustained-arrival runs and profiling each have additional
options (trace directory, frozen rates, output directory). The full commands are listed in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Result Snapshot

`results/` contains, for every completed phase, the summary CSV/JSON files, per-process statistics,
figures, frozen request traces and arrival schedules, archived source code, and audit records.
[results/README.md](results/README.md) explains its scope. Large raw measurements (per-token timings,
per-step probes and Nsight binary captures) were kept on the experiment machine and are not included.

| Phase | Directory |
|---|---|
| Pilot | `results/h100-pilot-20261113-v3` |
| Budget sweep, train trace | `results/h100-pressure-20261113-v1` |
| Budget sweep, validation trace | `results/h100-validation-20261115-v1` |
| Rate calibration | `results/h100-online-calibration-20261115-v1` |
| Sustained arrivals | `results/h100-online-20261115-v1`, `results/h100-online-capacity-control-20261115-v1`, `results/h100-online-combined-20261115-v1` |
| Decode profiling | `results/h100-profiling-20261115-v1` |
| Hardware counter preflight | `results/h100-ncu-preflight-20261115-v1` |

## References

- W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," SOSP 2023.
- J. Shah et al., "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision," NeurIPS 2024.
- Qwen Team, "Qwen2.5 Technical Report," arXiv:2412.15115, 2024.
- S. Merity et al., "Pointer Sentinel Mixture Models," ICLR 2017 (WikiText-103).
