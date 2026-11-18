# 2026-11-15 独立 validation 请求验证方案

本方案在本轮 GPU 测量前确定。目标是检查训练阶段的块分配模型与容量现象能否在新的请求上复现；不根据 validation 结果更换种子、调整预算或筛选配置。

## 固定设置

沿用 `configs/pilot.json` 的长度区间、每类 16 条请求、输出 128 token、推理种子 5410、调度参数、BF16、FA3 与 CUDA Graph。沿用训练阶段的三档 KV 预算和 block 16/32/64，共 27 个条件，每条件 3 个独立进程，每进程预热一次、probe 一次、计时三次。预期计时请求总数为 3888。

使用固定 revision WikiText-103 raw 的 validation 分区，全部 60 篇完整文章组成采样池；请求采样种子为 5411。沿用相同的均匀长度区间，重新抽取内容、长度与文章内偏移。原来的 train 请求与 test 分区均不参与本轮采样。新请求不使用聊天模板，直接输入冻结 token IDs。

请求入口为 `configs/validation.json`；预算入口为 `configs/validation_sweep.json`。`critical` 只是训练阶段沿用的预算标签，不保证新请求在该预算下仍接近容量上限。不得为复现“block 64 抢占、block 16/32 不抢占”而重新采样。

本轮只有一份独立 validation trace。每条件的 3 次进程重复用于估计运行波动，不等于 3 份不同请求样本。

## 测量与判定

运行器、计时方式、调度计数与详细 probe 保持与 11 月 13 日压力实验相同。所有计时请求必须完整输出，probe 每步按实际存活请求核对块分配。重复执行 token 数同时以调度总数守恒和逐请求位置记录核对。失败、未完成、输出变化与不匹配均应保留，不将不符合预期的配置删去。

首先验证内存模型与测量正确性；之后完整报告吞吐、时延、抢占、重算和驻留并发。吞吐 SD 以独立进程均值为样本。比较训练与 validation 的容量现象时，应同时检查长度需求与可用块数；不要求两个 trace 的抢占数相等。

当前 H100 UUID 为 `GPU-0dfa8abf-a893-c87d-f50a-8927414eb31e`，与此前实验不同。每个新配置都在本轮同一张卡上比较；跨轮绝对吞吐变化同时受设备与请求变化影响，不能据此归因。模型、GPU 型号、软件版本与后端保持一致，实际设备与版本仍逐进程记录。

## 命令与产物

```bash
.venv/bin/python scripts/prepare_workload.py \
  --config configs/validation.json --output-dir results/workloads/validation-v1
.venv/bin/python scripts/run_pressure_sweep.py \
  --config configs/validation_sweep.json --trace-dir results/workloads/validation-v1 --dry-run

# GPU：可选的本机运行时副本经权重哈希、Python 和依赖版本清单核对。
.venv/bin/python scripts/stage_experiment_runtime.py /tmp/ceng5410-validation-runtime-20261115
.venv/bin/python scripts/run_pressure_sweep.py \
  --config configs/validation_sweep.json \
  --trace-dir results/workloads/validation-v1 \
  --stage-manifest /tmp/ceng5410-validation-runtime-20261115/stage.json \
  --output-dir results/h100-validation-20261115-v1

# CPU：完成后复算原始记录。
.venv/bin/python scripts/verify_pressure.py results/h100-validation-20261115-v1 \
  --trace-dir results/workloads/validation-v1 --check-current-source
```

重跑使用新结果目录；恢复同一实验必须保持代码、配置、请求与运行时不变。冻结请求及来源核对保存在 `results/workloads/validation-v1/`，执行计划在 `results/validation-plan-20261115.json`。正式报告、CSV、图表与逐请求/逐步记录在本轮实验目录中。

本轮完成后再开展持续在线到达实验和选定配置的 profiling。有限 burst 的结果不用于直接声明持续服务容量。
