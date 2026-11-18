# 2026-11-15 Decode attention 时间线结果

**9 个代表性配置的 Nsight Systems 采集和解析全部通过：1,506 个纯 decode 步，84,336 次 attention forward/combine 内核调用。** 9 个配置中的这两类内核完整符号名称一致；匹配的 batch/context 步骤中，调用次数与 grid/block 形状也一致。硬件计数器预检再次返回 `ERR_NVGPUCTRPERM`，**HBM 读写字节和带宽利用率仍未取得**。

## 采集范围

方案见 [profiling 设计](PROFILING_PLAN_20261115.md)。选取 mixed / 768 MiB、mixed / 1536 MiB、long / 1536 MiB，各比较 block 16/32/64。配置是在在线结果观察之后选定的，属于解释性分析。每个配置单独启动一次 GPU 进程，完整预热一个 16 请求 burst，再采集相同请求的一个固定 burst；不将这里的同步计时加入在线吞吐结果。

采集使用与在线矩阵相同的 H100、固定模型、validation token IDs、BF16、FA3、CUDA Graph 和调度参数，实际执行顺序按种子打乱。北京时间 **2026-11-15 22:25:17–22:30:30** 完成，含启动、预热和导出。Nsight Systems `2025.3.1` 使用 `--cuda-graph-trace=node` 获取 CUDA Graph 内部内核，CUDA profiler API 排除初始化和预热。

NVTX 标记始于调度之后，每步 `engine.step()` 返回后同步 CUDA 再结束。只有每条被调度请求均执行一个 token，且其 KV 位置超过 prompt 和此前执行过的最高位置，才归为纯 decode；排除 prefill 尾部、重算和混合步骤。全部采集内核均落在对应标记范围内，未匹配内核数为 0。

核心 attention 时间只对 FlashAttention forward/combine 内核 GPU duration 求和，不含 KV 写入、metadata 准备或其他模型算子。所有内核的完整名称和原始时间线同时保留。每个 decode 步观察到 28 次 forward 与 28 次 combine，与模型 28 层相符。

## 按上下文匹配的内核耗时

匹配键为“被调度请求数 + 按执行顺序排列的完整 context-length 向量”，不只比较总 token 数；每个 capture 中键唯一。下表只使用三个 block 共同出现的键，单位为每步全部 attention forward/combine 的 GPU 时间之和，取匹配步骤的均值。

| 输入 / KV MiB | 共同上下文向量数 | Block 16，µs | Block 32，µs | Block 64，µs |
|---|---:|---:|---:|---:|
| mixed / 768 | 137 | 504.1 | 491.7 | 487.1 |
| mixed / 1536 | 127 | 652.9 | 645.8 | 645.8 |
| long / 1536 | 127 | 818.2 | 805.1 | 807.2 |

![匹配上下文的 attention 耗时](../results/h100-profiling-20261115-v1/decode-attention.png)

这是 **每配置一次 capture** 的描述性结果，不给出独立进程置信区间，也不将步骤视为独立进程重复。相对 block 16，充分预算下其余 block 的均值约低 1%–2%，不足以证明稳定的性能优势。GPU 时钟未锁定，profiler 和逐步同步也会改变运行节奏。

充分预算下三个 block 的全部 127 个纯 decode 步可匹配；其中 mixed 有 121 个 batch=16 步，long 有 117 个。只看这些 full-batch 步时，mixed 均值为 **659.7 / 652.5 / 652.5 µs**，long 为 **833.2 / 819.9 / 822.2 µs**。

mixed / 768 MiB 每个 capture 有 248 个纯 decode 步，其中只有 137 个共同向量。其全 capture 平均调度 batch 约 **7.91**；mixed / 1536 则约 **15.62**，long / 1536 约 **15.41**。受限预算每步时间更短同时伴随较少的工作量，不能据此宣称吞吐更高。该固定 burst 的 batch 分布也不同于在线持续到达，不能直接把其均值套用到在线队列解释。

## 内核路径核对及解释边界

所有 decode 步使用的两个完整 demangled symbols 保存在 [内核符号文件](../results/h100-profiling-20261115-v1/attention-kernel-symbols.txt)，分别对应 `FlashAttnFwdSm90` 与 `FlashAttnFwdCombine`，未观察到切换至另一套命名内核。forward 的 launch shape 为 grid `(132,1,1)`、block `(256,1,1)`；combine 的 grid 随 batch/context 变化。三个 block 在每个匹配的上下文向量处，符号、调用次数与 launch shape 均一致。

相同名称和 launch shape **不能证明内核内部 runtime 分支、split 策略、物理 KV 布局或访存行为完全相同**。本次没有 HBM counter 数据，不能把上述微小耗时差归因于带宽效率，也不能宣称已排除所有 kernel-path 差异。

## HBM 权限预检

在线实验结束后，使用同一固定 Python/PyTorch 和当前 GPU 实际运行 Nsight Compute `2025.2.1`：`ncu --set basic --launch-count 1` 采集一个小型 BF16 矩阵乘。GPU 运算输出预期值 **64.0**，但 profiler 返回码为 1，日志包含 `ERR_NVGPUCTRPERM`。

当前驱动设置 `RmProfilingAdminOnly=1`；容器虽为 UID 0，但没有 `CAP_SYS_ADMIN`。这是宿主机对 NVIDIA 硬件性能计数器的权限限制，与普通 GPU 计算可用是两个问题。没有修改驱动、重置 GPU 或用 KV 分配字节数代替 HBM 流量。权限证据与准确命令见 [预检记录](../results/h100-ncu-preflight-20261115-v1/report.json)、[Nsight 日志](../results/h100-ncu-preflight-20261115-v1/ncu.log)、[运算日志](../results/h100-ncu-preflight-20261115-v1/application.log)。

要补齐 proposal 的 HBM 项，需要宿主机管理员在允许 profiling 的环境中开放相应权限，再对相同代表性配置另行采集。当前结果支持分配模型、容量压力、队列行为及已观察到的内核执行时间；不支持 HBM 带宽瓶颈归因。

## 产物与复现

- [采集清单与全部命令](../results/h100-profiling-20261115-v1/experiment.json)、[汇总和匹配检查 JSON](../results/h100-profiling-20261115-v1/summary.json)、[审计结果](../results/h100-profiling-20261115-v1/verification.json)。
- [9 配置汇总 CSV](../results/h100-profiling-20261115-v1/summary.csv)、[匹配步骤 CSV](../results/h100-profiling-20261115-v1/matched-steps.csv)、[图 PDF](../results/h100-profiling-20261115-v1/decode-attention.pdf)。
- 各配置目录保留 `capture.nsys-rep`、`capture.sqlite`、`report.json`、`profile-burst.json`、`kernel-analysis.json`、`decode-steps.csv`、全部内核名称、日志和 GPU 遥测。
- `source/` 保存实际采集代码与固定依赖，`analysis_source/` 保存解析与汇总脚本；源码哈希、输入 JSON 哈希、trace 和 GPU 身份均已核对。

CPU 解析入口是 `scripts/analyze_profile.py <配置目录>`，合并匹配与绘图入口是 `scripts/summarize_profiles.py <实验目录>`；九配置采集入口是 `scripts/run_profiles.py`，完整命令见 [实验说明](EXPERIMENTS.md)。实验结束后再次确认 GPU 显存为 **0 MiB**，没有 GPU 计算进程残留。

GitHub 的文件覆盖范围及本地原始数据说明见[结果快照](../results/README.md)。
