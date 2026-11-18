# 代表性 decode profiling 方案

在线计时完成后独立采集以下 9 个配置，每个配置一个完整预热后的 Nsight Systems capture：

| 输入 | KV 预算 MiB | Block |
|---|---:|---|
| mixed | 768（受限） | 16 / 32 / 64 |
| mixed | 1536（保守上界内充分） | 16 / 32 / 64 |
| long | 1536（充分） | 16 / 32 / 64 |

mixed 的两档预算沿用容量对照的解释目标；long 的充分预算加入用于观察较长上下文。long/ample 的在线三次重复均无抢占，吞吐均值之间差约 2.5%，但存在进程间波动。选择这些配置的目的是比较内核与上下文，并非把吞吐均值差预先当作显著或由某个硬件机制导致。profiling 选择发生在在线结果观察之后，属于解释性分析。

所有配置复用 validation 的精确 token IDs、模型 revision、BF16、FA3、CUDA Graph 及调度设置。每个 GPU 进程串行运行；完整预热一个固定 16 请求 burst 后，再对相同请求单独采集。

## 范围与分类

- Nsight 使用 CUDA profiler API 排除加载、编译及预热，并开启 `--cuda-graph-trace=node` 记录 CUDA Graph 内核。
- 在调度完成、GPU 执行之前开始每步 NVTX 范围，`engine.step()` 返回后同步 CUDA 再结束范围。该同步及 profiler 开销不进入在线吞吐数据。
- 仅当所有被调度请求均执行一个 token，且目标 KV 位置既超过 prompt 又超过该请求此前执行过的最高位置时，才将该步归为 decode。单 token prefill 尾部、单 token 重算及混合 prefill/decode 步均排除。
- 保存每步调度请求数、上下文长度、抢占数、实际内核完整名称、grid/block 形状及 GPU 内核耗时。attention 的核心计时使用 FlashAttention forward/combine 内核；其他准备、KV 写入等内核保留在完整原始时间线中。
- 比较内核时间时同时报告 batch/context，尽可能检查相同上下文形状的步骤；不把不同驻留批次的原始平均时间直接解释为单个 kernel 的优化。
- 每个配置只有一个 capture，步内重复不是独立进程重复。数值用于解释性观察，不能用作在线吞吐或新的显著性排名。

## HBM 计数器

GPU 空闲后重新运行 Nsight Compute 权限预检。若当前驱动仍返回 `ERR_NVGPUCTRPERM`，保留命令、日志和权限状态，不修改宿主机驱动、不重置 GPU。此时仅完成内核时间线/路径分析，HBM 实际读写字节和带宽利用率仍标为未取得；不会用 KV 分配字节数或 NVML 利用率替代。
