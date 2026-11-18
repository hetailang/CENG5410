# Proposal 实验覆盖状态

截至北京时间 2026-11-15 晚，容量矩阵、独立 validation、持续到达矩阵及代表性 decode 时间线均已完成并审计通过。**仍缺 HBM 实际流量／带宽利用率：新预检再次返回 `ERR_NVGPUCTRPERM`。因此尚不能声称 proposal 的全部测量项已完成。**

| Proposal 要求 | 状态 | 可核对证据 |
|---|---|---|
| KV 分配模型、逐请求块取整、碎片与保留块 | 完成 | `scripts/predict_kv.py`、三个已完成矩阵的逐步 probe |
| 固定 H100、7B 模型、BF16 与同一 attention 后端 | 完成 | 各次运行的 settings、GPU UUID、版本与日志；跨轮 GPU 更换单独记录 |
| 支持的 block 16/32/64，不切换后端 | 完成 | 预实验及 train/validation 矩阵的 FA3 与 CUDA Graph 验证 |
| 短、长、混合输入；宽裕与受限 KV 预算 | 完成 | train 和 validation 各 27 条件、81 个独立进程 |
| 至少三次重复，报告变异性 | 完成 | 容量实验采用每条件三个独立进程；每进程三次 burst |
| 独立请求 trace 验证分配公式 | 完成 | validation 14,469 个调度步全部吻合，3,888 条请求成功 |
| 固定低／高 offered load、持续到达 | 完成 | 主矩阵及补充对照共 42 条件、63 进程、126 窗口；[在线结果](ONLINE_RESULTS_20261115.md) |
| 队列增长、尾时延、失败与未完成请求 | 完成 | 51,030 条在线请求，失败和排空后未完成均为 0；所有高负载条件平均积压增长为正 |
| 代表性 decode attention 内核耗时与路径 | 完成（每配置单次解释性 capture） | 9 配置、1,506 个纯 decode 步、84,336 次 attention 内核调用；[profiling 结果](PROFILING_RESULTS_20261115.md) |
| HBM 实际流量／带宽利用率 | 权限受限，未取得 | [新预检](../results/h100-ncu-preflight-20261115-v1/report.json) 实际执行后返回 `ERR_NVGPUCTRPERM`；普通 BF16 GPU 运算通过 |
| 综合图表与结果分析 | 已完成现有数据部分 | [综合结论](EXPERIMENT_SUMMARY.md)、各阶段 PNG/PDF、CSV、原始记录与审计；HBM 机制归因仍保留缺项 |

已完成阶段详见 [预实验](PILOT_RESULTS_20261113.md)、[train 预算扫描](PRESSURE_RESULTS_20261113.md)、[独立 validation](VALIDATION_RESULTS_20261115.md)、[持续到达](ONLINE_RESULTS_20261115.md) 与 [decode profiling](PROFILING_RESULTS_20261115.md)。在线实验的预注册口径与限制见 [运行前协议](ONLINE_PLAN_20261115.md)。

在线阶段额外完成了 [混合输入容量充分性对照](ONLINE_CAPACITY_CONTROL_20261115.md)：1536 MiB 覆盖任意 16 条已冻结 mixed 请求的 KV 长度上界，6 个条件、9 个进程、18 个窗口均无抢占，高负载仍持续积压。它在主矩阵成功结束后串行执行；原来的 1024 MiB 结果保留为沿用预算标签的对照。这是观察主结果后新增的解释性对照，跨阶段性能差异受运行时段影响。

下一项必要测量是权限开放后的 HBM 计数器采集。现有环境下已完成可以独立进行的核心测量、图表和结论整理；不以 KV 分配字节数或 NVML 利用率代替 HBM 流量，也不把停止输入后的成功排空解释为持续负载稳定。

自定义 CUDA kernel、动态块大小、多 GPU 和模拟器不在 proposal 的核心实验范围。
