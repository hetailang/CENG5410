# 2026-11-15 独立 validation 请求实验结果

**27 个条件、81 次独立进程运行全部完成。3,888 条计时请求成功，14,469 个调度步的 KV 分配预测全部吻合，失败和未完成请求均为 0。** 分配公式在这份独立 trace 上继续成立；原先的抢占边界随请求长度分布和调度过程发生了变化。

## 冻结设置与请求来源

执行前确定的设计见 [validation 实验方案](VALIDATION_PLAN_20261115.md)。预算、block 16/32/64、长度区间、输出 128 token、推理种子 5410 和调度设置沿用训练阶段；仅更换数据划分、文章采样池与请求采样种子。没有根据 validation 结果调整预算或重新选择请求。

全部 60 篇 WikiText validation 文章组成采样池，用固定请求种子 5411 抽取短、长、混合各 16 条，共 48 条。实际涉及 31 篇文章。所有输入逐条核对了原始 Parquet、文章边界、文本哈希、token 偏移与精确 token IDs，重复生成完全一致。与旧 train trace 所用文章及完整输入均无哈希重合；test 分区未使用。

| 输入 | 新 trace 输入长度范围 | 新 trace 输入 token 总数 | 旧 trace 输入 token 总数 |
|---|---:|---:|---:|
| 短 | 202–319 | 4289 | 4069 |
| 混合 | 192–1533 | 13861 | 13436 |
| 长 | 1288–1530 | 22261 | 22852 |

新请求 SHA-256 为 `ebfa80a9e0c9f1e20d33824343c6590449efb81a75003512115ecc1105309861`。模型仍为固定 revision 的 Qwen2.5-7B-Instruct，BF16，vLLM `0.32.0+cu129`，FA3，CUDA Graph。实际测量 worker 和调度计数代码与上一轮完全相同，哈希已核对。

本轮使用 H100 80GB HBM3，UUID 为 `GPU-0dfa8abf-a893-c87d-f50a-8927414eb31e`，与上一轮物理设备不同。因此性能差异只在本轮内部比较，不将跨 trace 的绝对吞吐变化归因于请求变化。

运行时间为北京时间 **2026-11-15 16:53:42–17:42:19**，约 49 分钟，包含初始化。每条件启动 3 个独立进程，每进程完整预热一次、单独 probe 一次、计时三次；GPU worker 串行运行。

## 原临界预算下，抢占边界发生变化

下表每个数都是每批 16 条请求的抢占次数，按 **block 16 / 32 / 64** 排列。每个条件的全部 9 次计时计数一致。

| 输入 / 沿用的 KV 预算 | 旧 train trace | 新 validation trace |
|---|---|---|
| 短 / 352 MiB | 0 / 0 / 1 | **0 / 1 / 1** |
| 混合 / 864 MiB | 0 / 0 / 1 | **1 / 1 / 1** |
| 长 / 1376 MiB | 0 / 0 / 1 | **0 / 0 / 0** |

“临界”是训练阶段选定的预算标签，不是新 trace 的性质。静态需求变化与这些现象相符：

- 短输入 block 32 的“全部请求最大 KV 长度同时驻留 + null block”需求由 351.75 MiB 增至 355.25 MiB，超过原 352 MiB 预算。
- 混合输入 block 16 的相同上界由 854.00 MiB 增至 875.875 MiB，超过原 864 MiB 预算；三种块大小均观察到抢占。
- 长输入 block 64 的相同上界由 1393.00 MiB 降至 1358.00 MiB，低于 1376 MiB 预算，本轮不再抢占。

这些是静态上界，不是实际 KV 峰值；超过预算本身不能推出抢占的必然发生或次数。实际块占用与抢占由逐步 probe 和计时计数记录。[容量与抢占对照图](../results/h100-validation-20261115-v1/train-validation-capacity.png) 同时展示预测上界和实际计数，完整数据另有 [CSV](../results/h100-validation-20261115-v1/train-validation-comparison.csv)。

## 同一张卡上的性能对照

下表为本轮原临界预算的输出 token/s，均值 ± 样本 SD。SD 来自 3 个独立进程均值，每个进程均值包含 3 次计时。

| 输入 / 预算 | Block 16 | Block 32 | Block 64 |
|---|---:|---:|---:|
| 短 / 352 MiB | 1892.5 ± 25.6 | 1817.5 ± 10.0 | 1614.9 ± 26.9 |
| 混合 / 864 MiB | 1433.3 ± 24.3 | 1348.8 ± 16.1 | 1275.7 ± 7.9 |
| 长 / 1376 MiB | 1339.8 ± 18.9 | 1348.2 ± 5.5 | 1356.6 ± 10.2 |

以本轮 block 32 为基准，block 64 的短、混合输入吞吐均值分别低 11.15%、5.42%；长输入则高 0.63%。长输入三者都没有抢占，微小均值差异不足以宣布某个块大小最优。宽裕预算下全部条件无抢占，三个块大小之间的吞吐均值最大差异分别为短 1.49%、混合 0.70%、长 1.98%。

**抢占次数或重算量不能单独预测吞吐。** 混合输入 864 MiB 下，三个块大小都每批抢占一次，重算量分别为 1511、1498、1483 个位置，但吞吐仍有差异；按 step 时长加权的平均运行请求数依次为 13.38、12.58、11.74。短输入 256 MiB 下，block 64 每批抢占 4 次，少于 block 16/32 的 5 次，但吞吐为 1042.5 token/s，仍低于两者的 1101.4、1051.7 token/s，其 TTFT p95 也更高。需要结合驻留并发、等待、排空过程及内核执行解释性能。

部分第三轮配置较慢，所有测量都保留，未剔除慢样本。每条件只有 3 个独立进程，未作统计显著性断言；设备遥测也不能排除细粒度的主机或设备调度噪声。

## 总长度减少，也可能新增抢占

长输入、1024 MiB、block 16 是一个具体例子。新 trace 的总输入 token 数较少，但三个独立 probe 均出现相同的过程：

- 旧 trace 最多同时运行 12 条请求，占用峰值为 1165 块，低于 1169 个可用块，无抢占。
- 新 trace 最多同时运行 13 条请求；第 44、45 个调度步（从 0 编号）用满 1169 块，第 46 步抢占一条请求，运行数回落到 12。
- 本轮每批重算 1414 个 token 位置，三轮计数一致。

这说明整体长度总量没有表达请求如何进入运行队列、如何增长 KV 和释放块。[驻留与块占用轨迹](../results/h100-validation-20261115-v1/admission-example.png) 使用各组第一进程的 probe 作图；另外两个进程的峰值和抢占步号也已核对一致，见 [示例记录](../results/h100-validation-20261115-v1/admission-example.json)。

## 校验、产物与复现

21 项自动化测试通过。独立核对脚本用显式 token 位置集合重算 probe 的重复执行量，不复用运行器的重算函数。它确认 81 个不同进程覆盖全部配置，14,469 步分配吻合，3,888 条计时请求完整输出 497,664 token；全部计时共记录 252 次抢占、181,278 个重算位置。每个条件的输出 token IDs、抢占和重算计数在 9 次计时中一致。源码与归档哈希、冻结请求、GPU UUID 和设置均通过核对。全部 KV 块归还，实验结束后 GPU 显存 0 MiB，无计算进程残留。

本机完整产物在 `results/h100-validation-20261115-v1/`：

- [27 条件报告](../results/h100-validation-20261115-v1/REPORT.md)、[汇总 CSV](../results/h100-validation-20261115-v1/summary.csv)、[每进程结果](../results/h100-validation-20261115-v1/processes.csv)。
- [预算扫描图 PNG](../results/h100-validation-20261115-v1/pressure.png) / [PDF](../results/h100-validation-20261115-v1/pressure.pdf)。
- [train/validation 容量对照 PNG](../results/h100-validation-20261115-v1/train-validation-capacity.png) / [PDF](../results/h100-validation-20261115-v1/train-validation-capacity.pdf)。
- [驻留过程示例 PNG](../results/h100-validation-20261115-v1/admission-example.png) / [PDF](../results/h100-validation-20261115-v1/admission-example.pdf)。
- [运行清单](../results/h100-validation-20261115-v1/experiment.json)、[请求来源核对](../results/h100-validation-20261115-v1/provenance_verification.json)、[独立复核结果](../results/h100-validation-20261115-v1/verification.json)。
- `runs/<run_id>/attempt-1/` 保存原始配置、时延、输出、KV probe、worker 日志和 GPU 遥测；`source/` 保存运行代码及实际配置。执行前的方案副本为 `protocol.md`。

运行与复核命令见 [方案](VALIDATION_PLAN_20261115.md)。复现补充对照图可执行：

```bash
MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python \
  results/h100-validation-20261115-v1/compare_traces.py \
  results/h100-pressure-20261113-v1 results/h100-validation-20261115-v1
```

GitHub 提供经筛选的[结果快照](../results/README.md)；完整原始测量保留在当前环境。此前 train 实验目录未改写；历史数据另行复核通过。

## 当前结论与剩余工作

现在有两份请求 trace 的逐步证据支持同一 KV 分配公式，也有证据表明预算阈值和抢占过程依赖请求分布与动态驻留。当前只有一份独立 validation trace，每条件重复运行衡量的是运行波动，不能替代更多独立请求样本。

本轮仍为有限 burst，不包含 HTTP 或 detokenization，也没有验证持续服务队列的稳定性。接下来应冻结开放式到达轨迹和低/高 offered load，测量队列增长、尾时延、失败与未完成请求；随后对代表性配置单独采集 profiling。当前 KV 字节数由分配块数与模型几何换算，不是实测 HBM 流量，固定 FA3 后端也未排除块大小改变内部内核路径的影响。
