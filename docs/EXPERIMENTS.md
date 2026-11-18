# 第一组 H100 实验

目标是先建立可核对的链路：固定请求 → 预测 KV 空间 → H100 上逐步校验分配，并取得一组有限批次的性能基线。配置入口为 `configs/pilot.json`。

## 重现命令

在项目根目录使用已经配置好的 `.venv`，保留当前 `HF_HOME`：

```bash
export HF_HOME=/data/260010071/huggingface

# CPU：固定请求并计算静态内存需求。
.venv/bin/python scripts/prepare_workload.py
.venv/bin/python scripts/predict_kv.py

# GPU：须在能访问 H100 的执行上下文中运行；默认生成新的 UTC 时间戳目录。
.venv/bin/python scripts/run_h100_pilot.py

# CPU：重新分析某个已成功完成的实验。
.venv/bin/python scripts/analyze_pilot.py results/<实验目录>

# CPU：检查边界、GQA 几何、文档边界、确定性与校验和。
.venv/bin/python -m unittest discover -s tests -v
```

请求默认放到 `results/workloads/pilot-v1/`。生成器再次运行只接受完全相同的请求与 manifest；若修改生成代码、软件版本或配置，请用 `--output-dir` 指定新目录，预测器与 runner 同时用 `--trace-dir` 指向它。runner 的 `--output-dir` 必须不存在，防止混入旧结果。脚本离线读取现有 HF 缓存，不下载第二份权重。

## 请求约定

使用固定 revision 的 WikiText-103 raw **train**，按全局 Parquet 行序号识别顶层文章标题；小节标题仍属于原文章。为控制预实验规模，只取前 128 篇完整文章作为采样池，这是便利样本，不代表真实在线请求分布。

固定随机种子 5410，从单篇文章的 token 序列抽取连续片段。短输入为 192–319 token，长输入为 1280–1535 token，混合输入交替使用两类长度。每类 16 条，共 48 条，输出均为 128 token。长度随机扰动覆盖不同块边界。

保存精确 token IDs、输入长度、输出长度、文章行边界、文章文本 SHA-256、token 偏移、模型与数据 revision、库版本及整个 JSONL 的 SHA-256。推理直接消费 token IDs，不重新编码。没有聊天模板或额外 BOS/EOS；任务是原文续写的受控性能测量，不评价指令回答质量。`temperature=0`、`ignore_eos=True`，不因提前 EOS 改变输出长度。相同种子不承诺不同浮点内核的输出文本逐字一致；每条实际输出的 IDs 与哈希另行保存。

## KV 预测约定

从模型 config 读取层数、KV heads 和 head dimension。当前模型为 GQA：

```text
c_KV = 2 × 28 layers × 4 KV heads × 128 dimensions × 2 bytes
     = 57,344 bytes/token = 56 KiB/token

allocated_blocks = sum(ceil(L_i / block_size))
allocated_bytes  = allocated_blocks × block_size × c_KV
waste_bytes      = allocated_bytes − sum(L_i) × c_KV
```

`L_i` 是已写入或本步即将写入 KV 的长度。生成 O 个 token 时，最后一个 token 没有再次送进模型，因此该请求最大的 KV 长度为 `P + O − 1`。在同一时刻对各请求分别向上取整，不能先合计 token 数再取整。

`predictions.json` 包括输入全部驻留和各请求最大长度全部驻留的静态需求；后者是**上界**，实际请求可能先后结束，不能直接将其称为实测峰值预测。

2 GiB 固定预算下，块大小 16、32、64 分别得到 2340、1170、585 个块。vLLM 保留一个 null block，实际可用于请求的块数分别为 2339、1169、584。预算取整剩余空间、保留块、块内碎片分别报告。权重、CUDA Graph、临时工作区和元数据不属于请求 KV payload。

## H100 运行与采集

固定 BF16、TP=1、FlashAttention 3、CUDA Graph、2 GiB KV 预算、2048 上下文、16 活跃序列、每步最多 2048 token；关闭 prefix caching、滑动窗口、推测解码及异步调度，启用 chunked prefill。

本组使用 vLLM 同步进程内引擎，每个 workload 是一个有限 burst：所有请求在第一步计算前入队，逻辑到达时间相同。没有 HTTP 开销与 detokenization。这适合验证块分配和引擎基线，持续在线服务测量需要后续单独运行。

每个块大小使用独立进程，启动顺序按固定种子打乱。每类请求先完整预热一次，再运行单独的详细 KV probe，最后进行 3 次计时；每轮 workload 顺序打乱。3 次重复共享一个已预热引擎，不是 3 次独立进程或机器实验。

详细 probe 绑定 vLLM `0.32.0+cu129` 内部接口：在 `schedule()` 完成后、GPU 执行和完成请求释放块之前，读取每个请求的目标 KV 长度、原生 block table 长度及 pool 空闲块计数。用模型预测与两种实际块计数逐步核对；不匹配会保留证据并将配置判为失败。这里测量的是分配块数，字节数由块数与 BF16 几何换算，不能解释为 HBM 实际访存流量。

计时阶段移除详细 probe，只保留所有配置一致的轻量时间戳和逐步 scalar 状态采样。定义如下：

- TTFT：共同 burst 起点到首个输出 token，包含入队与批内等待。
- TPOT：每条请求 `(最后 token 时间 − 首 token 时间) / 127`，不代表所有单 token 间隔的尾延迟。
- 吞吐：全部成功输出 token 数 / 从开始入队到整个 burst 排空的 wall time。
- latency p95：同一 workload、block 下 3 次重复共 48 条请求的分位数。
- 吞吐 SD：3 次重复之间的样本标准差；样本量很小，不作显著性断言。

记录原始逐请求结果、逐步 KV 校验、运行配置、脚本源码副本与哈希、版本、实际 GPU UUID、启动日志和每秒 GPU 设备状态。只有日志确认相同 FlashAttention 3 和 CUDA Graph、请求完成且 KV 校验通过时，runner 才生成成功汇总。失败启动目录也保留。

## 结果范围

预期输出包含 `REPORT.md`、`summary.csv`、`summary.json`、`pilot.png`、`pilot.pdf` 和每个 block 的原始记录。`gpu.csv` 是全进程设备状态，不能把其中的静态显存占用当作活跃请求 KV 用量。`probe-*.json` 的详细采集时间不进入吞吐统计。

本组只有宽裕 KV 预算和有限 burst，不能推断内存压力下的容量、稳定在线吞吐、队列稳定性或全局最优块大小。下一步应在相同请求与后端下减少 KV 预算，再加入固定到达轨迹、足够长的测量窗口，以及随机顺序的独立进程重复。Nsight Compute 的硬件计数器权限仍需要宿主机配置，当前实验不依赖该权限。

## 第二组：KV 预算与抢占

`configs/pressure_sweep.json` 将运行配置与已冻结的请求文件分开。请求 IDs、token 内容、到达方式和输出长度保持不变，改变实际分配的 KV cache 预算：

| 输入 | 较紧 MiB | 临界 MiB | 宽裕 MiB |
|---|---:|---:|---:|
| 短 | 256 | 352 | 512 |
| 混合 | 768 | 864 | 1024 |
| 长 | 1024 | 1376 | 1536 |

每个预算对比 block 16、32、64，共 27 个条件。完整模式先执行 9 个临界条件的第一轮诊断，通过后继续其他条件及重复，总计 81 次独立进程启动。阶段内顺序按种子打乱；每次启动完整预热一次、单独 probe 一次，然后计时三次。因此每个条件最终有 3 个独立进程，每进程 3 次计时。汇总吞吐标准差以**独立进程均值**为样本，不将 9 次计时视为 9 个独立进程。

```bash
# 无 GPU 地检查实验矩阵和每个预算的静态预测。
.venv/bin/python scripts/run_pressure_sweep.py --dry-run > results/pressure-plan.json

# GPU：默认完整矩阵；每次使用新的结果目录。
.venv/bin/python scripts/run_pressure_sweep.py

# 仅执行 9 个临界条件、每个条件启动一次，用于诊断。
.venv/bin/python scripts/run_pressure_sweep.py --phase critical

# CPU：查看尚在运行的实验；输出名称均带 -partial。
.venv/bin/python scripts/analyze_pressure.py results/<实验目录> --partial
```

默认直接复用 `.venv` 和 `HF_HOME`。共享文件系统上反复启动较慢时，可选择复制完全相同的 Python、依赖和模型到本地临时目录。此步骤不升级依赖，不改写 HF 缓存，验证模型文件哈希与完整包版本清单；环境或权重变更后必须使用新的临时目录：

```bash
.venv/bin/python scripts/stage_experiment_runtime.py /tmp/ceng5410-pressure-runtime
.venv/bin/python scripts/run_pressure_sweep.py \
  --stage-manifest /tmp/ceng5410-pressure-runtime/stage.json \
  --output-dir results/h100-pressure-run1
```

本地复制只加速初始化；所有配置使用同一运行时和模型副本，加载、编译与预热均不计入吞吐。原始模型仍以 `HF_HOME` 中的固定 revision 为准。完整实验会保存 runtime stage 的模型校验记录与包清单。可用相同参数加 `--resume` 恢复中断实验；配置、请求、代码和运行时记录必须一致。失败尝试保留在独立 `attempt-*` 子目录，不会被成功重试覆盖。

第二组计时阶段对所有条件统一增加 scheduler 的轻量计数：本步执行 token 数、抢占数、调度后的驻留/等待数与占用块数。成功排空后：

```text
recomputed_tokens = sum(本次所有调度步执行 token 数) − sum(P + O − 1)
```

这个等式依赖当前关闭 prefix caching、推测解码和异步调度的设置；它是重复计算的 token 位置数，不是额外输出 token 数。详细 probe 另外跟踪每个请求执行过的最大位置，对重放区间求交，独立校验分块重算和 token 数守恒。驻留/等待平均值用调度后、执行前的状态按 engine step 时长加权。`initial_queue_ms` 只表示首次入队至首次调度的等待，不包含后续抢占等待；后续停顿反映在 TPOT 和端到端时延中。

第二组仍是有限 burst。绝对吞吐优先在本矩阵内比较，因为其计数口径比第一组增加了 scheduler 采集。报告同时保存原始时延、每次抢占和重算计数、失败/未完成信息，以及每个独立进程的结果。GPU worker 按顺序执行，每次结束检查显存释放，不并发运行模型。

## 第三组：独立 validation 请求

`configs/validation.json` 将数据划分设为 `validation`，`document_pool_size: null` 表示使用该划分的全部完整文章。`request_seed: 5411` 只控制请求的采样，原有 `seed: 5410` 继续控制推理。长度区间、输出长度与调度设置保持不变；`configs/validation_sweep.json` 复用原来的全部预算与重复次数。

生成器验证指定划分的文件集，保存 split、采样种子、文章池大小与精确来源；同样参数重复生成必须一致。原先的冻结 train trace 不会被改写。新 runner 归档实际使用的 sweep 配置和 manifest 中的 workload 配置，统计报告明确标注数据划分。逐步独立复核入口为 `scripts/verify_pressure.py`；`--check-current-source` 适用于代码未变的当前实验，历史实验应使用归档源码哈希检查，并通过 `--output` 将新核对记录写到独立路径。

完整设计、冻结规则和执行命令见 [validation 实验方案](VALIDATION_PLAN_20261115.md)。

## 第四组：冻结的开放式到达轨迹

完整运行前协议见 [在线实验方案](ONLINE_PLAN_20261115.md)，配置入口为 `configs/online.json`。复用固定版本运行时，先用 train、block 32 校准到达率，再对 validation 请求运行正式矩阵：

当前固定版本的 `CacheConfig.DEFAULT_BLOCK_SIZE` 为 16，本实验使用的 FA3/BF16 路径保留这个默认值。因此结果中的块大小对比以 block 16 为默认参考；block 32 仅用于选取并冻结到达率，不是将其称作后端默认值。

```bash
# 若容器更换，先创建并验证新的本地临时副本。
.venv/bin/python scripts/stage_experiment_runtime.py /tmp/ceng5410-online-runtime

.venv/bin/python scripts/run_online.py --mode calibrate \
  --trace-dir results/workloads/pilot-v1 \
  --output-dir results/h100-online-calibration-new \
  --stage-manifest /tmp/ceng5410-online-runtime/stage.json

.venv/bin/python scripts/run_online.py --mode online \
  --trace-dir results/workloads/validation-v1 \
  --output-dir results/h100-online-new \
  --rates results/h100-online-calibration-new/rates.json \
  --stage-manifest /tmp/ceng5410-online-runtime/stage.json

# 重算指标、审计原始 token/调度记录与到达轨迹，并生成 CSV、报告和图。
MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python scripts/analyze_online.py results/h100-online-new
```

中途检查使用 `analyze_online.py ... --partial`，其文件名均带 `-partial`，避免冒充完整结果。恢复 GPU 矩阵使用原始命令加 `--resume`；配置、源码、trace、rates 和 runtime stage 必须一致。历史源码保存在每个结果目录的 `source/`，不要用新脚本悄悄替换旧结果。

每个配置有 40 秒的 Poisson 输入，测量 `[10,40)` 内的 token 输出吞吐及完成请求率；之后的排空只用于完整观察时延。延迟队列按计划到达时间选取，TTFT 包含 step 边界接纳造成的迟到；`admission_lateness_*` 单独量化这一影响。每秒 backlog 同时包含引擎外尚未接纳的已到达请求，不能只依赖引擎 waiting 队列判断过载。单 token 间隔 ITL 和每请求平均 TPOT 分开统计。

三次独立进程重复中，每个进程以固定随机顺序测量 low/high 两个窗口，因此正式矩阵为 36 条件、54 个进程、108 个到达窗口。图表的误差条为进程间样本标准差；时延 p95 的汇总是三个进程各自 p95 的均值与标准差，不是把所有请求当作独立重复。30 秒窗口只能说明所测时间尺度内的队列行为，不能证明长期平稳。

混合输入原 1024 MiB 预算在动态驻留组合下可能仍有抢占，另加 1536 MiB 的容量充分性对照，见 [对照设计](ONLINE_CAPACITY_CONTROL_20261115.md)。使用同一个校准结果和运行时，只将 `--config` 改为 `configs/online_mixed_capacity_control.json`，并选择新的输出目录；不重新选择到达率。

## 单独采集 decode 内核时间线

`profile_decode.py` 完整预热后，用 CUDA profiler API 限定正式采集窗口。每一步在 schedule 之后标注 NVTX 范围，只有每条被调度请求均执行一个 token，且 KV 位置超过 prompt 和此前已执行的最高位置时，才标为 `decode`；单 token prefill 尾部及重算同样排除。每步同步 CUDA 以使 GPU 内核落在对应范围内；这个 profiling 的时延不进入服务吞吐统计。

```bash
mkdir -p results/profile-example
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o results/profile-example/capture \
  /tmp/ceng5410-online-runtime/.venv/bin/python scripts/profile_decode.py \
  --trace-dir results/workloads/validation-v1 \
  --output-dir results/profile-example \
  --stage-manifest /tmp/ceng5410-online-runtime/stage.json \
  --block-size 32 --budget-mib 1024

nsys export --type sqlite --output results/profile-example/capture.sqlite \
  results/profile-example/capture.nsys-rep
```

Nsight 命令和 Python worker 均需 GPU 可见的执行上下文。`--cuda-graph-trace=node` 用于捕捉 CUDA Graph 内的实际内核，而非只有整图耗时。HBM 读写字节及带宽利用率仍需 Nsight Compute 硬件计数器；没有权限时必须保留缺项。

本次完整结果见 [在线结果](ONLINE_RESULTS_20261115.md) 和 [profiling 结果](PROFILING_RESULTS_20261115.md)。复现 9 配置采集可使用下列命令；前置在线主矩阵和容量对照必须通过，并且 GPU 身份一致、空闲。输出目录必须为新目录，collector 会归档实际源码、协议、trace、日志和导出命令：

```bash
# GPU：--online-control 指向使用补充对照 config 完成的矩阵。
.venv/bin/python scripts/run_profiles.py \
  --online-main results/h100-online-new \
  --online-control results/h100-online-control-new \
  --trace-dir results/workloads/validation-v1 \
  --stage-manifest /tmp/ceng5410-online-runtime/stage.json \
  --output-dir results/h100-profiling-new

# CPU：每个配置的 SQLite 已由 collector 导出。
for capture in results/h100-profiling-new/*/capture.sqlite; do
  .venv/bin/python scripts/analyze_profile.py "$(dirname "$capture")"
done
MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python \
  scripts/summarize_profiles.py results/h100-profiling-new
```

解析器将 GPU 内核按完整 NVTX 范围归属，汇总 pure decode 的 FlashAttention forward/combine 时间，其他内核名称和原始时间线仍保留。汇总脚本验证源码与 trace 哈希、GPU、9 配置完成情况和未匹配内核数，按完整有序 context 向量寻找共同步骤，检查符号、调用数与 launch shape，并生成 JSON/CSV 和 PNG/PDF。每配置一次 capture，不用逐步方差代替独立进程变异性。

本轮两个在线矩阵的 `source/` 保留实际运行时的源码；测量全部结束后，才更新根目录分析与 profiling 代码。最终后处理副本在 `analysis_source/`，哈希及纯绘图更新在 `analysis-metadata.json`；主矩阵的原统计字段核对未变。历史恢复仍须使用其完整归档源码，不能直接以当前根目录源码通过旧 fingerprint。
