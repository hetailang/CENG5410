# 已完成实验的结果快照

此目录保存 2026-11-13 与 2026-11-15 实验的 GitHub 快照，发布整理日期为 2026-11-18。实验结果和原始测量内容未因发布而重算或改写。项目的科学结论见 [综合报告](../docs/EXPERIMENT_SUMMARY.md)，HBM 硬件计数器未取得的状态继续保留。

| 实验 | 快照目录 | 阅读入口 |
|---|---|---|
| 预实验 | `h100-pilot-20261113-v3` | [报告](../docs/PILOT_RESULTS_20261113.md) |
| Train 预算扫描 | `h100-pressure-20261113-v1` | [报告](../docs/PRESSURE_RESULTS_20261113.md) |
| 独立 validation | `h100-validation-20261115-v1` | [报告](../docs/VALIDATION_RESULTS_20261115.md) |
| 到达率校准 | `h100-online-calibration-20261115-v1` | [冻结到达率](h100-online-calibration-20261115-v1/rates.json) |
| 在线主矩阵、容量对照与合并结果 | `h100-online-20261115-v1`、`h100-online-capacity-control-20261115-v1`、`h100-online-combined-20261115-v1` | [报告](../docs/ONLINE_RESULTS_20261115.md) |
| Decode profiling | `h100-profiling-20261115-v1` | [报告](../docs/PROFILING_RESULTS_20261115.md) |
| HBM 权限预检 | `h100-ncu-preflight-20261115-v1` | [权限记录](h100-ncu-preflight-20261115-v1/report.json) |

## 已纳入 Git 的内容

- 正式报告、汇总 CSV/JSON、每进程统计、PNG/PDF 图、审计和来源核对记录。
- 精确 token-ID 请求、manifest、预测结果、在线到达时间表、实际配置与运行前协议。
- 各实验的 `source/`、`analysis_source/`，保留实际测量和后处理代码；历史源码哈希不改写。
- 成功运行的 `report.json`、`settings.json`、GPU 遥测与 worker 日志。
- Profiling 的逐步分类、内核名称、`kernel-analysis.json`、`decode-steps.csv`、匹配步骤和采集日志。
- 原始环境检查、成功 smoke 的小型记录以及性能工具预检文本日志。

完整文件列表、字节数与 SHA-256 在 [published-manifest.json](published-manifest.json)。在仓库根目录运行：

```bash
python3 scripts/verify_published_results.py
```

该命令只校验快照文件是否完整，不需要 GPU 或额外 Python 包，也不代表重新执行了科学实验审计。各阶段的 `verification.json` 是原实验环境中对完整原始记录执行审计后保存的证据。

## 仅保留在原实验环境的内容

完整原始记录位于原工作区 `/data/260010071/CENG5410/results/`。本次没有将以下文件加入 Git，也没有从本地删除：

- 在线每请求逐 token 时间与全部调度步的大型 `online-low.json`、`online-high.json`。
- Burst 的详细 `probe-*.json`、`timing-*.json`，以及 profiling 的完整 burst 输出。
- Nsight 的 `capture.nsys-rep`、`capture.sqlite` 等二进制记录。
- 运行中的 `*-partial.*` 快照、已中止的早期接口适配尝试。

因此，仅凭 GitHub 快照不能重新执行依赖这些原始输入的完整审计，或从 Nsight SQLite 重新提取内核。完成这些操作需要原实验环境中的完整文件，或依照 [实验说明](../docs/EXPERIMENTS.md) 在新结果目录重新测量。已有 `kernel-analysis.json` 可供 `scripts/summarize_profiles.py` 重新检查匹配上下文并生成 profiling 汇总图。

虚拟环境、Python 运行时、编译缓存、本机代理配置、模型权重和原始 WikiText Parquet 不在快照内。模型与数据的固定版本、下载入口及校验清单保存在项目配置中；原副本位于 `HF_HOME`。JSON 中的旧绝对路径及 GPU UUID 是来源记录，不要求在其他机器上复用这些路径。

`results/` 默认仍由 `.gitignore` 忽略，当前审核过的文件显式加入版本控制；未来的新测量不会自动被整目录提交。
