# CENG5410 · PagedAttention on H100

Group 16 研究 KV cache 的块大小如何影响 H100 上的显存利用率、吞吐量和延迟。

截至 2026 年 11 月 15 日，已完成环境与数据准备、预实验、train/validation 预算矩阵、持续到达实验和代表性 decode 时间线。在线主矩阵与补充对照共 **42 个条件、63 个独立进程、51,030 条请求**，失败与排空后未完成均为 0；9 个 profiling 配置已解析 1,506 个纯 decode 步。**HBM 实际流量／带宽仍因 `ERR_NVGPUCTRPERM` 缺失，proposal 尚有这一测量项未完成。**

核心结果：KV 分配模型在独立 trace 上继续成立；抢占边界随请求分布和动态驻留改变；容量足够且零抢占时，高 offered load 仍可能持续积压。现有数据不支持通用最优块大小。先读 [综合结论](docs/EXPERIMENT_SUMMARY.md)、[在线结果](docs/ONLINE_RESULTS_20261115.md) 和 [profiling 结果](docs/PROFILING_RESULTS_20261115.md)；逐项覆盖见 [proposal 状态](docs/PROPOSAL_STATUS.md)。此前证据见 [独立验证](docs/VALIDATION_RESULTS_20261115.md)、[train 预算](docs/PRESSURE_RESULTS_20261113.md) 与 [预实验](docs/PILOT_RESULTS_20261113.md)。

GitHub 同步了已完成实验的报告、PNG/PDF 图、CSV/JSON 汇总、冻结请求与到达轨迹、源码快照、逐进程报告及审计记录。完整逐 token/逐步原始测量和 Nsight 二进制时间线保留在实验环境，未加入 Git；具体范围见 [结果快照说明](results/README.md)。下载仓库后，可用 `python3 scripts/verify_published_results.py` 在无 GPU、无第三方依赖的环境中检查快照文件完整性。

## Proposal

- [10 月 6 日晚保存的 PDF](proposal/CENG5410_proposal.pdf)
- [早期草稿 PDF](proposal/draft/main.pdf) 和 [同日编辑的 LaTeX 源文件](proposal/draft/main.tex)

晚版 PDF 的封面与草稿有差异。仓库里的 LaTeX 文件来自原 proposal 仓库。

## 可复现请求 → KV 预测 → H100 实测

实验入口为 [configs/pilot.json](configs/pilot.json)，方法与指标口径见 [实验说明](docs/EXPERIMENTS.md)。第一组固定 Qwen2.5-7B-Instruct、BF16、FlashAttention 3、2 GiB KV 预算，对比 block size 16、32、64。短、长、混合输入各 16 条，每条固定输出 128 token，每种配置预热后重复计时 3 次。

```bash
# 当前 HF_HOME 内已有固定版本模型和 WikiText 数据。
.venv/bin/python scripts/prepare_workload.py
.venv/bin/python scripts/predict_kv.py

# 需要能访问 H100；结果默认进入新的 UTC 时间戳目录。
.venv/bin/python scripts/run_h100_pilot.py
```

生成器保存准确 token IDs、文档边界、随机种子、版本和哈希，重复生成必须完全一致。预测器从实际模型配置推导 56 KiB/token，并分别计算块取整、内部碎片及保留块。runner 将逐步 KV 分配校验与计时分开，保存逐请求数据、GPU 状态、配置和代码副本，完成后生成报告、CSV/JSON 和 PNG/PDF 图。

这组采用同步进程内引擎的有限 burst，包含排队与入队开销，不包含 HTTP 和 detokenization；吞吐不等价于持续在线服务的稳定吞吐。各请求最大 KV 长度之和是静态上界，逐步实测通过实际存活请求的长度与块分配核对。

第二阶段入口为 [configs/pressure_sweep.json](configs/pressure_sweep.json) 和 `scripts/run_pressure_sweep.py`：复用同一份请求，比较三档实际 KV 预算，增加抢占、重算 token 和等待指标。完整矩阵包含 27 个条件，每条件 3 次独立进程启动；先运行 9 个临界条件诊断。本次矩阵已全部完成，见 [结果与图表](docs/PRESSURE_RESULTS_20261113.md)。具体命令、本地临时缓存和恢复方式见 [实验说明](docs/EXPERIMENTS.md)。

第三阶段使用 [configs/validation.json](configs/validation.json) 和 [configs/validation_sweep.json](configs/validation_sweep.json)，在不调整预算与调度设置的前提下，从 validation 全部 60 篇文章中重新采样。独立请求种子为 5411，推理种子仍为 5410；test 分区未使用。81 次运行已全部完成，见 [验证结果与容量对照](docs/VALIDATION_RESULTS_20261115.md)。运行前冻结规则和复现命令见 [实验方案](docs/VALIDATION_PLAN_20261115.md)。

第四阶段使用 [configs/online.json](configs/online.json)，比较 3 类输入 × 2 档预算 × 2 档到达率 × 3 个块大小，每条件三次独立进程重复。到达率在 train/block 32 上校准，正式运行复用 validation token IDs；Poisson 到达时间表在块大小、预算和重复之间固定。吞吐统计只使用持续输入的墙钟窗口，时延保留后续排空，另报积压增长、失败与未完成请求。详见 [在线运行前协议](docs/ONLINE_PLAN_20261115.md) 和 [复现命令](docs/EXPERIMENTS.md)。

主矩阵 36 条件及 mixed / 1536 MiB 补充对照 6 条件均已结束并审计通过。随后单独采集 mixed / 768、mixed / 1536、long / 1536 MiB 的三个块大小，比较相同 batch/context 的 attention 内核时间，保留 Nsight 原始文件、SQLite、源码及图表。采集入口为 `scripts/run_profiles.py`，解析与汇总为 `scripts/analyze_profile.py`、`scripts/summarize_profiles.py`；每配置只有一次 capture，用于解释性观察。

## Python 环境

项目使用 uv 管理的 Python 3.11.15（版本固定在 `.python-version`），运行时位于 `.python-runtime`，虚拟环境位于 `.venv`。只需下载和读取数据时，在项目根目录执行：

```bash
UV="$HOME/.local/bin/uv"
PYTHON_HOME="$PWD/.python-runtime"
export UV_CACHE_DIR="$PWD/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$PYTHON_HOME"
# 当前网络访问 PyPI 超时，使用已验证可用的 HTTPS 镜像。
export UV_DEFAULT_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"

PYTHON_VERSION="$(cat .python-version)"
"$UV" python install "$PYTHON_VERSION" --install-dir "$PYTHON_HOME" --no-bin
# 仅首次创建；已有 .venv 时跳过此行。
"$UV" venv --managed-python --python "$PYTHON_VERSION" --seed --prompt CENG5410 .venv
source .venv/bin/activate
"$UV" pip install --python .venv/bin/python -r requirements.txt
```

`requirements.txt` 包含 PyArrow 和已有下载依赖。Python 运行时、虚拟环境及 uv 缓存均已加入 Git 忽略规则。环境创建完成后，每次进入新终端只需执行 `source .venv/bin/activate`；后续安装依赖也可显式指定 `uv pip install --python .venv/bin/python ...`。

## GPU 实验环境

当前容器可访问一张 NVIDIA H100 80GB HBM3，容器内 CUDA 逻辑编号为 `0`。NVIDIA 驱动为 `580.95.05`，系统 CUDA Toolkit 为 `12.9`，已提供 Nsight Systems 和 Nsight Compute。Codex 的受限执行沙箱会隐藏 NVIDIA 设备；在 Codex 内运行下面的 GPU 命令时，需要使用允许访问容器设备的执行上下文（`require_escalated`）。普通终端先用 `nvidia-smi` 确认设备可见。

完整环境固定为 vLLM `0.32.0+cu129`、PyTorch `2.13.0+cu129`、Transformers `5.19.0`，并包含 datasets、PyArrow、NumPy、Pandas、SciPy、Matplotlib 和 pytest。vLLM 使用官方固定 commit 下的 x86_64 CUDA 12.9 wheel，PyTorch 也选择 `cu129`，以配合现有 Toolkit；vLLM 与 PyTorch 的版本须一起升级。参见 [vLLM 安装说明](https://docs.vllm.ai/en/v0.32.0/getting_started/installation/gpu/)。

```bash
# 项目根目录；可复用已有 .venv。
bash scripts/setup_gpu_env.sh
source .venv/bin/activate

# 实际执行 BF16 GPU 运算，检查 tokenizer、Parquet、绘图与软件版本。
python scripts/check_environment.py

# 加载 HF_HOME 内的 Qwen，启动临时本地服务并执行两条推理请求。
python scripts/smoke_vllm.py
```

安装入口为 [requirements-gpu.txt](requirements-gpu.txt)。安装脚本优先使用完整锁定的 `requirements-gpu.lock.txt`，并显式指定 `--torch-backend=cu129`；`UV_DEFAULT_INDEX` 可覆盖默认软件镜像。项目缓存和虚拟环境位于同一文件系统，已确认支持硬链接，脚本用 `--link-mode=hardlink` 覆盖当前环境的 `UV_LINK_MODE=copy`，避免共享文件系统上缓慢的逐文件复制。脚本不会重建已存在的虚拟环境；若它的 Python 版本或来源不符，会报错。

当前代理环境中，uv 直接访问官方 vLLM wheel 端点会超时，而 curl 可正常下载。因此脚本先用 curl 将锁定的 wheel 下载到 `.cache/wheels/`，验证 SHA-256 后交给 uv 本地安装；已有且校验通过的文件会直接复用。建议使用安装脚本，不要直接对锁定文件运行 `uv pip install -r`。

环境检查保存 `results/environment.json`。推理检查默认使用 BF16、FlashAttention 3、block size 16、2 GiB KV cache、2048 token 上下文和最多 8 条并发序列；保留默认编译与 CUDA Graph 路径，首次启动需要编译。检查要求两条请求各输出 32 token、答案符合预期、日志确认 FlashAttention 3 和 CUDA Graph，并验证 `/metrics`；服务日志、响应和指标保存在 `results/smoke-vllm/`，结束后清理本次启动的服务。`--eager` 仅用于诊断，`--output-dir` 可保留不同运行记录；默认启动超时为 1200 秒，适应共享文件系统的首次加载与编译。

上述 smoke 检查验证环境与推理链路。性能预实验使用前述独立 runner，统一请求、后端、预热和测量口径。编译缓存保存在项目 `.cache/`，原始模型与数据继续使用现有 `HF_HOME`。

本次使用的 FlashInfer sampling 内核通过本机 CUDA 12.9 工具链编译；脚本设置 `FLASHINFER_WORKSPACE_BASE` 将其缓存放到项目 `.cache/flashinfer/`。首次运行可能提示没有安装 FlashInfer 预编译内核全集，并执行 JIT 编译；后续复用本机缓存。固定后端的功能验证不要求安装其他 GPU 架构的预编译内核包。

推理检查使用 `ignore_eos=True` 强制生成 32 token，以验证固定输出长度的链路；有效回答之后可能继续生成文本，这一步不作为生成质量评估。

本机的 vLLM 0.32 在服务终止阶段仍记录 `EngineDeadError` 和 semaphore 清理提示；本次推理和指标检查均已通过，结束后另行确认无 GPU 计算进程、显存占用为 0 MiB。退出日志保留在 `results/smoke-vllm/server.log`。

性能分析预检：Nsight Systems `2025.3.1` 已成功采集一次 CUDA 运算的时间线；Nsight Compute `2025.2.1` 可启动，但采集硬件计数器返回 `ERR_NVGPUCTRPERM`。带宽、缓存命中率等硬件计数器实验需要宿主机管理员开放 NVIDIA profiling 权限，普通推理与服务指标测量可继续进行。原始记录在 `results/nsys-preflight.log`、`results/nsys-preflight.nsys-rep` 和 `results/ncu-preflight.log`；该预检使用容器原有 Python/PyTorch，仅检查工具与驱动权限。

## 模型和原始数据

- 模型：[Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)，下载原始 Safetensors 权重、配置和 tokenizer，用于 BF16 实验。
- 文本：[Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) 的 `wikitext-103-raw-v1`，仅下载该子集的 train、validation、test Parquet 文件和数据说明。

WikiText 提供受控长度实验的文本来源。请求生成器用模型 tokenizer 构造短、长和混合输入，并保存逻辑到达时间和输出长度。Parquet 中的一行不等于一个完整长请求，生成器按文章边界组合文本，每个片段均取自一篇文章。train 用于预实验，validation 用于后续采样与模型验证，test 保留给冻结参数后的验证；语料不被视为真实在线到达轨迹。

仓库、固定 commit、文件大小及校验值保存在 [下载清单](configs/hf_assets.json)。下载脚本要求显式设置 `HF_HOME`；当前环境为 `/data/260010071/huggingface`。模型与原始数据均进入 `$HF_HOME/hub` 的标准 Hugging Face 缓存，不复制到项目目录。即使另设 `HF_HUB_CACHE`，本脚本仍使用 `$HF_HOME/hub`。

```bash
# 先按上面的步骤建立项目环境。

# 无网络、无写入地查看下载计划。
.venv/bin/python scripts/download_assets.py --dry-run

# 下载全部资源，并验证大文件 SHA-256 和普通文件 Git blob SHA-1。
.venv/bin/python scripts/download_assets.py --verify-hashes

# 也可以单独下载模型或数据集。
.venv/bin/python scripts/download_assets.py --only model
.venv/bin/python scripts/download_assets.py --only dataset

# 离线检查；文件缺失、大小或校验值不符时返回非零退出码。
.venv/bin/python scripts/download_assets.py --check --verify-hashes
```

脚本默认 4 个下载线程，失败最多尝试 3 次，可用 `--workers` 和 `--attempts` 调整。中断后重跑同一命令会复用完成的缓存文件，并由 Hugging Face 下载器处理可恢复的传输。默认检查文件大小；`--verify-hashes` 会读取全部文件做完整性检查。若已有缓存校验失败，脚本报错并保留原文件，避免自动修改其他项目共享的缓存。

代理沿用环境中的 `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY`；下载依赖包含 SOCKS 支持。默认使用官方 Hugging Face 端点，也可在启动 Python 前显式设置 `HF_ENDPOINT`。脚本不修改 shell 配置或全局代理。

成功后，本机路径和验证记录写入 `$HF_HOME/ceng5410/downloads/model.json` 与 `dataset.json`，其中 `snapshot_path` 可直接用于后续加载。路径按固定 commit 保存；后续不要改用未锁定版本的 `main`。原始数据在 Hub 缓存中，后续 `datasets` 生成的 Arrow 缓存应另设为 `$HF_HOME/datasets`。

```python
import json
import os
from pathlib import Path
from datasets import load_dataset

hf_home = Path(os.environ["HF_HOME"])
record = json.loads((hf_home / "ceng5410/downloads/dataset.json").read_text())
raw = Path(record["snapshot_path"]) / "wikitext-103-raw-v1"
dataset = load_dataset(
    "parquet",
    data_files={split: sorted(str(p) for p in raw.glob(f"{split}-*.parquet"))
                for split in ("train", "validation", "test")},
    cache_dir=str(hf_home / "datasets"),
)
```

下载不依赖 CUDA、vLLM 或 `datasets`；上面的数据加载示例才需要 `datasets`。检查脚本行为可运行 `python -m unittest discover -s tests -v`。

## 课程要求

最终项目须在 2026 年 12 月 13 日 23:59（香港时间）前通过 Blackboard 提交。[截止时间](https://seanzw.github.io/courses/ceng-5410/2026-fall/#important-dates) · [项目要求](https://seanzw.github.io/courses/ceng-5410/2026-fall/#course-projects)
