# 复现实验

在仓库根目录执行命令。公开数据包含三种来源。本轮 H100 的逐次记录在 `study/raw/`，同机上轮 vLLM/SGLang、逐 CTA 与投机验证在父提交，DSA 的早期性能计数来自另一份固定提交。下列离线分析只读这些文件。[本轮清单](SHA256SUMS) · [父实验环境与复现](../phase2/REPRODUCE.md) · [DSA 固定来源](reference/dsa/source.json)

## 由公开数据重建

```bash
git clone --branch experiment/h100-work-accounting https://github.com/adamsir32/llm-inference-stall-characterization.git
cd llm-inference-stall-characterization
python3 -m venv .analysis
source .analysis/bin/activate
python -m pip install matplotlib numpy mistune
sha256sum --quiet -c study/SHA256SUMS
bash study/analysis.sh
```

分析用 Python ≥3.11。报告填写程序从 CSV 取数。HTML 将图像和样式嵌入文件，可离线读取。图的 PDF 版本也保存在 figures。完整性程序核对原始清单、参照来源、请求位置、时间分区及统计覆盖；对数值路径改变的输出公布相等数量。

## 在 H100 建立新测量目录

环境为单张 H100 PCIe。先准备已经验证可用的 vLLM、模型和 DSA 算子环境。驱动、torch、vLLM、热路径源文件 SHA、模型 config 摘要见原始环境记录。模型各权重文件的摘要见仓库根目录的 results/software。DSA 环境构建及 FP8 分页实现见固定版本。[硬件与软件](raw/environment.json) · [DSA 源工程](https://github.com/adamsir32/agent-cpu-gpu-dag-phase1/tree/dc2655d9b2aeead8957b7777ca7937a2b56295fc/reuse)

```bash
repo=$(git rev-parse --show-toplevel)
mkdir -p ~/zzy
run=$(mktemp -d ~/zzy/work-accounting-XXXXXXXX)
git -C "$repo" archive HEAD -- guard.py phase2/env.sh phase2/guarded.py phase2/build_collector.sh phase2/collector.cc 'study/*.py' 'study/*.sh' 'study/dsa/*.py' | tar -x -C "$run"
cd "$run"
export BASE=/path/to/phase1-run-with-local-vlatest-toolkit-compat
export GRANITE=/path/to/matching-granite-moe-1b-checkpoint
export LLAMA=/path/to/matching-Llama-3.1-8B-checkpoint
export DSA=/path/to/previous-dsa-reuse-run
export DSAPY=/path/to/its/python
export P2="$run"
(cd "$GRANITE" && sha256sum --quiet -c "$repo/results/software/granite_weights.sha256")
(cd "$LLAMA" && sha256sum --quiet -c "$repo/results/software/llama_weights.sha256")
source phase2/env.sh
bash phase2/build_collector.sh
bash study/install_range_tool.sh
bash study/run_all.sh
```

已有完整 Phase 2 环境时也可用原目录作 P2，复用已有 collector13.so。BASE/local/vlatest 包含服务依赖与 CUDA 13 用户态兼容库。DSA 使用另一套已验证的环境；所需的 DeepGEMM、FlashInfer、FlashMLA、选择算子及缓存路径由 study/dsa.sh 设置。权重摘要相等才是相同 checkpoint。需要当前用户能访问 GPU 性能计数器。

所有 GPU 运行经过 phase2/guarded.py，检测到其他计算进程时每半小时复查；执行中遇到外部作业会停止自己的进程组并保留重试记录。成功测量保存在本次全新目录的 phase2/raw。普通波次计时、CUPTI、NCU 内核计数、完整 forward 的 NCU app-range 以及路由捕获均使用独立进程。每个阶段默认跳过已有的完成标记。复测同一用例时应新建运行目录。

| 目的 | 入口 | 可以核对的数据 |
|---|---|---|
| 原生推理、前缀复用、两轮 Agent | bash study/run.sh screen | waves、requests、tools、calls、activities |
| MoE 的分组和投影对照 | bash study/run.sh moe 和 bash study/tiles.sh | routes、expert_events、grid_changes、输出 ID 摘要 |
| 模块与整步的设备计数 | bash study/ncu.sh 和 bash study/range.sh | operand 或 selected、原始 NCU 指标、scope 与 kernel 名 |
| 真实物理 KV 页及等命中对照 | study/run_all.sh 中 pages 段和 bash study/alias.sh | pages、block size、等输入/等命中、完整 forward 流量 |
| 稀疏索引真实单层链 | bash study/dsa.sh | chain、stages、correct |

## Attention 追加验证

在实际 FA3 Decode 主核发现有效计算量与 Tensor 运算数量存在差距后，单独运行 `bash study/attention.sh`。每个独立批次以轮换顺序执行 FA3、FlashInfer Tensor Core 与 FlashInfer CUDA Core 三种已实现的后端；每种后端各有一个单独的 CUPTI 符号验证进程。每次新引擎记录解码包装器的实际模式。等工作量、响应 ID 摘要、完整波次、TPOT 与两轮 Agent 的结果分别比较。此项追加筛查单独记录，初始 93 项测量的定义保持一致。

独立采集的 24 个模块计数进程使用 NCU 2025.1.1。27 个完整 forward 范围（含 6 个等命中页对照）使用实验目录中的 NCU 2025.3.1，安装脚本校验下载包 SHA-256。旧版采集完整范围的失败尝试留在审计记录。FlashInfer CUDA Core 路径将 vLLM 表示自动分片的 -1 传为兼容的 None，FlashInfer 在内部将它还原为 -1。每个成功进程校验运行中的 wrapper，CUPTI 另存实际核名。初次失败后补跑的进程在时间上晚于其他两臂，时钟、温度等时间漂移属于限制。[源码证据](raw/attention_source.json) · [后端适配](attention_control.py)

完整发布另执行 `python study/verify.py --release`，核验 93 个原始用例、12 个追加用例、51 个非空硬件计数进程和 27 次独立整步采集。

## 导出新的原始数据

```bash
python3 study/export.py phase2/raw local/public-data-01
(cd local/public-data-01 && mkdir -p study && ln -s ../raw study/raw && sha256sum --quiet -c SHA256SUMS)
```

使用不同目录名导出每次快照。export.py 给 CUPTI 事件做无损 gzip，对 profiler 输出的本机进程路径脱敏并保留源文件 SHA。要分析新采集，可为发布分支再建一个工作树，在该工作树根目录设置 `WORK_RAW` 为新导出的 raw 绝对路径、`WORK_SUMS` 为同级 SHA256SUMS，运行 analysis.sh。历史参照持续使用固定提交。具体结论及正文中点名的硬件条件对应发布版本，新采集的结论需要结合新表重新解释。
