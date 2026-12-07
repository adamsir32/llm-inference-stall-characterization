# Phase 2 复现说明

在本分支仓库根目录运行下列命令。原始计时使用纳秒；各表用字段后缀标明单位。实验分支以 Phase 1 的 `24a924e` 为基础。

## 从发布数据重建

```bash
python3 -m venv .analysis
source .analysis/bin/activate
python -m pip install numpy matplotlib mistune
sha256sum -c phase2/SHA256SUMS
bash phase2/analysis.sh
python phase2/verify.py
```

`phase2/raw/` 保存请求发布时间、返回 token ID 摘要、步骤、时间锚、采样区间、逐条 CUPTI/Nsight 事件、图克隆和前驱、计数器 CSV、逐 CTA 标记及失败尝试。`nsys_source.json` 标识 H100 上的源 SQLite。公开导出保留用到的整数时间戳与 kernel 符号。本机路径、模型权重与 profiler 的主机元数据留在测量机。图表有 PNG、PDF 两种格式；HTML 将图像嵌入文件，可离线阅读。

## 新建 H100 运行目录

需要 NVIDIA H100、可用的真实模型、CUDA 12.8 的 Nsight 与 CUPTI 开发包、两个独立的 Python 3.12 环境及 CUDA 13 用户态 toolkit。版本、权重和安装命令见[环境说明](../REPRODUCE.md)、[软件清单](../results/software)与[本轮实测版本](raw/environment.json)。单卡、多进程服务、TP=1。模型许可按原发布者要求办理。

```bash
repo=$(git rev-parse --show-toplevel)
mkdir -p ~/zzy
run=$(mktemp -d ~/zzy/stall-phase2-XXXXXXXX)
git -C "$repo" archive HEAD -- guard.py 'phase2/*.py' 'phase2/*.cc' 'phase2/*.cu' 'phase2/*.sh' 'phase2/*.txt' 'phase2/sgsite/*.py' phase2/report_text.md phase2/REPRODUCE.md results tables/gaps_over20us.csv.gz tables/warp.csv | tar -x -C "$run"
cd "$run"
export BASE=/path/to/existing/phase1/environment
export GRANITE=/models/granite-moe-1b
export LLAMA=/models/Llama-3.1-8B
export P2_DENSE_LOCK="$repo/phase2/raw/dense_checkpoints.json"
(cd "$GRANITE" && sha256sum -c "$repo/results/software/granite_weights.sha256")
(cd "$LLAMA" && sha256sum -c "$repo/results/software/llama_weights.sha256")
bash phase2/run.sh
```

`BASE/local/{vlatest,sglatest,toolkit,compat}` 来自上一阶段环境。Qwen 通过 `fetch_dense.py` 获取，并记录 revision、文件大小与 SHA-256。复跑后应与发布的 [Qwen 清单](raw/dense_checkpoints.json) 比较。下载信息与实际模型输入分开。所有对模型源码的拦截都限于当前 Python 进程。CTA 插桩将带计时的源码副本写在新目录的 `local/`。脚本不重配系统或 GPU。运行前、运行期间的守卫会检测外部 GPU 作业；GPU 有外部工作时保留失败记录并在可用时重跑。

新采集结束后，脚本在 `local/public-report-*/` 中创建可复核的报告树，保留 `phase2/raw/` 内的原始测量。脚本会验证清单、时间分区、生成结果和物理拷贝字节。报告表格和图表从该次数据重算；正文中引用的具体实验数字对应本分支发布的数据，换机器或版本复跑时应对照新表重新解读。

## 单独重跑

先执行 `source phase2/env.sh`。直接引擎用例文件每行依次为模型、执行模式、仪器、独立批号、B×上下文列表、输出长度。例如 `granite native normal 0 8x1024 128`。运行 `python3 phase2/schedule.py 自定义列表.txt` 前在新运行目录执行 `bash phase2/build_collector.sh`。按 run 名跳过已成功的用例；中途失败目录以时间戳保留。

| 入口 | 实际工作 |
|---|---|
| engine.py、forward.py、http2.py、sgdirect.py | 原生生成、逐 token 计时、实际 Dense/MoE 模型前向与服务 |
| collector.cc、topology.py、sgdecode.py | GPU 活动、Graph Exec/Node/Clone、带类型的依赖边、SGLang 解码门控 |
| graph.cu、micro.sh | 自建 CUDA Graph；独立 CUDA Event、Systems 图/节点跟踪和 CTA 计时 |
| restore2.py、extra.sh、final.sh | 原生 KV 卸载、成对 resident/restore、异步、同步与同轮加载预算 |
| kv_cupti13.sh、private_summary.sh | CUDA 13 的 H2D 活动字节对账，以及汇总请求独立缓存命名空间的任务对照 |
| probes.txt、crossover.py、fast_controls.txt | 冻结同一步的真实 Graph 并分三段测量追踪扰动，以及小 Dense 和 FP8 模型的对照 |
| cta.py、cta_jobs.txt、ncu.sh、eager_counters.sh | 真正 MoE 投影的 CTA 原位标记，以及独立 NCU 作业 |
| export_traces.py、release.py | SQLite 事件导出、原始数据压缩、SHA-256 和失败审计 |

## 计量口径

- 请求级 TCT 是一波内最早发起到最后一份有效输出，SGLang 直接 API 记录整次返回。各 HTTP 客户端独立收流。TPOT 由请求首末有效输出及 token 数计算，流式传输可能聚合 token。FINAL_ONLY 没有逐 token 发布时间。
- 表内 `blocks` 为独立进程数，`_lo/_hi` 为各进程中位数的最小/最大值。相同环境中第二次波次不算独立重复。GPU 活动取所有 stream 并集，CPU 嵌套区间按最内层拆分。`control_path_ns.csv.gz` 均可逐步加回窗口总时长。
- `node_readiness.csv.gz` 用同一次提交、克隆到模板映射及所有可观测普通前驱建立就绪见证。Graph 根节点和特殊边没有足够证据。`known_ready_global_blank_us` 是就绪区间与全设备空窗的交集并集。graph 级 trace 的内部字段留空。SGLang `sg_granite_cupti` 记录首次波次的分段 Replay；`sg_granite_decode` 由实际 batch 的 is_decode() 门控，仅后者进入解码归因。
- `restore_events.csv` 按 job ID 归并到 donor。单个实验内所有 token 的输出摘要可交叉校验。实际收通知后的合法入口与 worker 已完成、scheduler 尚未收到时出现的调度轮次分开计数。`physical_marker` 有匹配的 CUDA copy activity 时取 activity 末端，否则取同流后置事件。最早 attention 是该请求所在 batch 的消费边界。
- NCU 的 kernel replay、带标记的 Triton、NVTX/CUPTI、正常请求由独立运行承担。计数器缺失、权限和回放失败均按空值发布。将局部占用换算成端到端可节约时间需要独立干预。
