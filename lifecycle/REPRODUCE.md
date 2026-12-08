# 复现方法

本实验使用一个共享的 vLLM 服务进程组，每个真实 Agent 在独立客户端进程内运行。服务器入口是新实验目录。历史实验目录只提供输入和环境。检查项目固定提交、GPU 空闲情况和模型文件后运行以下命令。

```bash
cd ~/zzy/experiments/agent_kv_lifecycle_20261208
bash src/build.sh
python3 src/run_suite.py
python3 src/extra_profiles.py
python3 src/alignment_suite.py
python3 src/alignment_counted.py
```

启动器按进程组串行运行。检测到外部计算进程时等待 1800 秒；运行时复查，在外部进程出现时停止本轮自己的负载。每个条件和尝试有独立目录。成功条件有 `done.json`，失败保留 stdout、stderr 和错误记录。框架日志含私有路径，公开时只选取本实验的测量字段。

两个暂停发生在原生 canonical 多进程服务退出时。凭同一次服务日志中的 worker PID 和结束时间，核实为本实验正在退出的进程。公开门禁表分别记录最初检测数、核实的自身 worker 数和外部数。启动器现按 PID 与进程出生时间等待本服务子进程退出。[门禁记录](raw/gpu_gate.jsonl)

## 环境和输入

独立复现可将 `raw/workflow-source.tar.gz` 解至 `$AGENT_SOURCE`。包中包含本次使用的工作流代码、上游许可证、六个固定问题、LabelPack 测试仓库、聊天模板，以及各文件 SHA-256。已在独立解包目录验证三个工作流入口的导入。将 `CHAT_TEMPLATE` 指向解出目录的 `chat-template.jinja`。从 HotpotQA 官方获取 distractor 开发集，以解出的 `agents/build_corpus.py <开发集JSON> $AGENT_SOURCE/agents/hotpot.sqlite` 重建全文检索库，并按 `agents/corpus_manifest.json` 核对输入和数据库的散列值。权重由复现方按 Llama 许可证提供。[HotpotQA 数据集及许可证](https://hotpotqa.github.io/)

- `PHASE1` 默认指向同级 `inference_stalls_v1`。服务使用其中的 `local/vlatest`、CUDA 13 Toolkit 及前向兼容库。驱动能力和运行时版本分别记录。
- `LLAMA` 指向 Llama-3.1-8B BF16 权重。共享服务沿用原实验的基础模型和聊天模板。用 `CHAT_TEMPLATE` 指定模板，端口使用回环地址 19417 和 19418。
- `AGENT_SOURCE` 为历史 `h100_fine_grained_agent_*` 根目录，包含 `agents/workload.py`、SQLite 工具语料、`study_trace.py`、Mini-SWE-Agent 源码和 LabelPack 固定题。默认客户端环境为 `~/lujunqi/.venv-bench/bin/python`，可通过 `AGENT_PY` 和 `MINI_PY` 指定。
- C++ 微基准使用 CUDA 12.8、固定 32 MiB 总净荷。双向情形每个方向 16 MiB。模式编码 0/1/2/3/4 对应逐块、Driver Batch API、预实例化 Graph、8 CTA 和 114 CTA 的 SM 拷贝。方向 0/1/2 对应 H2D、D2H、双向。布局 0 顺序、1 目标置换。置换是受控变量，与真实 KV 的层布局分别解释。
- 单独计时 API 提交、包含完成等待的墙钟和各流 Event 区间。Graph 实例化在稳态计时外。`host_calls` 只数工作提交，Event 和同步 API 除外。双向总带宽按共同墙钟计算。提交墙钟可能含驱动背压，不能直接解释为纯 CPU 命令生成时间。
- Live 采集区分 GPU 命中、连接器外部可用 token、实际创建的恢复 job 和已完成字节。CPU 的已占 chunk 与可淘汰 chunk 分别记录。GPU 引用中物理页、释放后仍有哈希的页、已淘汰的页分别记录。物理页可共享。
- `src/operators.py` 使用 BF16 实际权重和嵌入。GQA 的 PyTorch SDPA 对照在计时外展开 KV 头。与真实 vLLM 分页 Attention 的结果分别报告。CUDA Event 测量两条流的交集，单独复制和单独算子均有对照。CUPTI 重型观测另起服务进程。

## 重建数据表和独立 HTML

从仓库的 `lifecycle/` 目录运行 `python src/rebuild.py` 可解包校验原始数据，依次重建表、图和独立 HTML，再检查生成序列、字节数和报告链接。以下命令列出各阶段；只有重新抽取历史会话的步骤需要旧工作区。

```bash
# 从 lifecycle 目录运行。FINE、DECODE 指向历史工作区，其他目录用于补全逐会话原始事件。
python src/package_raw.py unpack
python src/history.py --fine "$FINE" --decode "$DECODE" --traces "$FINE_CHECKPOINT" "$V2" "$ATOM"
python src/analyze_history.py
python src/historical_cupti.py
python src/analyze_host_lists.py
python src/summarize.py --raw raw --out tables
python src/lifecycle_plot.py --raw raw
python src/analyze_micro.py --raw raw
python src/live_cupti.py --raw raw
python src/diagnostics.py
python src/cohort_results.py
python src/request_effects.py
python src/stages.py
python src/live_report.py
python src/interpret.py
python src/additional_results.py
python src/profile_report.py
python src/decision.py
python src/boundary_results.py
python src/render.py
python src/validate.py
```

仓库内 `raw/history` 已保存用于本次分析的会话元数据、事件时间戳、算子表以及输入源文件 SHA-256，复算历史表可从第二条命令开始。历史准入负载保存在同一提交的 `../phase2`。绘图需要 NumPy 和 Matplotlib，HTML 构建需要支持 table 插件的 Mistune。

新实验原始记录按实际使用的组件提供如下。服务完成一次请求后记录 SSE 分片或非流式结果摘要，非流式响应缺少用户可见首 token 时间。每个 `engine-*.jsonl` 对应一个进程。调度、worker、客户端使用同一台机器的单调时钟。CUDA Event 提供设备区间长度，精确的 H2D 起止需要单独的 CUPTI 轨迹。单纯的调度返回时刻不能充当 Attention 开始时刻。硬件内部 DMA 描述符数量未知。

公开测量以每种服务或微基准条件一个归档保存在 `raw/suites/`。解包时逐文件比对 `raw/manifest.json` 中的 SHA-256。未脱敏的服务日志和完整 Nsight 二进制在服务器对应条件的原始目录。保留所有尝试，分析只纳入有完成标记的数据。手工禁用现代服务优化会改变该基线。

首次服务启动暴露出该 Python 构建缺少 `os.memfd_create` 包装；改为调用系统 libc 的同名接口后，通过同样的原生页锁定分配路径完成重跑。首次 CUPTI 窗口有时钟锚点但活动文件只有表头。独立的重型重跑在窗口两端同步设备，取得与目标 1 GiB 字节数一致的 H2D、驱动关联和消费批次；相应性能不纳入正常服务计时。

长上下文条件把冻结 HotpotQA 材料放入真实 Agent 的首条用户消息。首次校准到目标 token 数，后续工具步骤复用该段。用引擎实收 token 数检查范围。物理布局对照固定逻辑页、页置换、KV 净荷和方向，对比逐层与跨层页。另以长提示写回会话、短延迟的第二次到达和独立 CUPTI 采集检查 H2D/D2H 重叠。NVTX 窗口内的 Nsight 时间线与无 profiler 测时分开。

```bash
nsys export --type sqlite --output private/profile.sqlite raw/<条件>/<尝试>/<轨迹>.nsys-rep
python3 src/nsys_windows.py private/profile.sqlite raw/<条件>/<尝试>
```

在新的空目录复采 CPU 列表数据时，设置 `VLLM_PYTHON` 和 `WORKER_SOURCE` 分别指向现代环境的 Python 与其 `vllm/v1/kv_offload/cpu/gpu_worker.py`。脚本读取并编译装机版本中原样的 AST 函数，不导入 CUDA。每次启动一个新进程。

```bash
for b in 0 1 2 3 4; do
  OPENBLAS_NUM_THREADS=1 nice -n 10 "$VLLM_PYTHON" src/host_lists.py "$WORKER_SOURCE" "$b" "raw/cpu-lists-v2-$b"
done
```
