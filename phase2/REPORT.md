# H100 上的 LLM 推理停顿：从请求边界追到 CUDA Graph 节点

**Phase 2 根因分析 · 单卡 H100 PCIe · 2026 年 12 月 7 日**

CPU 卸载的 KV 恢复后，完成通知随执行结果返回，可能错过一次调度机会。在允许后续汇总请求复用前缀的五种工况下，启用 vLLM 原生的 1 GiB 同轮加载预算，使恢复型 Agent 获得 **1.21–1.30×** 加速，整波请求时间略有上升。单独缩短通知路径带来 **1.019–1.027×** 加速。汇总请求实际命中 0 个前缀 token 时，完成三个独立进程对照的 5 个工况中，Agent 加速为 **1.139–1.149×**，整波加速为 0.972–0.997×。

Granite 旧 HTTP 窗口中，vLLM 的 29.96 ms 空窗只有 1.01 ms 位于已匹配 Replay 内，SGLang 的 32.93 ms 空窗中有 5.73 ms 位于 Replay 内。节点级跟踪能看到已提交且普通依赖已满足的空窗。在同一个冻结的真实 decode 步上开启 CUPTI，CUDA Event 实测 Granite 1B 的 Graph 耗时增加 229.0 µs（8.8%），Llama 8B 的 Graph 耗时增加 262.0 µs（2.7%）。无跟踪时的硬件发射损失仍未确定。真实工作流尚未证实新的 Graph 发射器或 CTA 调度器能获得 5% 端到端收益。

逐边检查还发现了时间戳精度的实际限制。部分 vLLM 普通依赖边出现最多 0.256 µs 的表观逆序。将就绪区间与设备空窗的两端各缩去这段时间后，每次 Replay 保留下来的见证，中位数仅为 vLLM Granite 3.12 µs、vLLM Llama 0.00 µs、SGLang Granite 3.02 µs。它们给出了结论对边界误差的敏感性，不能替代无跟踪实测。

[独立 HTML](index.html) · [复现命令](REPRODUCE.md) · [原始数据](raw/) · [统计表](tables/) · [数据 SHA-256](SHA256SUMS)

## 实验对象与比较方法

单张 H100 PCIe，114 SM，81,559 MiB 显存，PCIe Gen5 ×16，350 W 上限，MIG 关闭。Ryzen 9 9950X，32 个逻辑 CPU。Linux 6.14，驱动 570.124.06，CUDA 13.0 兼容库。vLLM 0.34.0 / torch 2.14.0 与 SGLang 1.0.0 / torch 2.14.1 分别安装在独立环境。系统跟踪用 Nsight Systems 2024.6.2，单 kernel 计数用 Nsight Compute 2025.1.1。真实权重包括 Granite MoE 1B、Llama-3.1-8B 及 Qwen2.5 0.5B/1.5B；Llama 另外使用 vLLM 支持的 FP8 在线量化。模型形状、权重校验、调度器和算子文件摘要均已保存。[环境](raw/environment.json) · [Qwen 文件清单](raw/dense_checkpoints.json) · [Llama、Granite 权重校验](../results/software/)

| 实验 | 控制变量与干预 | 观测量 |
|---|---|---|
| A 服务与控制路径 | 确定性 token ID 输入、贪心、固定 128 个输出 token；切换 HTTP/Engine、overlap、Graph 模式、可用 CPU 数和输出发布时间；同一真实步另测冻结 forward/replay | TTFT、TPOT、完整波次 TCT、每步线程 CPU、分阶段独占壁钟与 GPU 活动交集 |
| B Graph | 同一模型同一形状，独立无 profiler、图级、节点级、独立 CUPTI；并改变合成图拓扑、每节点工作和 grid | 提交/前驱/后继、全设备无活动并集、CUDA Event、受测本体时间、结果校验 |
| C KV | 同模型、同输入、同等生成和工具工作；改变恢复字节数、peer 数、到达相位、恢复请求数和执行深度 | DMA 尾部、通知/准入、首个 attention、恢复 TTFT、Agent 与整波 TCT |
| D Kernel | 独立 NCU；固定真实激活、路由和权重重放两个 MoE 投影；变更 Attention 原生 split 上限 | 计数器、CTA 起止/SM、观测开销、实际整条推理延迟与输出 |

每个重要计时工况启动三个独立进程，先预热，再在进程内取中位数，报告跨进程中位数与范围。表中“—”表示该口径无观测。不同负载分别计算。CPU 调用壁钟、GPU 活动及请求等待可能同时发生；逐区间账本给出交集，跨层数字不能相加。HTTP 测量包含流式发布、客户端收包和独立服务进程；两个入口之间的差值只适用于这套部署。未开展生产流量的 p99 外推。

## A　控制路径：短模型何时遇到主机侧瓶颈

### 先复核原来 34%–38% 的分母

从第一阶段的 Kineto 原始文件重建首波 HTTP 时间窗。对每次可关联的 cudaGraphLaunch，以首末设备节点定义该次 Replay 的跨度。在所有 stream 的 kernel、memcpy、memset 并集上取补集，再按位置拆分。结果如下，单位为 ms。[逐项原始数值](tables/phase1_reaudit.csv)

| 框架 / 模型 | 服务窗口 | 全局空窗 | 首活动前 | 图内 | 图外内部 | 末活动后 |
|---|---|---|---|---|---|---|
| vLLM / granite | 87.70 | 29.96 | 4.04 | 1.01 | 22.36 | 2.55 |
| vLLM / llama | 251.73 | 15.76 | 2.93 | 4.59 | 3.73 | 4.51 |
| SGLang / granite | 86.48 | 32.93 | 4.09 | 5.73 | 19.01 | 4.10 |
| SGLang / llama | 252.74 | 18.90 | 2.74 | 4.89 | 6.55 | 4.72 |

![原服务窗口的设备空窗拆分](figures/phase1.png)

Granite / vLLM 的 29.96 ms 中，首尾共 6.59 ms，图内 1.01 ms，图外内部间隔 22.36 ms。SGLang 的 32.93 ms 中相应为 8.19、5.73 和 19.01 ms。这些波次包括首次输入、输出发布、prefill 和 decode，不能代表长期稳态 GPU 利用率。单看旧的百分比会高估逐 token 控制器的优化空间。

### 真实模型与成熟执行模式

B8、1024 输入、128 输出，每波 8 个请求。下面使用正常计时，每列对应不同边界；SGLang 的批量 Engine 接口只返回整次结果。[全形状表及波动](tables/performance.csv) · [逐波数据](tables/waves.csv)

| 模型 | 框架 / 入口 | 进程 | TCT ms [范围] | TTFT ms | TPOT ms | 输出 token/s |
|---|---|---|---|---|---|---|
| granite | sglang / HTTP | 3 | 407.4 [406.9, 441.6] | 48.58 | 2.81 | 2513 |
| granite | sglang / engine | 3 | 399.8 [399.7, 400.0] | — | — | 2562 |
| granite | vllm / HTTP | 3 | 408.4 [401.4, 410.5] | 56.58 | 2.74 | 2508 |
| granite | vllm / engine | 3 | 373.9 [373.8, 393.0] | 29.42 | 2.69 | 2739 |
| llama | sglang / HTTP | 3 | 1600.6 [1596.9, 1601.0] | 291.42 | 10.29 | 640 |
| llama | sglang / engine | 3 | 1591.9 [1591.2, 1592.5] | — | — | 643 |
| llama | vllm / HTTP | 3 | 1590.8 [1589.8, 1595.3] | 257.53 | 10.44 | 644 |
| llama | vllm / engine | 3 | 1594.1 [1591.1, 1595.0] | 219.09 | 10.71 | 642 |
| llamafp8 | vllm / engine | 3 | 1037.5 [1035.6, 1041.8] | 141.13 | 6.99 | 987 |
| qwen0.5 | vllm / engine | 3 | 230.4 [222.4, 238.4] | 18.33 | 1.65 | 4450 |
| qwen1.5 | vllm / engine | 3 | 456.2 [456.0, 456.8] | 49.32 | 3.17 | 2245 |

| Granite 模式 | 框架 | 进程 | 完整波次 ms [范围] | TPOT ms |
|---|---|---|---|---|
| native | sglang | 3 | 399.8 [399.7, 400.0] | — |
| sync | sglang | 3 | 440.9 [420.0, 441.5] | — |
| cores1 | vllm | 3 | 394.4 [374.9, 395.0] | 2.85 |
| cores4 | vllm | 3 | 395.4 [394.1, 395.8] | 2.86 |
| eager | vllm | 3 | 1013.6 [1009.3, 1025.2] | 7.73 |
| final | vllm | 3 | 392.8 [379.5, 395.5] | — |
| full | vllm | 3 | 405.2 [401.4, 408.0] | 2.94 |
| native | vllm | 3 | 373.9 [373.8, 393.0] | 2.69 |
| piecewise | vllm | 3 | 389.1 [387.9, 389.4] | 2.83 |
| sync | vllm | 3 | 475.5 [469.0, 508.8] | 3.48 |

| 原生模型 / B8 | 异步 TPOT ms | 同步 TPOT ms | 异步缩短完整波次 % | 节点追踪进程 | 图外空窗 µs/Replay | 下一活动 API 开始前空窗 µs/Replay |
|---|---|---|---|---|---|---|
| qwen0.5 | 1.65 | 2.38 | 29.1 | 3 | 40.5 | 0.0 |
| granite | 2.69 | 3.48 | 21.4 | 3 | 39.6 | 0.0 |
| qwen1.5 | 3.17 | 4.32 | 24.5 | 3 | 43.2 | 0.0 |
| llamafp8 | 6.99 | 8.53 | 16.2 | 3 | 43.8 | 0.0 |
| llama | 10.71 | 12.41 | 12.0 | 3 | 42.9 | 0.0 |

完整波次缩短取无 profiler 计时。最后一列对每个空窗定位紧随其后的设备活动与关联主机 API，计算该 API 尚未开始的区间。已提交的设备工作、不同 stream 的依赖和未插桩 CPU 逻辑仍可能阻止执行；接近零意味着该批追踪很少见到主机尚未开始提交下一个被观测活动。

![请求规模、模型和接口对实际性能的影响](figures/serving.png)

在 Granite B8 上，vLLM 原生异步的完整波次为 373.9 ms，同步为 475.5 ms，禁用 Graph 为 1013.6 ms。把整个引擎固定到 1/4 个逻辑 CPU 后分别为 394.4/395.4 ms；仅发布最终输出为 392.8 ms。该工况下，增加 CPU 核数和取消中间输出都没有带来稳定的额外加速。HTTP 与 Engine 的差距在短模型上更敏感，涉及发送、逐请求到达、batch 形成和跨进程输出，差额无法全部归给网络或调度线程。

Granite 各模式按相同 prompt、batch 和输出预算比较。不同 backend 和实际组批顺序会改变 BF16 数值路径；摘要匹配范围如下。Eager 与跨服务对比属于等 token 数的性能对照，输出完全一致的 CPU 和调度开关更适合判断严格等结果的增量。

| 运行条件 | 匹配口径及参考 | 相同 | 可比较 |
|---|---|---|---|
| 同步 | 生成 token ID，vLLM 原生 Engine | 246 | 246 |
| Full Graph | 生成 token ID，vLLM 原生 Engine | 48 | 48 |
| Piecewise | 生成 token ID，vLLM 原生 Engine | 48 | 48 |
| Eager | 生成 token ID，vLLM 原生 Engine | 36 | 48 |
| 单 CPU | 生成 token ID，vLLM 原生 Engine | 54 | 54 |
| 四 CPU | 生成 token ID，vLLM 原生 Engine | 54 | 54 |
| Final only | 生成 token ID，vLLM 原生 Engine | 54 | 54 |
| vLLM HTTP | 生成 token ID，vLLM 原生 Engine | 222 | 246 |
| SGLang Engine | 生成 token ID，vLLM 原生 Engine | 156 | 246 |
| SGLang HTTP | 完整输出文本，SGLang Engine | 244 | 246 |

[逐波 token 核验](tables/output_checks.csv) · [SGLang 服务文本核验](tables/sglang_http_checks.csv)

Qwen 两个规模保留相同系列、同精度。Llama FP8 是成熟量化反例，本轮量化权重与 BF16 权重数值不同，性能差异涵盖算术与带宽变化。不同模型 TPOT 的排序本身不足以识别同一项控制成本。Granite 的最大上下文为 4096，因此 128-token 输出对应的最长输入是 3968；Llama 覆盖 B1/16K 与 B4/4K。比较形状和图池也会改变内核选择。[配置和运行入口](engine.py)

在真实 decode 第 18 步冻结当前输入、KV 索引、输出缓冲区，截取被 Full Graph 捕获的 forward callable。B8 的 forward 为 **7.12 ms**，预构建 Replay 为 **2.61 ms**，三批隐藏状态相对误差均为 0。另一个整波结束后重放的测点为 1.72 ms，此时缓冲区已经推进，不能用它估计服务的可消除开销。Graph 已经吸收大部分逐算子提交成本。[配对 CUDA Event](tables/fixed.csv) · [捕获方法](forward.py)

### CPU–GPU 时间账本

以下是 B8、1K 带轻量 hooks 的 vLLM 主线程阶段，单位 µs/step。嵌套调用分配给栈最深的标签；每行先按进程汇总。各行中位数不可直接相加重建一个具体步骤。主机看到的取输出时间常含必要的前序 GPU 等待。调度器、KV 分配与输入准备也可能与另一批 GPU 执行重叠。[每线程各步](tables/cpu_step_exclusive.csv.gz) · [schedstat](tables/schedstat.csv)

| 主线程阶段 | Granite µs [范围] | Llama µs [范围] |
|---|---|---|
| AsyncOutput.get_output | 1768.7 [1729.7, 1770.5] | 8217.6 [8079.3, 8266.8] |
| CudaGraphManager.run_fullgraph | 11.2 [9.1, 13.8] | 28.0 [27.3, 28.9] |
| GPUModelRunner.add_requests | 0.6 [0.6, 0.7] | 0.9 [0.9, 1.1] |
| GPUModelRunner.execute_model | 192.2 [158.3, 196.8] | 358.5 [351.6, 361.8] |
| GPUModelRunner.finish_requests | 1.9 [1.8, 2.3] | 3.3 [2.9, 3.4] |
| GPUModelRunner.free_states | 0.6 [0.5, 0.6] | 0.9 [0.8, 0.9] |
| GPUModelRunner.gather_batch_req_state | 22.0 [21.2, 25.7] | 48.8 [46.1, 57.5] |
| GPUModelRunner.postprocess_sampled | 16.6 [16.5, 16.7] | 30.3 [28.9, 31.5] |
| GPUModelRunner.prepare_inputs | 199.8 [174.5, 203.9] | 404.7 [403.3, 410.8] |
| GPUModelRunner.sample | 154.6 [153.3, 209.1] | 370.1 [364.5, 375.6] |
| GPUModelRunner.sample_tokens | 48.3 [48.0, 51.1] | 89.3 [88.8, 90.7] |
| GPUModelRunner.update_requests | 7.1 [6.9, 8.2] | 21.2 [20.4, 22.2] |
| KVCacheManager.allocate_slots | 58.5 [52.4, 63.1] | 65.9 [62.2, 71.0] |
| OutputProcessor.process_outputs | 37.1 [33.5, 41.8] | 61.1 [60.7, 62.5] |
| Scheduler.schedule | 65.4 [61.0, 74.9] | 79.4 [78.7, 80.4] |
| Scheduler.update_from_output | 49.8 [46.8, 59.2] | 96.0 [95.6, 97.7] |
| engine.step | 88.2 [78.4, 91.1] | 216.7 [214.3, 230.2] |

| 轻量 hooks，主线程 | step 壁钟 µs | 实际运行 µs | 运行队列 µs | 其余时间 µs |
|---|---|---|---|---|
| granite | 2721.6 | 1063.2 | 0.0 | 1658.4 |
| llama | 10150.9 | 2064.7 | 0.0 | 7969.7 |

运行队列等待接近零的空闲主机提供了一个反例。主要在 GPU 等输出的线程不需要一直占用 CPU；单凭该线程的壁钟不能判断 GPU 被 CPU 饿死。

| 步窗口 | 进程 | 窗口 µs | 全局空窗 µs | 含 kernel µs | 含 H2D µs | 含 D2H µs |
|---|---|---|---|---|---|---|
| Granite / vLLM | 3 | 2661.1 | 230.2 | 2421.3 | 2.1 | 3.4 |
| Llama / vLLM | 3 | 9684.0 | 385.8 | 9290.0 | 2.1 | 3.5 |
| Granite / SGLang | 3 | 2878.8 | 268.1 | 2608.5 | — | — |

含 kernel、含 copy 的列允许相交。每进程先对步骤求平均，再取跨进程中位数。

| 跟踪模型 | 全局空窗同时落入的 CPU 阶段（前五） | 每步交集 µs |
|---|---|---|
| Granite / vLLM | AsyncOutput.get_output | 55.8 |
| Granite / vLLM | GPUModelRunner.prepare_inputs | 48.6 |
| Granite / vLLM | CudaGraphManager.run_fullgraph | 41.1 |
| Granite / vLLM | GPUModelRunner.execute_model | 33.1 |
| Granite / vLLM | unmarked | 19.8 |
| Llama / vLLM | AsyncOutput.get_output | 178.2 |
| Llama / vLLM | CudaGraphManager.run_fullgraph | 55.3 |
| Llama / vLLM | GPUModelRunner.prepare_inputs | 46.1 |
| Llama / vLLM | GPUModelRunner.execute_model | 38.8 |
| Llama / vLLM | unmarked | 23.6 |
| Granite / SGLang | process_batch_result | 195.1 |
| Granite / SGLang | run_batch | 40.6 |
| Granite / SGLang | replay | 21.6 |
| Granite / SGLang | unmarked | 4.9 |
| Granite / SGLang | update_running_batch | 3.7 |

交集只回答空窗发生时主线程在做什么。AsyncOutput.get_output 和 process_batch_result 可能正在等待之前发射的计算；移除这一整段主机调用会改变自回归依赖。

![相同 Nsight 时钟域中的实际 CPU 提交、计算与搬运轨迹](figures/aligned_timeline.png)

上图是同一进程第 15–17 个 decode 步；下方放大第二次主机 Graph 提交附近的 300 µs。CPU 可以在 GPU 仍处理上一批时提交下一张图。在这个时刻观察到主机提交，并不意味着 GPU 当即切换到新批次。

逐区间表保留 kernel、H2D、D2H、D2D、set、CUDA API、主线程阶段与设备空窗的交集。每个 NVTX 步骤的各行时长相加严格等于该窗口长度；采样提交与取样结果、输出状态更新、准备输入和 Graph Launch 分列。主线程运行队列与阻塞分开记录；未标记区间保留原时长。HTTP 服务内部未逐请求还原每一条 Python 线程，其网络边界和 GPU 边界独立测量。[vLLM CPU–GPU 区间账本](tables/control_path_ns.csv.gz) · [设备各态](tables/device_step_states.csv) · [SGLang Decode 的调度线程与 GPU](tables/sglang_control_ns.csv.gz)

## B　CUDA Graph 内外空窗：提交、依赖与真实设备活动

对旧版 Nsight 原始数据库里超过 20 µs 的整波间隔，以两端活动的精确时间戳、进程内 correlation、Exec 标识重新连接。这是另一套旧波次，时间总数不可与前节 Kineto HTTP 窗口相加。[逐个间隔](tables/phase1_gap_events.csv.gz) · [计数与时间](tables/phase1_gap_class.csv)

| 模型 | 相邻活动定位 | 次数 | 累计 ms | 最长 µs | 下一 API 开始前 ms |
|---|---|---|---|---|---|
| granite | unmatched boundary | 16 | 71.27 | 63690.81 | 0.00 |
| granite | outside graph nodes | 1674 | 105.92 | 2662.36 | 97.37 |
| granite | entering a replay | 135 | 42.26 | 620.55 | 4.11 |
| llama | unmatched boundary | 16 | 244.13 | 237306.39 | 0.00 |
| llama | outside graph nodes | 616 | 85.54 | 10271.49 | 81.69 |
| llama | entering a replay | 135 | 42.87 | 1066.76 | 4.35 |
| llama | within same submitted replay | 1 | 0.31 | 307.36 | 0.00 |

Granite 两端可识别的长间隔均在图外或者进入图时发生。Llama 有一个真正位于同次 Replay 内的 307.363 µs 间隔，来自 prefix_hot，前后均为 Triton elementwise，旧轨迹未保存对应的边及全部前驱状态。该事件的根因标记 **Unknown**。图外间隔也不必然由 CPU 导致；例如下一任务可能早已入队。

### 在新引擎中建立就绪证据

捕获真实 Graph 的模板节点、带类型的依赖边、克隆及实例信息。按一次 GraphLaunch 的 correlation 关联 kernel 和 copy，逐节点递归穿过可确认的 empty node。普通边以所有前驱活动完成和 CPU 提交 API 返回中的较晚者作为保守就绪见证；根节点的外部 stream 条件、未观测前驱及允许提前启动的 programmatic 边单列。最终将这些区间与全部 stream 空窗取交集再求并，避免把多个就绪节点重复计时。[实现](graph_analysis.py) · [逐节点提交、前驱和启动](tables/node_readiness.csv.gz) · [逐次 Replay](tables/replays.csv)

| 模型 | 仪器 | 进程 | Replay 窗口 µs | 图内空窗 µs [范围] | 图外空窗 µs | 已就绪且全局空 µs [范围] | 最大单空窗 µs |
|---|---|---|---|---|---|---|---|
| granite | graph | 3 | 2813.8 | — | 42.4 | — | — |
| granite | node | 3 | 2725.0 | 42.9 [42.5, 207.2] | 39.6 | — | 1.57 |
| granite | cupti | 3 | 2839.4 | 206.4 [43.6, 206.9] | 37.5 | 162.4 [36.0, 163.2] | 1.60 |
| llama | graph | 3 | 10321.5 | — | 42.0 | — | — |
| llama | node | 3 | 10379.0 | 204.1 [29.9, 204.7] | 42.9 | — | 1.18 |
| llama | cupti | 3 | 10217.4 | 30.4 [30.4, 205.1] | 34.5 | 21.4 [21.4, 160.6] | 1.12 |
| Granite / SGLang | cupti-decode | 3 | 2904.4 | 248.0 [247.7, 249.3] | 22.3 | 120.5 [120.4, 121.5] | 1.34 |

同形状、同 40-token 生成预算的独立真实推理，比较第 12–23 步的引擎壁钟。仪器控制函数放在被计时的 engine.step 之外；设备已排队的工作允许重叠。单次相邻节点间隙的增幅和整步延迟的增幅并不相等。[对应进程和全部稳态步](tables/steady_steps.csv)

| 模型 | 测量方式 | 进程 | 主机 step µs [范围] |
|---|---|---|---|
| granite | 无 profiler（40 token） | 3 | 2633.2 [2608.7, 2784.7] |
| granite | Systems / Graph | 3 | 2624.6 [2482.1, 2636.6] |
| granite | Systems / Node | 3 | 2579.2 [2568.6, 2734.3] |
| granite | 独立 CUPTI | 3 | 2694.3 [2626.2, 2729.8] |
| llama | 无 profiler（40 token） | 3 | 10290.0 [10101.8, 10344.4] |
| llama | Systems / Graph | 3 | 9462.5 [9296.0, 9489.0] |
| llama | Systems / Node | 3 | 9537.1 [9393.0, 9558.0] |
| llama | 独立 CUPTI | 3 | 9552.6 [9484.7, 9712.6] |

在同一个进程的真实第 18 步，保持 Graph 实例、指针、输入和输出不变，按“启用前 → 开启 CUPTI → 关闭后”三段执行。每段 4 次预热、16 次 CUDA Event，逐元素校验隐藏状态。每进程用开启段减去两侧正常段中位数的均值，并独立记录粗粒度 SM 时钟。该干预直接检查采集对同一工作量的净影响；关闭后可能保留状态，因此也公开前后两段。

| 真实冻结 Graph | 进程 | 前 µs | 跟踪 µs | 后 µs | 配对差 µs [范围] | 跟踪显示图内空窗 µs |
|---|---|---|---|---|---|---|
| granite | 3 | 2613.6 | 2847.9 | 2624.0 | 229.0 [226.5, 229.5] | 207.2 |
| llama | 3 | 9481.9 | 9744.5 | 9487.5 | 262.0 [259.4, 262.5] | 30.7 |

[同一实例配对](tables/crossover_paired.csv) · [主机提交和时钟](tables/crossover.csv)

| 模型 / 采集 | 覆盖的实际节点观测 | 有普通前驱见证 | 特殊边 | 根或其他未解析 |
|---|---|---|---|---|
| granite | 12738 | 10818 | 1584 | 336 |
| llama | 13794 | 9256 | 2112 | 2426 |
| sg_granite_decode | 16038 | 8052 | 7953 | 33 |

**用真实边检查时间戳。** 逐次连接能在同一次提交中观测到两端的每条边。SGLang 的程序化边允许后继在前驱 kernel 整体退休前启动，实测有数十微秒重叠。部分 vLLM 轨迹中，普通依赖也出现了最多约 0.26 µs 的表观逆序，不能用单个亚微秒时间戳确定硬件分派原因。进一步把每条就绪见证和每个全局空窗分别从两端各缩去 256 ns 或 1 µs，再重算交集的并集。两种缩减量用来检验结论对时间边界的敏感性。

| 执行路径 | 普通边逆序/总数 | 普通边最大重叠 µs | 程序边提前/总数 | 程序边最大重叠 µs | ±256 ns 后 µs/Replay | ±1 µs 后 µs/Replay |
|---|---|---|---|---|---|---|
| vLLM Granite | 335/12132 | 0.256 | 255/1728 | 0.832 | 3.12 | 0.00 |
| vLLM Llama | 2606/12708 | 0.256 | 767/2304 | 1.024 | 0.00 | 0.00 |
| SGLang Granite | 0/8784 | 0.000 | 2439/8676 | 34.688 | 3.02 | 0.00 |

[逐条实际边与时序](tables/actual_edges.csv.gz) · [每进程边界审计](tables/edge_checks.csv) · [各次 Replay 的敏感性](tables/replays.csv)

CUDA 的程序化边可以让下游 kernel 在前驱全部退休前开始执行；下游首次读取依赖数据仍需满足同步语义。SGLang 观测到的约 34 µs 重叠说明 kernel 已开始，单凭这个时间戳无法断定结果已经可消费。[CUDA Programmatic Dependent Launch](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)

表中的“见证”说明在该仪器下，程序可见的普通前驱和提交条件均已满足。命令处理器内部的队列、记分牌、资源准入以及 profiler 自身的影响没有单独硬件计数。全图跟踪把整个 Replay 记为一个设备跨度，因此只能估计图外空窗。SGLang 首版按 replay 次数触发，进入了多个不同 Exec 的分段路径；随后按运行时 batch.forward_mode.is_decode() 重新采集，只有后者用于稳态 Decode。[采集源码](sgdecode.py)

### 因果对照与测量扰动

合成图比较 8/64/256 节点串行链、分支汇合、计算加 H2D；每节点 grid 取 1 或 114 CTA，循环 8 或 256 次。每个输出元素及所有中间节点逐值 CPU 校验。CUDA Event 测量整图设备时长，主机时钟测提交。另一次运行由 CTA globaltimer 标记首尾，涉及访存和打点自身开销；其遮盖范围是 CTA 本体。各模式独立启动，正常性能不混用重型 profiler。[完整矩阵](tables/micro.csv) · [CTA 本体见证](tables/micro_body.csv)

| 节点数 | 仪器 | 进程 | 设备 µs [范围] | 主机提交 µs [范围] |
|---|---|---|---|---|
| 8 | graph | 3 | 15.06 [14.85, 15.12] | 1.96 [1.89, 2.03] |
| 8 | node | 3 | 19.46 [19.30, 19.89] | 4.37 [4.30, 4.62] |
| 8 | normal | 3 | 12.13 [12.10, 12.19] | 0.96 [0.95, 0.98] |
| 64 | graph | 3 | 82.13 [81.66, 82.50] | 3.38 [3.27, 3.50] |
| 64 | node | 3 | 120.82 [120.69, 121.95] | 25.43 [25.42, 25.54] |
| 64 | normal | 3 | 77.66 [77.50, 77.86] | 0.99 [0.96, 1.00] |
| 256 | graph | 3 | 312.00 [311.76, 312.78] | 8.06 [8.02, 8.09] |
| 256 | node | 3 | 458.42 [456.82, 459.20] | 97.08 [95.89, 98.87] |
| 256 | normal | 3 | 303.39 [303.26, 303.46] | 1.05 [1.04, 1.05] |

固定 64 个图节点，无 profiler，观察设备与主机提交如何分别响应拓扑。

| 拓扑 | 每计算节点 CTA | 算术迭代 | 设备 µs [范围] | 提交 µs [范围] |
|---|---|---|---|---|
| chain | 1 | 8 | 77.66 [77.50, 77.86] | 0.99 [0.96, 1.00] |
| chain | 114 | 256 | 219.39 [219.26, 219.65] | 0.97 [0.95, 1.00] |
| chain | 114 | 8 | 89.15 [88.99, 89.28] | 0.98 [0.94, 0.99] |
| copies | 114 | 8 | 145.38 [144.64, 183.01] | 12.63 [12.62, 12.77] |
| fork | 1 | 8 | 58.69 [58.62, 59.20] | 1.57 [1.54, 1.61] |
| fork | 114 | 256 | 156.38 [156.22, 156.51] | 1.64 [1.58, 1.65] |

在 114 CTA、8 次迭代下，每八个位置之一改成 pinned H2D 节点，主机提交从 0.98 增到 12.63 µs。单 CTA 分支图虽然主机提交稍慢，设备完成却比串行链更早。这两项证实操作种类和合法并行度都会改变代价。实际 B8 decode 的独立观测中，每次 vLLM Granite/Llama 模型 Replay 各有一次 D2D（2/8 KiB），SGLang Granite 全图未见复制节点；合成 H2D 图的现象不能直接解释真实模型空窗。

![图级与节点级跟踪扰动](figures/graphs.png)

同一条 64 个短节点串行链，独立 Event 测到约 77.7 µs，开启节点跟踪后约 120.8 µs；仅改变观察方法就增加约 43 µs。真实模型也有不同跟踪模式给出差异明显的空窗。微基准支持“细粒度执行存在成本”，却无法将其端到端全部收回。长计算和分支拓扑的反例保留在矩阵中。没有证据表明旧轨迹的数十至数百微秒空档普遍由已就绪任务被 GPU 调度器延迟所致。

## C　恢复型 Agent：必要批次边界和额外等待

Llama-3.1-8B BF16，原生 OffloadingConnector，固定 6 GiB GPU KV、3 GiB CPU KV。先预置 donor 的前缀，成对测 GPU 驻留和实际 CPU 恢复；在线 peer 各生成 64 token，donor 各生成 8 token。收到 donor 输出后启动真实 Python AST 工具进程，汇总调用实际读取 donor 输出 token 和工具判定，再生成 16 token。Agent TCT 从 donor 到达到汇总完成，整波时间从 peer 到达并覆盖所有请求。这是固定依赖的可复现工作流，仅检验该恢复路径。[运行代码](restore2.py) · [原始波次](raw/restore_native_timing_0/waves.json)

改变 B=1/8/16、上下文 1025/4097/8193、donor 数 1/2、到达相位为 peer 输出步 1/4/12/13。单卡本机支持的执行深度为同步 1、异步 2。early 在已有 worker 完成通知后，在下一调度入口转发一次就绪集合，保留失败检查和去重；没有另开可抢占的 GPU 批次。budget 使用原生 1 GiB sync_load_budget_bytes，允许负载合格的请求同轮调度并在消费前等待数据。这两种干预走不同的路径。

**原生异步，B8，单个 1 GiB donor，在第 4 步到达。** 同流 DMA 末端标记到 worker 轮询 2.55 ms，轮询到完成通知约 0.01 ms，通知随已有执行结果返回 scheduler 为 17.92 ms。scheduler 收到后到首个可合法准入的调度入口为 0.98 ms，入口到实际准入为 0.40 ms。worker 通知后有一次调度入口到达时 scheduler 尚未收到结果。早转发把通知到接收降至 8.41 ms，收到后到合法入口约 0.006 ms。单个进程的半步相位并非普适常数。[逐事件](tables/restore_events.csv) · [必要与额外边界](tables/restore_control.csv)

独立 CUPTI 追踪中，10 次可关联实际 FlashAttention 启动。按 donor 的 job ID 与发射 API 关联，9/10 个搬运作业的 H2D activity 字节合计完全匹配；其余物理完成采用同流拷贝之后的 CUDA Event 上界，保留时钟锚的不确定度。观测可定位到 batch，第一个属于指定 donor 的 CTA 读取时刻仍未知。同轮预算路径允许先调度后完成搬运，其异步完成通知字段留空。[物理拷贝匹配](tables/physical_copies.csv) · [首次消费](tables/first_kv_consumer.csv)

| 策略 / 恢复量 | 独立追踪 | 准入至首个消费 ms [范围] | 准入至 DMA 末端 ms | DMA 末端至首个消费 ms |
|---|---|---|---|---|
| budget / 1024 MiB | 3 | 27.11 [27.04, 27.16] | 26.64 [26.58, 26.69] | 0.46 [0.46, 0.47] |
| native / 1024 MiB | 3 | 8.20 [8.20, 8.33] | -22.82 [-22.98, -22.06] | 31.15 [30.26, 31.18] |
| native / 128 MiB | 4 | 8.97 [8.64, 9.11] | -18.95 [-19.31, -17.91] | 27.95 [26.88, 28.01] |

从准入到 DMA 末端的值为负表示 DMA 先完成。 其中逐字节匹配到物理 H2D 的原生 128 MiB 追踪，从最后一笔 DMA 实际结束到该 batch 首个 attention 为 27.95 [26.88, 28.01] ms。该数字包含实际调度和消费前的必要工作。 同流后置 Event 与字节匹配 activity 尾部的带符号差中位数为 2.37 µs；相同样本的主机时钟锚半宽中位数为 2.87 µs。 对于 1 GiB，同轮预算将最后一笔 H2D 结束至首个 Attention 的中位时间从 31.15 ms 缩短到 0.46 ms。预算路径在搬运完成前 26.64 ms 已准入，设备消费遵守数据依赖，因此不再经历原生异步路径的通知与下一轮准入。

| peer 数 / 上下文 / donor 数 / 到达步 | 早转发 Agent × | 原生预算 Agent × | 原生预算整波 × | 预算节省 donor TTFT ms |
|---|---|---|---|---|
| 1 / 1025 / 1 / 1 | 1.027 [1.015, 1.030] | 1.286 [1.281, 1.311] | 0.994 [0.990, 0.995] | 35.04 |
| 8 / 1025 / 1 / 4 | 1.025 [1.018, 1.031] | 1.283 [1.197, 1.317] | 0.994 [0.994, 0.999] | 36.45 |
| 8 / 1025 / 1 / 13 | 1.019 [1.015, 1.046] | 1.297 [1.279, 1.303] | 0.998 [0.996, 0.999] | 41.35 |
| 8 / 8193 / 1 / 4 | 1.025 [1.021, 1.028] | 1.213 [1.208, 1.279] | 0.967 [0.964, 0.972] | 40.56 |
| 16 / 4097 / 2 / 12 | 1.027 [1.022, 1.034] | 1.223 [1.213, 1.279] | 0.974 [0.972, 0.982] | 32.89 |

**GPU 驻留负对照。** 预算对 resident 臂的 donor 首 token 影响很小，但还会改变后续汇总等请求的调度。逐重复计算“恢复臂节省 − 驻留臂节省”，再按进程汇总，避免把这些变化全部归因给首个 donor 的通知。下表以 ms 表示时间缩短，负值表示更慢。peer 的最长 ITL 只是在该波内的最大观测，不估计总体分位数。

| B / 上下文 / 到达步 | 恢复 Agent 节省 | 驻留 Agent 节省 | 净节省 [范围] | 恢复臂最长 peer ITL 节省 |
|---|---|---|---|---|
| 1 / 1025 / 1 | 71.74 | 16.72 | 61.78 [52.59, 69.54] | -2.39 |
| 8 / 1025 / 4 | 74.88 | 0.64 | 74.24 [53.28, 81.98] | -3.47 |
| 8 / 1025 / 13 | 78.84 | 0.83 | 78.01 [74.60, 79.59] | -3.35 |
| 8 / 8193 / 4 | 60.96 | 18.69 | 42.27 [41.68, 81.60] | -12.96 |
| 16 / 4097 / 12 | 66.30 | 39.63 | 25.72 [23.86, 63.49] | -8.83 |

各列先逐对计算，所以跨进程中位数相减可能不同于配对差中位数。此对照仍受 prefix cache 历史和后续汇总路径影响。[逐波 donor、工具、汇总和 peer](tables/peer_and_agent_phases.csv) · [配对净效应](tables/restore_net.csv)

**直接隔离后续汇总的缓存命中。** 额外的配对运行在完全相同的汇总 token 前使用逐波唯一的 cache_salt，并请求跳过 prefix cache 读取。peer 和 donor 保持原策略。这样可检验上表的多轮收益有多少能在后续请求没有重复前缀可恢复时留下。

| B / 上下文 / 到达步 | 预算相对原生 Agent × [范围] | 整波 × | 节省 Agent ms | 节省 donor TTFT ms | 汇总命中 token 原生/预算 |
|---|---|---|---|---|---|
| 1 / 1025 / 1 | 1.139 [1.138, 1.154] | 0.997 | 35.02 | 34.85 | 0 / 0 |
| 8 / 1025 / 4 | 1.144 [1.141, 1.158] | 0.992 | 38.32 | 37.05 | 0 / 0 |
| 8 / 1025 / 13 | 1.149 [1.148, 1.164] | 0.995 | 39.46 | 37.44 | 0 / 0 |
| 8 / 8193 / 4 | 1.148 [1.141, 1.155] | 0.977 | 43.54 | 41.33 | 0 / 0 |
| 16 / 4097 / 12 | 1.148 [1.141, 1.154] | 0.972 | 44.58 | 33.34 | 0 / 0 |

该控制的 60/60 对波次所有请求生成摘要一致。[逐波核对](tables/private_summary_pairs.csv) · [计时与范围](tables/private_summary.csv)

![KV 恢复事件链和任务级代价](figures/restore.png)

**正确性。** 四种策略各检查 624 份请求输出摘要，均与同批 native 对照以及配对 resident 对照一致，包括在线 peer 和第二轮汇总。普通同步调度降低恢复 TTFT，也牺牲了后台重叠；在 1 GiB 工况下不足以改善 Agent。成熟的同步加载预算在这五个条件下获得最大的恢复收益，同时让部分 peer 更晚完成。大额恢复、分布式 worker、多设备和高饱和服务的最优准入策略仍未验证。[哈希核对](tables/restore_ids.csv) · [包含 resident 反例的配对明细](tables/restore_paired_blocks.csv)

## D　热点 kernel：从局部空闲到可优化上限

先在真实 B8/1K Node trace 用所有 stream 的区间并集，计算移除一整个算子家族后、设备活动覆盖最多可能减少的时间比例。该值是固定观察窗口内的暴露面积；它忽略必要计算、依赖及其他瓶颈。以它作为“整家族瞬时完成”的乐观参照，不能当成可实现加速。[逐运行及所有家族](tables/kernel_exposure.csv)

| 算子家族 | Granite 独占暴露 % [范围] | Llama 独占暴露 % [范围] |
|---|---|---|
| KV write | 2.08 [1.97, 2.08] | 0.94 [0.72, 1.16] |
| MoE dispatch | 5.54 [5.23, 5.55] | — |
| attention | 20.45 [19.22, 20.45] | 14.47 [11.34, 17.50] |
| copy | 0.24 [0.24, 0.26] | 0.09 [0.07, 0.11] |
| dense GEMM | 14.69 [13.83, 14.69] | 74.92 [68.35, 82.90] |
| expert GEMM | 38.43 [36.31, 38.44] | — |
| norm/elementwise | 5.43 [5.05, 5.43] | 4.03 [1.84, 6.18] |
| other | 4.71 [4.47, 4.74] | 2.64 [2.14, 3.13] |
| routing/combine | 5.27 [4.96, 5.28] | — |
| set | — | 0.01 [0.01, 0.01] |

| B8 实际 kernel 家族 / eager | 样本 | NCU 耗时 µs | SM active % | active-warps % | tensor % | HBM 读 MiB | L2 hit % | long scoreboard % | barrier % |
|---|---|---|---|---|---|---|---|---|---|
| KV write | 3 | 4.67 | 3.71 | 18.33 | 0.00 | 0.06 | — | 28.28 | 0.00 |
| attention | 3 | 36.26 | 70.67 | 12.42 | 8.92 | 32.44 | 4.78 | 29.92 | 14.82 |
| dense GEMM | 3 | 33.86 | 70.93 | 14.03 | 1.59 | 48.02 | 3.94 | 78.43 | 0.02 |
| expert GEMM | 3 | 39.49 | 81.93 | 17.74 | 4.52 | 52.04 | 3.33 | 61.21 | 14.28 |
| norm/elementwise | 3 | 3.84 | 2.98 | 5.95 | 0.00 | 0.01 | — | 22.35 | 8.17 |

Graph 下 NCU 遇到部分库 kernel 的 LaunchFailed 或缺失指标。改在真实模型 eager decode 上按家族分别过滤；不同路径的计数不回填 Graph。SM 活动、warp occupancy、寄存器、共享内存、wave 数和片上/片外流量覆盖情况可查逐 kernel CSV。warp 等待是在 active warp 口径下统计，不能乘以 TCT 得到可消除时间。[所有 NCU 数据](tables/kernel_counters.csv) · [逐项重放方法](eager_counters.sh)

| 算子 | waves / SM | 寄存器 / 线程 | 共享内存 / CTA KiB | SM 活动周期最小 / 最大 | HBM 写 MiB | L1 hit % | 短记分牌 % |
|---|---|---|---|---|---|---|---|
| KV write | 0.02 | 40 | 1.00 | 0 / 4520 | 0.01 | 5.51 | 1.91 |
| attention | 1.00 | 255 | 148.00 | 37212 / 54542 | 3.72 | 1.20 | 3.11 |
| dense GEMM | 0.89 | 168 | 161.50 | 0 / 50162 | 4.12 | 0.00 | 0.33 |
| expert GEMM | 1.59 | 64 | 61.00 | 42594 / 58989 | 6.18 | 0.42 | 5.90 |
| norm/elementwise | 0.00 | 30 | 1.25 | 0 / 2878 | 0.00 | 25.00 | 9.29 |

6 个单 kernel 观测含超出 0–100% 的缓存命中率。短 kernel 的多遍重放并未给出可解释的比率，表中留空，原值保留在 reported 字段和 NCU 原始 CSV。不能据此判定缓存层次瓶颈。

在这组独立运行中，Granite 专家投影每次 HBM 读取约 52.0 MiB，L2 命中 3.3%，long scoreboard 为 61.2%。这些量支持访存等待的解释；能从请求上拿回多少还取决于命中、算术强度和下一消费者。 KV 写入仅 0.02 waves/SM，低 SM 活动率与小 grid 相符。即使将该类写入全部消除，也受前面原生 trace 中相应算子家族占比的限制。

同机第一阶段的独立 B8 对照测得 Granite fused MoE 18.464 µs、SM active 82.63%、长期记分牌 6.62%、barrier 8.62%；Llama KV 写入为 5.920 µs，约 0.04 waves/SM；单独 eager 的 Llama GEMM 为 35.68 µs。这些数值仅作历史交叉核验，软件版本与本轮实例分列。[第一阶段单 kernel 计数器](../results/ncu/) · [第一阶段原始统计](../tables/warp.csv)

| B / 专家投影 | CTA / 参与 SM | 提前返回 | CTA 本体跨度 µs | 末次 CTA 启动后 µs | SM 时面积覆盖 % | 原生 / 打点 Event µs |
|---|---|---|---|---|---|---|
| 1 / 0 | 128 / 114 | 0 | 7.58 | 7.46 | 70.71 | 22.88 / 22.86 |
| 1 / 1 | 128 / 114 | 0 | 5.28 | 5.18 | 76.04 | 21.33 / 20.75 |
| 8 / 0 | 544 / 114 | 128 | 33.71 | 9.54 | 84.26 | 49.78 / 50.67 |
| 8 / 1 | 544 / 114 | 128 | 11.50 | 4.82 | 75.72 | 27.31 / 28.35 |
| 32 / 0 | 736 / 114 | 192 | 39.26 | 12.77 | 85.77 | 57.01 / 56.38 |
| 32 / 1 | 736 / 114 | 192 | 13.26 | 5.15 | 90.06 | 30.58 / 30.40 |

这里使用真实路由、两次真实专家投影，固定 tile 及数学路径。每个 CTA 用 %globaltimer 与 %smid 记录 body 起止和早退分支，并逐元素比较两个实现的输出。SM 时面积为每个 SM 至少一个 CTA body 运行的并集，只能观察被打点部分。最后一次启动之后仍有 CTA 在做必要计算。Event 包含提交和调度边界，与设备内 body 跨度不同；即使尾部消失，后继还受完整投影、Combine 和下一层约束。[逐 CTA 计时统计](tables/cta.csv) · [寄存器与打点成本](tables/cta_cost.csv)

![真实专家投影的逐 CTA 观测](figures/ctas.png)

对这两个被测 B8 投影，假设所有 CTA 本体的实际服务时长保持不变，即使允许无限 SM 并同时启动所有 CTA，每个投影也至少要等最长 CTA 完成。用逐次实测的整体跨度减去最长 CTA，重排最多可节约 4.75、4.30 µs（跨进程中位数）。这是放宽硬件约束后的局部上限，不能直接乘层数充当真实请求收益。

| Llama B / 输入 | 原生 TPOT ms | split≤1 TPOT ms | split≤8 TPOT ms | split≤1 相同生成序列 | split≤8 相同生成序列 |
|---|---|---|---|---|---|
| 1 / 1024 | 9.33 [9.33, 9.48] | 9.51 [9.50, 9.67] | 9.35 [9.34, 9.50] | 6/6 | 6/6 |
| 8 / 1024 | 10.71 [10.70, 10.72] | 10.43 [10.43, 10.56] | 10.71 [10.71, 10.74] | 42/48 | 48/48 |
| 4 / 4096 | 11.05 [11.05, 11.06] | 11.18 [11.17, 11.19] | 11.06 [11.06, 11.07] | 18/24 | 24/24 |
| 1 / 16384 | 10.40 [10.40, 10.40] | 14.34 [14.32, 14.40] | 10.39 [10.38, 10.39] | 6/6 | 6/6 |

改变 FlashAttention 在 Graph 下允许的最大 split 改变 KV 序列方向的并行度和归约。B1/16K 降为 1 后 TPOT 明显增加；B8/1K 的小幅变化不能推广到长上下文。不同归约顺序可以影响 BF16 贪心轨迹，表中摘要按完整 128-token 序列计数。输出不一致的单元未作为等结果加速证据。[输出逐波核对](tables/output_checks.csv)

## 已有机制、证据边界与立项判断

![同一 Graph 的追踪扰动与同量 KV 的准入干预](figures/causal_controls.png)

左图每条线跟踪同一进程中同一 Graph 的三个采集阶段，纵轴按本进程开启追踪前的耗时归一化。右图按独立批号连接两种策略，起点是核对字节后的最后一笔 H2D 结束，终点是恢复请求所在 batch 首个 Attention 启动。每种模型和策略均有三批。

| 候选问题 | 根因证据、已有机制 | 剩余损失与实际端到端价值 | 判断 |
|---|---|---|---|
| 小模型控制路径 | 异步调度覆盖跨步准备，Graph 复用模型执行。三批 CPU 亲和性和输出发布干预见 A | B8/1K 打开原生异步，Qwen 0.5B 完整波次缩短 29.1%，Llama 8B BF16 缩短 12.0%。在已启用异步和 Graph 的 Granite 上，增加 CPU 核或取消中间输出都未提速 | 保留 CPU 饱和部署这一条件。现有异步基线之上的额外可回收时间仍未知 |
| Graph 就绪后发射 | 同步记录提交、普通前驱和全局空窗。在同一实例上开关跟踪会改变设备端完成时间 | 将就绪与空窗边界各缩去 256 ns 后，三个框架／模型组合每 Replay 剩余见证的中位数落在 0–3.12 µs。无跟踪硬件发射损失仍未知 | 停止以长 kernel 间隔为依据的硬件调度器开发 |
| 恢复任务准入 | 完成通知随执行结果返回，可能错过一个调度轮次。内置预算可提前准入，设备仍等待 KV 就绪 | 1 GiB 实际 DMA 结束到首个 Attention 的中位数从 31.15 ms 降至 0.46 ms。汇总命中 0 个缓存 token 时，Agent 获得 1.139–1.149× 加速，整波为 0.972–0.997×。预算之上的净增益尚未测得 | 用调优预算作基线，优先检验混合流量下恢复任务尾延迟与在线 goodput 的权衡 |
| CTA 尾部与 split | 特定形状有早退和有限并行度。FlashAttention 已支持原生分片，MoE 按专家分组 | 保持 CTA 本体时长，假设无限 SM，两个 B8 专家投影重排上限分别为 4.75 和 4.30 µs。B1/16K 限制 Attention split 后 TPOT 从 10.40 增到 14.34 ms | 当前不投入通用 CTA 重排或新 kernel。端到端剩余收益尚未证实 |

vLLM MRv2 的设计已经覆盖 GPU 原生输入准备、采样和异步调度，SGLang 的 overlap scheduler 已覆盖跨步提前准备。CUDA 对直线图的重复提交已有优化；CUDA Graph 的拓扑、节点与程序化依赖各有不同执行语义。Nsight 的图级和节点级跟踪也只有不同的可见性。将“CPU 少做工作”“Graph launch 变快”和“单个 GPU 节点更早启动”作为同一个贡献会高估新意。[vLLM MRv2](https://vllm-project.github.io/2026/03/24/mrv2.html) · [SGLang overlap](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/) · [NVIDIA 复用 Graph 的提交改进](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/) · [CUPTI](https://docs.nvidia.com/cupti/main/main.html)

KV 恢复的强基线是 vLLM 的同步加载字节预算。若继续，只应检验实际流量下不同恢复大小、完成相位与在线负载引发的权衡，报告受恢复影响请求的比例、同负载的 SLO goodput、完整任务尾延迟及开销。已有的缓存、异步加载或优先调度不构成单独创新。[vLLM KV 卸载指南](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/) · [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/) · [Nsight Compute 指标定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

NanoFlow 已展示将操作分成 nano-batch 后重叠计算与通信，本文保留原生 batch，测到的控制区间尚未证明值得改变这一边界。Mooncake 的跨级 KV 缓存和全局调度表明“恢复 KV 并安排请求”已有系统先例。FlashInfer 已支持根据请求长度安排 CTA 与归约工作；本轮 split 对照和逐 CTA 标记进一步约束了可能的剩余收益。[NanoFlow，OSDI 2025](https://www.usenix.org/conference/osdi25/presentation/zhu-kan) · [Mooncake，FAST 2025](https://www.usenix.org/conference/fast25/presentation/qin) · [FlashInfer，MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/file/dbf02b21d77409a2db30e56866a8ab3a-Paper-Conference.pdf)

### 负结论与未决项

单卡、固定输入、贪心解码和有限并发支撑机制推断，尚不能回答全服务生产负载的尾分布。模型精度、接口、Graph 执行模式均可能改变数值路径；固定 token 数只保证工作量。没有匹配 ID 的接口仅能确认等量生成。split 和不同后端的实际摘要差异保留在表中。主机调度用每线程 schedstat，系统 perf 权限限制了全机抢占分析。没有直接读出 GPU 命令处理器的调度决策；局部空闲、warp stall 及同一秒内多个层级的等待严格分账。[跨模式输出摘要](tables/output_checks.csv) · [所有运行及失败](raw/attempts.csv)

运行审计收录 232 次启动及 23 次非零退出；另按独立标记识别到 3 次有外部上下文的尝试（可与非零退出重合）。包括 CUPTI 多订阅器冲突、Graph v2 特殊依赖、早期 clone 解析修复、守卫识别服务子进程及 NCU 失败。失败样本未参与延迟估计，成功的对应重测具有独立记录。仅保留实际成功采集的硬件指标。 源码索引列出了基线中实际执行的调度、结果同步、同步加载预算和 FlashAttention split 配置的匹配行、相对路径与文件校验值。实测版本的 split 上限默认是 32。[运行环境源码定位](raw/source_index.csv)

本次发布还记录了加强验证的覆盖度。下表按成功退出且有完成标记的进程计数，候选工况和异常退出均保留。结论只使用已取得的观测。

| 加强验证 | 已取得 / 配置进程数 |
|---|---|
| eager 路径 NCU 五类算子 | 15 / 15 |
| 128 MiB CUPTI 13 字节匹配补测 | 3 / 3 |
| 1 GiB native / budget 最早 GPU 消费 | 6 / 6 |
| 真实 Graph 同实例关闭 / 开启 / 关闭追踪 | 6 / 6 |
| 小 Dense 和 FP8 的节点、同步消融 | 18 / 18 |
| 隔离后续汇总的前缀缓存 | 6 / 6 |
| Llama 原生 Graph / Node / 无 profiler / 主线程及 Qwen 1.5B 同步 | 15 / 15 |

**结论。** 本轮可用于工程部署的是 KV 恢复的原生准入策略及其代价曲线。最有价值的下一项研究是检验这种代价能否在真实恢复分布下转化为稳定的系统级改进。本轮证据尚不足以立项开发新的 GPU Graph 调度器或 CTA 调度硬件。
