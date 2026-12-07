# H100 上的 LLM 推理停顿：从请求边界追到 CUDA Graph 节点

**Phase 2 根因分析 · 单卡 H100 PCIe · 2026 年 12 月 7 日**

CPU 卸载的 KV 恢复后，完成通知随执行结果返回，可能错过一次调度机会。在允许后续汇总请求复用前缀的五种工况下，启用 vLLM 原生的 1 GiB 同轮加载预算，使恢复型 Agent 获得 **1.21–1.30×** 加速，整波请求时间略有上升。单独缩短通知路径带来 **1.019–1.027×** 加速。{{contrast_summary}}

Granite 旧 HTTP 窗口中，vLLM 的 29.96 ms 空窗只有 1.01 ms 位于已匹配 Replay 内，SGLang 的 32.93 ms 空窗中有 5.73 ms 位于 Replay 内。节点级跟踪能看到已提交且普通依赖已满足的空窗。{{crossover_summary}}真实工作流尚未证实新的 Graph 发射器或 CTA 调度器能获得 5% 端到端收益。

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

{{historical}}

![原服务窗口的设备空窗拆分](figures/phase1.png)

Granite / vLLM 的 29.96 ms 中，首尾共 6.59 ms，图内 1.01 ms，图外内部间隔 22.36 ms。SGLang 的 32.93 ms 中相应为 8.19、5.73 和 19.01 ms。这些波次包括首次输入、输出发布、prefill 和 decode，不能代表长期稳态 GPU 利用率。单看旧的百分比会高估逐 token 控制器的优化空间。

### 真实模型与成熟执行模式

B8、1024 输入、128 输出，每波 8 个请求。下面使用正常计时，每列对应不同边界；SGLang 的批量 Engine 接口只返回整次结果。[全形状表及波动](tables/performance.csv) · [逐波数据](tables/waves.csv)

{{serving}}

{{modes}}

{{fast_models}}

![请求规模、模型和接口对实际性能的影响](figures/serving.png)

{{control_interpretation}}

{{correctness}}

Qwen 两个规模保留相同系列、同精度。Llama FP8 是成熟量化反例，本轮量化权重与 BF16 权重数值不同，性能差异涵盖算术与带宽变化。不同模型 TPOT 的排序本身不足以识别同一项控制成本。Granite 的最大上下文为 4096，因此 128-token 输出对应的最长输入是 3968；Llama 覆盖 B1/16K 与 B4/4K。比较形状和图池也会改变内核选择。[配置和运行入口](engine.py)

在真实 decode 第 18 步冻结当前输入、KV 索引、输出缓冲区，截取被 Full Graph 捕获的 forward callable。B8 的 forward 为 **7.12 ms**，预构建 Replay 为 **2.61 ms**，三批隐藏状态相对误差均为 0。另一个整波结束后重放的测点为 1.72 ms，此时缓冲区已经推进，不能用它估计服务的可消除开销。Graph 已经吸收大部分逐算子提交成本。[配对 CUDA Event](tables/fixed.csv) · [捕获方法](forward.py)

### CPU–GPU 时间账本

以下是 B8、1K 带轻量 hooks 的 vLLM 主线程阶段，单位 µs/step。嵌套调用分配给栈最深的标签；每行先按进程汇总。各行中位数不可直接相加重建一个具体步骤。主机看到的取输出时间常含必要的前序 GPU 等待。调度器、KV 分配与输入准备也可能与另一批 GPU 执行重叠。[每线程各步](tables/cpu_step_exclusive.csv.gz) · [schedstat](tables/schedstat.csv)

{{cpu}}

{{threadrun}}

{{aligned}}

![相同 Nsight 时钟域中的实际 CPU 提交、计算与搬运轨迹](figures/aligned_timeline.png)

上图是同一进程第 15–17 个 decode 步；下方放大第二次主机 Graph 提交附近的 300 µs。CPU 可以在 GPU 仍处理上一批时提交下一张图。在这个时刻观察到主机提交，并不意味着 GPU 当即切换到新批次。

逐区间表保留 kernel、H2D、D2H、D2D、set、CUDA API、主线程阶段与设备空窗的交集。每个 NVTX 步骤的各行时长相加严格等于该窗口长度；采样提交与取样结果、输出状态更新、准备输入和 Graph Launch 分列。主线程运行队列与阻塞分开记录；未标记区间保留原时长。HTTP 服务内部未逐请求还原每一条 Python 线程，其网络边界和 GPU 边界独立测量。[vLLM CPU–GPU 区间账本](tables/control_path_ns.csv.gz) · [设备各态](tables/device_step_states.csv) · [SGLang Decode 的调度线程与 GPU](tables/sglang_control_ns.csv.gz)

## B　CUDA Graph 内外空窗：提交、依赖与真实设备活动

对旧版 Nsight 原始数据库里超过 20 µs 的整波间隔，以两端活动的精确时间戳、进程内 correlation、Exec 标识重新连接。这是另一套旧波次，时间总数不可与前节 Kineto HTTP 窗口相加。[逐个间隔](tables/phase1_gap_events.csv.gz) · [计数与时间](tables/phase1_gap_class.csv)

{{oldgaps}}

Granite 两端可识别的长间隔均在图外或者进入图时发生。Llama 有一个真正位于同次 Replay 内的 307.363 µs 间隔，来自 prefix_hot，前后均为 Triton elementwise，旧轨迹未保存对应的边及全部前驱状态。该事件的根因标记 **Unknown**。图外间隔也不必然由 CPU 导致；例如下一任务可能早已入队。

### 在新引擎中建立就绪证据

捕获真实 Graph 的模板节点、带类型的依赖边、克隆及实例信息。按一次 GraphLaunch 的 correlation 关联 kernel 和 copy，逐节点递归穿过可确认的 empty node。普通边以所有前驱活动完成和 CPU 提交 API 返回中的较晚者作为保守就绪见证；根节点的外部 stream 条件、未观测前驱及允许提前启动的 programmatic 边单列。最终将这些区间与全部 stream 空窗取交集再求并，避免把多个就绪节点重复计时。[实现](graph_analysis.py) · [逐节点提交、前驱和启动](tables/node_readiness.csv.gz) · [逐次 Replay](tables/replays.csv)

{{newgraphs}}

{{disturbance}}

{{witness}}

{{edgeaudit}}

CUDA 的程序化边可以让下游 kernel 在前驱全部退休前开始执行；下游首次读取依赖数据仍需满足同步语义。SGLang 观测到的约 34 µs 重叠说明 kernel 已开始，单凭这个时间戳无法断定结果已经可消费。[CUDA Programmatic Dependent Launch](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)

表中的“见证”说明在该仪器下，程序可见的普通前驱和提交条件均已满足。命令处理器内部的队列、记分牌、资源准入以及 profiler 自身的影响没有单独硬件计数。全图跟踪把整个 Replay 记为一个设备跨度，因此只能估计图外空窗。SGLang 首版按 replay 次数触发，进入了多个不同 Exec 的分段路径；随后按运行时 batch.forward_mode.is_decode() 重新采集，只有后者用于稳态 Decode。[采集源码](sgdecode.py)

### 因果对照与测量扰动

合成图比较 8/64/256 节点串行链、分支汇合、计算加 H2D；每节点 grid 取 1 或 114 CTA，循环 8 或 256 次。每个输出元素及所有中间节点逐值 CPU 校验。CUDA Event 测量整图设备时长，主机时钟测提交。另一次运行由 CTA globaltimer 标记首尾，涉及访存和打点自身开销；其遮盖范围是 CTA 本体。各模式独立启动，正常性能不混用重型 profiler。[完整矩阵](tables/micro.csv) · [CTA 本体见证](tables/micro_body.csv)

{{micro}}

![图级与节点级跟踪扰动](figures/graphs.png)

同一条 64 个短节点串行链，独立 Event 测到约 77.7 µs，开启节点跟踪后约 120.8 µs；仅改变观察方法就增加约 43 µs。真实模型也有不同跟踪模式给出差异明显的空窗。微基准支持“细粒度执行存在成本”，却无法将其端到端全部收回。长计算和分支拓扑的反例保留在矩阵中。没有证据表明旧轨迹的数十至数百微秒空档普遍由已就绪任务被 GPU 调度器延迟所致。

## C　恢复型 Agent：必要批次边界和额外等待

Llama-3.1-8B BF16，原生 OffloadingConnector，固定 6 GiB GPU KV、3 GiB CPU KV。先预置 donor 的前缀，成对测 GPU 驻留和实际 CPU 恢复；在线 peer 各生成 64 token，donor 各生成 8 token。收到 donor 输出后启动真实 Python AST 工具进程，汇总调用实际读取 donor 输出 token 和工具判定，再生成 16 token。Agent TCT 从 donor 到达到汇总完成，整波时间从 peer 到达并覆盖所有请求。这是固定依赖的可复现工作流，仅检验该恢复路径。[运行代码](restore2.py) · [原始波次](raw/restore_native_timing_0/waves.json)

改变 B=1/8/16、上下文 1025/4097/8193、donor 数 1/2、到达相位为 peer 输出步 1/4/12/13。单卡本机支持的执行深度为同步 1、异步 2。early 在已有 worker 完成通知后，在下一调度入口转发一次就绪集合，保留失败检查和去重；没有另开可抢占的 GPU 批次。budget 使用原生 1 GiB sync_load_budget_bytes，允许负载合格的请求同轮调度并在消费前等待数据。这两种干预走不同的路径。

**原生异步，B8，单个 1 GiB donor，在第 4 步到达。** 同流 DMA 末端标记到 worker 轮询 2.55 ms，轮询到完成通知约 0.01 ms，通知随已有执行结果返回 scheduler 为 17.92 ms。scheduler 收到后到首个可合法准入的调度入口为 0.98 ms，入口到实际准入为 0.40 ms。worker 通知后有一次调度入口到达时 scheduler 尚未收到结果。早转发把通知到接收降至 8.41 ms，收到后到合法入口约 0.006 ms。单个进程的半步相位并非普适常数。[逐事件](tables/restore_events.csv) · [必要与额外边界](tables/restore_control.csv)

{{consume}}

{{kv}}

{{negativecontrol}}

![KV 恢复事件链和任务级代价](figures/restore.png)

**正确性。** 四种策略各检查 624 份请求输出摘要，均与同批 native 对照以及配对 resident 对照一致，包括在线 peer 和第二轮汇总。普通同步调度降低恢复 TTFT，也牺牲了后台重叠；在 1 GiB 工况下不足以改善 Agent。成熟的同步加载预算在这五个条件下获得最大的恢复收益，同时让部分 peer 更晚完成。大额恢复、分布式 worker、多设备和高饱和服务的最优准入策略仍未验证。[哈希核对](tables/restore_ids.csv) · [包含 resident 反例的配对明细](tables/restore_paired_blocks.csv)

## D　热点 kernel：从局部空闲到可优化上限

先在真实 B8/1K Node trace 用所有 stream 的区间并集，计算移除一整个算子家族后、设备活动覆盖最多可能减少的时间比例。该值是固定观察窗口内的暴露面积；它忽略必要计算、依赖及其他瓶颈。以它作为“整家族瞬时完成”的乐观参照，不能当成可实现加速。[逐运行及所有家族](tables/kernel_exposure.csv)

{{hot}}

{{counter}}

{{cta}}

{{split}}

## 已有机制、证据边界与立项判断

{{intervention_figure}}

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

{{audit}}

{{supplement_status}}

**结论。** 本轮可用于工程部署的是 KV 恢复的原生准入策略及其代价曲线。最有价值的下一项研究是检验这种代价能否在真实恢复分布下转化为稳定的系统级改进。本轮证据尚不足以立项开发新的 GPU Graph 调度器或 CTA 调度硬件。
