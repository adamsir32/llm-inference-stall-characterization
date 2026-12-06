# 单张 H100 上的 LLM 与 Agent 推理停顿实测

**结论。** 十项筛查中，最值得追踪的是 **KV 恢复完成后到请求重新获准计算之间的等待**。vLLM 0.34 原生异步调度下，128 MiB 和 1 GiB 的真实恢复均有约 20 ms 的通知至准入间隔。独立的生产 HTTP 试验确认它所在的恢复路径影响用户。1 GiB 恢复相对驻留使 donor TTFT 中位数从 182.4 增至 244.6 ms，九请求最后一个 token 从 268.7 增至 297.3 ms。关闭异步调度后，该恢复请求首 token 提前约 28 ms，整波仍约 296 ms。128 MiB 时，关异步能提前首 token，却使整波变慢。建议只继续检验选择性提前准入是否改善真实 Agent 的关键路径；当前证据不足以立项开发新硬件。

另一个大信号有现成的软件控制。两条长提示插入正在 decode 的请求后，将每步 prefill 预算从 4096 调到 256 token，使在线请求的最大 ITL 中位数从 157.8 降至 15.4 ms，但新请求首 token 变慢。旧单进程引擎的冷 Grammar 和旧 4 GiB 搬运造成的严重串行化都未在新版生产服务或执行路径中等幅复现。

## 1. 平台、负载与分母

单张 NVIDIA H100 PCIe，114 SM，驱动可见 81,559 MiB，PCIe 最大 Gen5 ×16，功耗上限 350 W，MIG 关闭。CPU 为 Ryzen 9 9950X，主存约 123 GiB，Linux 6.14。真实 BF16 权重为 32 层 Llama-3.1-8B 和 24 层 Granite MoE 1B。vLLM 0.11.0、PyTorch 2.8 用于逐步插桩，与历史实验对接。另建隔离环境运行 vLLM 0.34.0 / PyTorch 2.14.0 和 SGLang 1.0.0 / PyTorch 2.14.1，两个服务均使用原生批处理。Nsight Systems 2024.6.2、Nsight Compute 2025.1.1、CUPTI/Kineto 及 NVML 分别承担事件、单 kernel 计数和低频设备观察。[环境和源码哈希](results/environment.json) · [运行记录及失败原因](results/attempts.csv)

主要计时条件各重启三个进程，每个进程内重复三次。DMA 在线干预每批四次，队头测试每批七次。除必须先冷后热的比较，组内按固定种子交错工况。统计以观测中位数和各独立批中位数的最小、最大值报告。同批请求共享随机性，72 个请求不等于 72 次独立实验。设备时间线和单 kernel 计数来自另开的 profiling 进程，仅用于定位。没有将小样本最大值当成总体 p99。[实验脚本](reproduce.sh) · [复现与数据字典](REPRODUCE.md)

离线负载覆盖 B1/4/8，对话、代码、256-token 常规提示、1K 前缀、4K 级长提示、错峰和两轮工具反馈。Granite 长提示取 4000，给生成预留其 4096 上下文空间。请求固定输出预算，temperature=0。引擎记录 token ID 发布。生产 HTTP 独立客户端记录首次非空文本、所有 SSE 分片、服务端 token 数和最后响应。TPOT 分母为生成 token 数，分片间隔可能包含多个 token。冷 Grammar 另记整波释放至首 token，以免串行入队漏计。[逐请求引擎数据](tables/requests.csv.gz) · [逐请求 HTTP 数据](tables/http_requests.csv.gz)

## 2. 模型、框架与负载分布

生产服务的 B8 波次每个请求输出 24 token。此表为无 profiler 的性能。吞吐按整波输出量除以完成时间，TTFT/TPOT 展示同一编号的普通请求。SGLang 和 vLLM 使用各自的成熟后端，两者的差额同时包含引擎、内核及客户端组织差异。

<!-- serving -->

|HTTP 服务|模型|波次 ms [三批中位范围]|请求 0 TTFT ms|TPOT ms|输出 token/s|
|---|---|---|---|---|---|
|vLLM 0.34|granite|78.95 [75.80, 79.18]|22.85|2.30|2,431.91|
|vLLM 0.34|llama|246.75 [246.40, 248.15]|25.88|9.37|778.11|
|SGLang 1.0|granite|73.49 [72.02, 74.84]|17.41|2.29|2,612.75|
|SGLang 1.0|llama|245.76 [245.63, 247.09]|23.95|9.57|781.26|

<!-- end serving -->

下表来自 vLLM 0.11.0 原生 CUDA Graph。TTFT 从各请求开始提交计时。相同模型内可以比较冷、热前缀。跨工况的 token 数、批量、到达过程或查询本身可能不同。固定 batch 内测到的最大间隔与生产服务的文本分片间隔分别保存在原表中。[全部请求分布](tables/engine_requests.csv) · [全部波次分布](tables/engine_waves.csv)

<!-- workloads -->

|模型|工况|请求数|TTFT ms|TPOT ms|请求内最大发布间隔的中位数 ms|输出 token/s|
|---|---|---|---|---|---|---|
|granite|burst|72|7.89|3.14|3.21|2,334.65|
|granite|chat|9|7.29|2.35|2.41|375.41|
|granite|code|36|7.90|2.78|2.89|1,300.71|
|granite|long|36|36.60|3.11|3.23|765.87|
|granite|prefix_cold|72|17.48|3.35|3.45|1,860.17|
|granite|prefix_hot|72|9.01|3.37|3.46|2,130.06|
|granite|stagger|72|7.20|4.10|7.21|1,040.44|
|llama|burst|72|15.56|9.96|10.07|774.00|
|llama|chat|9|12.53|9.58|9.65|102.50|
|llama|code|36|13.54|9.69|9.78|402.28|
|llama|long|36|171.60|10.33|10.83|195.44|
|llama|prefix_cold|72|47.92|10.28|10.76|632.05|
|llama|prefix_hot|72|13.90|10.31|10.84|757.59|
|llama|stagger|72|10.81|10.10|10.83|423.33|

<!-- end workloads -->

## 3. 跨层时间账本

对每个有需求的测量窗口，将 CUPTI 的 kernel、memcpy、memset 起止点排序，使用活跃计数求区间并集，再切成四个互斥集合。四列相加等于窗口长度。没有被采集到 CUDA 活动的区间包括就绪等待、前后端处理和必要依赖；NVML 的 100 ms 采样无法证明每个微秒上所有硬件均无活动。生产 HTTP 的首尾还包含网络栈与本机客户端。每个组合单独做一条重型轨迹，以下四个百分比只描述本次轨迹。[生产设备时间线](tables/serving_intervals.csv.gz) · [生产窗口账本](tables/serving_device.csv)

<!-- device -->

|服务|模型|kernel 数|窗口 ms|仅计算|仅传输|重叠|未见设备活动|占窗口|
|---|---|---|---|---|---|---|---|---|
|vLLM 0.34|granite|10158|87.70|57.58|0.13|0.03|29.96|34.16%|
|vLLM 0.34|llama|10909|251.73|235.78|0.16|0.03|15.76|6.26%|
|SGLang 1.0|granite|12675|86.48|53.36|0.12|0.08|32.93|38.08%|
|SGLang 1.0|llama|10979|252.74|233.38|0.14|0.33|18.90|7.48%|

<!-- end device -->

旧引擎逐请求和逐步 NVTX 与 GPU 时钟用同名 step 起点对齐。Granite 匹配 154 个，Llama 匹配 155 个，绝对残差中位数分别为 0.120 和 0.287 µs，最大 2.500 µs。每个父窗口与子 step、多个请求相交的同一段 GPU 时间，都只在选定层级内汇总。[时钟校准](tables/alignment.csv) · [逐步设备账本](tables/device_ledger.csv) · [请求生命周期交集](tables/request_device_ledger.csv)

![两模型、六个负载的 GPU 活动区间占比](figures/device.png)

在单独的 hooks 采集中，/proc/thread-self/schedstat 记录主提交线程运行时间与就绪排队。对每个 engine step，墙钟减去这两项得到阻塞、其他等待和读取计数的残差。其余线程及 GPU 可同时执行。嵌套 CPU 调用按最内层活动归给唯一函数，execute_model 的独占墙钟仍可包含等待设备完成。Llama 的 317 个原生 step 中，输入准备共 45.15 ms，分配 6.74 ms，采样 7.69 ms，输出处理 6.51 ms；Granite 的 316 个 step 对应为 46.41、7.25、8.20、7.12 ms。[逐 step 线程账本](tables/host_steps.csv.gz) · [逐函数独占时间](tables/exclusive_host.csv.gz) · [历史 CPU 算子](reference/ops/serving_cpu.csv) · [历史 GPU 算子](reference/ops/gpu_complete_steps.csv)

<!-- host -->

|模型|执行模式|step 数|step 墙钟总 ms|主线程运行|运行队列|其余等待与采样残差|
|---|---|---|---|---|---|---|
|granite|graph|316|1,761.80|1,364.87|1.39|395.53|
|llama|graph|317|3,453.63|3,462.82|0.14|-9.33|
|llama|spec|64|663.14|663.00|0.01|0.14|

<!-- end host -->

## 4. 十项定向验证

|潜在停顿|受阻实体与机制|控制实验、影响及证据边界|
|---|---|---|
|1. 工具竞争 CPU|推理提交线程或服务前端与工具争抢可运行核|固定六个真实编译进程及其输出摘要；分核通常缩短推理波次，工具与推理共同完成的 join 未必变快。历史 Linux 提交线程排队与 GPU 时间线提供机制正对照。|
|2. DMA 队头|小型 H2D 在大传输之后完成|512 MiB 在前，关键 2 KiB 完成时间为 9.69 ms；关键数据先发时为 0.012 ms。把大传输切成 16 MiB 片而立即提交余片，仍约 9.70 ms。运行于独立流的真实新引擎可将绝大部分大传输与 decode 重叠。|
|3. 结构化输出|冷 schema 的提交或编译可推迟整批准入|离线旧版的首用效应很大，独立 HTTP 客户端在两个新版服务上均只观测到毫秒级首用差。解析与编译的逐指令份额 Unknown。|
|4. KV 页与管理|物理 KV 池过小导致请求暂缓准入|见物理块数干预。分配及块表提交的 CPU 时间不足以解释数百毫秒差额。没有观测到抢占。|
|5. 完成通知|恢复请求等待 worker 轮询、通知和 scheduler 下一次准入|真实 CPU KV 和完成事件记录显示两个版本都有可测间隔；在线请求同时推进。可消除部分和真实 Agent 到达频率仍待确定。|
|6. Graph 失配和模式|批形状决定 FULL/NONE，整段 eager 也会改变 kernel 与发射路径|记录真实 dispatcher 的次数；B8 普通 Llama graph/eager TPOT 9.96/10.70 ms。混合比较存在输出不一致，单次形状回退的独立损失 Unknown。|
|7. 同步和跨轮反馈|设备结果、采样或工具结果是下一步的输入|同步 API 与空窗取交集；工具真实完成前的等待按数据依赖记账。单个长同步 API 的墙钟不能直接转为 GPU 空闲。|
|8. 突发到达|长 prefill 占用可调度 token 预算，使已在执行的 decode 等待|第四个输出 token 后注入长输入，完成相同工作仍可改变最大 ITL 一个数量级。固定输入的前缀缓存也降低 TTFT；纯分词成本与突发组批成本仍混合。|
|9. 投机验证与回退|草稿接受与拒绝改变每次验证推进的 token 数|真实多进程引擎观测到接受与拒绝；保持输出相同，三类提示都更快。仅凭拒绝数无法识别额外设备空窗或物理 KV 清理耗时。|
|10. CTA 与 warp|小 grid、未均匀分布的 tile、访存或依赖等待|原生 KV 和 MoE 单 kernel 计数、同机 CTA 探针给出不同机制。未建立普遍的整步可消除长尾。|

### CPU 竞争与任务级影响

生产服务固定四个推理逻辑核，另四个核在所有组均可用于独立工具。同核与分核两组都完成相同的六份编译，调度控制只改变它们使用的核池。每个工具编译 96 个 Python 标准库模块。下表无工具列提供推理基线，同核与分核的 join 才是同工作量的任务对照。[逐波记录](tables/http_waves.csv) · [输出一致性](tables/http_hash_summary.csv)

<!-- tools -->

|服务|模型|无工具 HTTP ms|同核 HTTP|分核 HTTP|同核 join|分核 join|
|---|---|---|---|---|---|---|
|vLLM 0.34|granite|78.95|98.48|79.52|289.47|283.22|
|vLLM 0.34|llama|246.75|256.98|245.31|290.28|298.56|
|SGLang 1.0|granite|73.49|107.56|74.93|324.47|275.42|
|SGLang 1.0|llama|245.76|260.28|246.07|327.79|279.60|

<!-- end tools -->

前序 CPU–GPU DAG 正对照中，四工作流的一类工况静态隔离将波次中位数从约 1101 降至 1065 ms；工具主导工况从 922 升至 969 ms。单条工具主导默认轨迹中，提交线程排队 130.1 ms，与已准入推理重叠的设备空窗 115.5 ms。这两个量有交集。真实工具可造成提交延迟，跨资源的最晚分支决定任务收益。[前序原始 Linux 与 GPU 账本](reference/cpu/trace_summary.csv) · [前序研究仓库](https://github.com/adamsir32/agent-cpu-gpu-dag-phase1)

![服务框架、模型和工具核池对 HTTP 波次时间的影响](figures/serving.png)

### 搬运串行化与完成通知

旧路径中，4 GiB 搬运约 74 ms，曾观测到注入点处模型计算未能重叠。相同容量等级与 B8 × 4K 工况在 vLLM 0.34 中，用真实 worker 注入预分配 pinned H2D，在执行调用之前或之后发射。独立计时的波次中位数分别为 307.27、306.82 ms，无注入为 302.14 ms。每波请求 0 的最大 ITL 从 12.49 增至 13.43、13.24 ms；三批各四次。另开的 CUPTI 轨迹中，74.48 ms 的传输与模型 kernel 交集为 73.89 ms。小传输的队头现象成立，而重叠的大 DMA 对该在线波次额外影响约 1.5%–1.7%。物理根因在 HBM、L2、PCIe 仲裁之间尚未分解。[队头试验](tables/dma.csv) · [在线计时](tables/dma4_trials.csv) · [实际传输交集](results/dma4_profile_0/overlap.csv) · [旧路径时间线](reference/dma/profile_step.csv)

真实恢复实验把已经算好的前缀保存在 CPU，使 GPU 上对应前缀失效，后台 B8 请求已收到四个 token 后加入 donor。每个 donor top-level job 记录搬运字节、真实 CUDA end event 被观察的时间、worker 报告完成以及 scheduler 首次给 donor 分配计算的时间。异步观察线程可能较迟醒来，因此正的“观察至通知”是设备真正完成至通知的下界。缓存驻留对照走同一工作负载。以下是 0.34 默认调度的九次波次中位数。[逐次搬运与结果摘要](tables/native_restore_trials.csv) · [原始事件示例](results/native_ready_0/native.json)

<!-- restore -->

|提示 token 数|缓存状态|波次|实搬 MiB|恢复请求 TTFT ms|事件观察至通知 ms|通知至首次调度 ms|同波普通请求输出失配数中位数|
|---|---|---|---|---|---|---|---|
|1025|resident|9|0.00|20.40|—|—|0.00|
|1025|restore|9|128.00|70.50|8.80|19.89|0.00|
|8193|resident|9|0.00|22.17|—|—|0.00|
|8193|restore|9|1,024.00|83.14|2.15|19.75|0.00|

<!-- end restore -->

0.11 的 1025-token donor，观察至通知为 2.46 ms，通知至调度为 10.31 ms。8193-token 工况中旧实现存在同波输出 token 失配，保留逐样本计数，不据此估算正确性等价的加速。0.34 的两种长度均实际搬运，donor 与各自驻留组的输出摘要一致。物理传输、正常批边界、同步观察与潜在多余轮询分别影响 TTFT；直接将两段等待相加会高估优化收益。[旧版通知与逐 token 核验](tables/completion_observations.csv) · [新版完整记录](tables/native_restore.csv)

**可控性验证。** 额外重启三批原生引擎，逐步记录边界，并实际读取生效的 async_scheduling 配置。1025/8193 两种长度下，开启异步的通知至准入为 20.12/20.00 ms，中间均经历一个完整 engine step；关闭后为 10.76/10.89 ms，中间完整 step 数中位数为零。默认路径下其他请求在此期间前进。1025-token 恢复时切到同步令本请求 TTFT 70.11→47.19 ms，却令九请求最后 token 244.62→285.65 ms。72 次各自驻留/恢复以及跨调度对应哈希核验均匹配。[完整 step 和请求记录](tables/restore_policy_trials.csv)

**生产多进程复核。** 使用本机 HTTP 服务、实际 token ID 流和公开 offload 字节计数。八个在线请求中第一个收到第四个 token 后提交 donor；其首次外部到达到第一个 token 是 TTFT，九者最早提交到最后 token 是整波 join。为使用标准单段共享内存分配，这组 CPU KV 池为 1.75 GiB，进程内对照为 3 GiB，GPU 池均为 6 GiB。在线 peer 自身带来 16 MiB H2D，因此 144/1040 MiB 对应相对驻留组净增 128/1024 MiB。两种策略各三次独立重启、每组每批三次，72 波中全部 donor 和 peer 输出与各自驻留组一致。同步模式单独启动在默认模式之后，跨模式差额还可能包含批次时段差异；各模式内部的驻留与恢复顺序交错。客户端打包长 token-ID JSON 也计入 TTFT，服务端阶段不可用两端墙钟相减逐项还原。[HTTP 波次和 counter 差](tables/http_restore_trials.csv) · [首 token、join 和三批范围](tables/http_restore.csv)

<!-- endrestore -->

|原生调度|提示 token|缓存状态|整波 H2D MiB|HTTP donor TTFT ms|九请求最后 token ms [三批范围]|
|---|---|---|---|---|---|
|同步|1025|resident|16.00|25.06|292.61 [288.47, 293.40]|
|同步|1025|restore|144.00|59.34|293.39 [290.24, 301.23]|
|同步|8193|resident|16.00|178.54|298.22 [289.45, 304.62]|
|同步|8193|restore|1,040.00|216.87|296.28 [295.13, 298.73]|
|异步|1025|resident|16.00|35.00|264.83 [264.06, 282.24]|
|异步|1025|restore|144.00|83.85|264.95 [264.39, 289.61]|
|异步|8193|resident|16.00|182.37|268.68 [268.32, 286.32]|
|异步|8193|restore|1,040.00|244.62|297.31 [295.39, 307.06]|

<!-- end endrestore -->

下图每个点是同一独立进程、相同重复编号下“恢复减驻留”的一对观测，横线为配对差的中位数。它与前表“两组中位数相减”的统计量含义不同。[逐对差值](tables/http_restore_pairs.csv) · [配对汇总](tables/http_restore_paired.csv)

![KV 恢复对目标请求首 token 和九请求尾部完成的配对影响](figures/recovery.png)

对默认异步服务，1 GiB 恢复使 donor TTFT 的配对差中位数为 +58.03 ms，九请求 join 为 +32.02 ms，三个独立批的 join 配对差中位数均为正，范围 +26.04 至 +46.93 ms。128 MiB 的 join 配对差为 +9.96 ms，三个批次从 −17.86 至 +25.55 ms，方向不稳定。1 GiB 时，两种策略的恢复组相较，关闭异步使 donor 的 TTFT 中位数提前 27.74 ms，九请求最后完成只提前约 1 ms。恢复包含额外搬运，配对差不能全算作消除通知等待可回收的时间。

### Grammar、到达和 KV 容量

在 Llama 0.11.0 的单进程逐请求提交路径，192 枚举 JSON schema 首用目标 TTFT 中位数为 283.23 ms，重复使用为 16.77 ms。最大单次 237.31 ms 的设备空窗中，235.81 ms 与首个结构化请求的 add_request 重合，同波普通请求尚未提交。即使普通请求自身的 TTFT 约 18.60 ms，也会漏记此前等待。生产 HTTP 用八个独立客户端发起请求，为每个新枚举集合先用无约束输入预热前缀。vLLM 0.34 的目标冷/热为 27.66/26.83 ms，普通请求 27.02/24.80 ms；SGLang 1.0 的目标为 16.26/13.76 ms，普通请求 25.65/23.03 ms。新版实现、前端与并发模型均有变化，无法只归功于某一编译器改动。对强基线，本实验没有支持数百毫秒持续损失。[原始 Grammar 分布](tables/grammar_engine.csv) · [HTTP 分布](tables/serving_requests.csv) · [请求提交起点](tables/request_device_ledger.csv)

![冷 JSON 空窗中可直接定位到主机函数的时间](figures/cold_admission.png)

固定 B8 与 4352 个调度 token 位置，实分配 KV 池从 512 个 GPU block（1024 MiB）缩至 128 个（256 MiB），波次由 494.3 增至 1068.2 ms。allocate_slots 累计约 0.79→1.14 ms，块表提交约 0.28→0.67 ms；抢占均为零，B1 约 330 ms 且对容量不敏感，输出摘要一致。这定位到可同时准入的工作集和有效合批，单独优化分配器无法追回相应差额。[物理块和调度原始事件](results/pool_256_0/pool.json) · [容量汇总](tables/pool.csv) · [实测图分发模式](tables/graph_dispatch.csv)

持续生成第四个 token 后同时到达两条 4096-token 提示。单独 decode 的最大 ITL 约 9.7 ms。每步 prefill 预算取 256、1024、4096 时，已有请求最大 ITL 为 15.36、44.46、157.8 ms，新请求 TTFT 为 353.2、269.2、316.9 ms。交错三批，包含独占与串行对照，相同输入和哈希校验。短分块对两类请求影响方向不同，现有 chunked prefill 已提供直接控制。[逐次到达干预](tables/collision_trials.csv) · [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal)

### 投机解码、SM 与 warp

vLLM 0.11 单进程直接调用的 get_output 路径未执行多进程主循环的 post_step，导致草稿计数始终为零，最初的 n-gram 对照只能作为失败诊断。启用生产 EngineCore 多进程后，通过返回的 scheduler_stats 读出实际草稿数。每组四请求、各生成 96 token，输出完全匹配。代码续写中位每波提出 420 个、接受 200 个、拒绝 220 个，波次 942.7→501.5 ms，客户端 step 调用约 98→48（含收尾）。复制提示 288/288 接受，946.6→287.5 ms；格式化提示 288 个中接受 252 个，969.7→388.7 ms。拒绝代表额外验证工作，这些样本没有给出独立的物理 KV 回滚停顿。[逐次验证](tables/spec_trials.csv) · [单进程源码](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/engine/core_client.py) · [多进程源码](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/engine/core.py)

![长提示到达与投机解码的实测对照](figures/controls.png)

单独 NCU 运行截取真实 B8 decode 的一层。Granite fused MoE 为 18.464 µs，SM active 82.63%，DRAM throughput 62.92%，tensor pipe 4.02%，active-warps occupancy 23.89%，长期记分牌与 barrier 分别为 6.62%、8.62%。Llama KV 写入为 5.920 µs，仅 0.04 waves/SM，SM active 4.43%，长期记分牌 9.55%。小 grid 本身已限制参与的 SM，warp 条件指标没有可直接换算的毫秒分母。旧 CTA 探针来自同机同类 CUTLASS tile 组织，记录每 CTA 的 SM、起点及 tile store；packed8 一次 1002 个 CTA 的样本，典型 SM 最后一次 store 距离全局最后 store 31.81 µs；packed128 该值 11.09 µs。记录只覆盖被探针包围的部分，普通生产库 kernel 未采到逐 CTA 完成时间。[NCU 原始输出](results/ncu) · [Warp 计数](tables/warp.csv) · [CTA 去重账本](tables/cta_ledger.csv) · [Nsight Compute 指标定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

针对图节点 GEMM 的 kernel replay 和 application replay 都失败。改用独立的 eager decode 成功采到了同名 nvjet GEMM，35.68 µs，SM active 71.92%。该补测有不同执行模式，仅能用于这个 kernel 实例。[eager 原始 NCU](results/ncu/eager.csv)

## 5. 从时间线发现的其他空窗

对采集到的所有波次，不依赖预设 stall 标签，检索超过 20 µs 的设备空窗。按前后活动和后继 CUDA correlation 分组，展示累计时间靠前的组。关联到 graph launch 仅能说明这次发射覆盖后继 kernel；图内间隙还可能含图依赖及设备调度。逐事件表另有窗口、起止、API 与提交前可见部分。多次波次的总量不用于推算全服务损失。[完整空窗清单](tables/gaps_over20us.csv.gz) · [按家族聚合](tables/gap_families.csv) · [空窗与 host 函数的交集](tables/no_activity_host_phase.csv)

<!-- unknown -->

|模型|前一活动|后一活动|关联 CPU API|次数|累计 ms|单次最长 ms|
|---|---|---|---|---|---|---|
|llama|copy_2|copy_1|cudaMemcpyAsync_v3020|154|268.59|237.31|
|granite|copy_2|copy_1|cudaMemcpyAsync_v3020|153|93.13|63.69|
|llama|unrolled_elementwise_kernel|triton/elementwise|cudaGraphLaunch_v10000|84|25.79|0.60|
|granite|unrolled_elementwise_kernel|triton/elementwise|cudaGraphLaunch_v10000|85|25.69|0.59|
|llama|triton/elementwise|gemm|cuLaunchKernelEx|36|22.23|1.95|
|granite|moe|moe|cuLaunchKernelEx|368|17.35|0.98|
|llama|vectorized_elementwise_kernel|triton/elementwise|cudaGraphLaunch_v10000|51|17.08|1.07|
|granite|vectorized_elementwise_kernel|triton/elementwise|cudaGraphLaunch_v10000|50|16.58|0.62|
|granite|elementwise_kernel|moe|cudaLaunchKernel_v7000|365|14.74|0.09|
|llama|copy_1|apply_token_bitmask_inplace_kernel|cuLaunchKernelEx|32|11.48|10.27|
|granite|triton/elementwise|gemm|cuLaunchKernelEx|35|10.98|2.66|
|granite|vectorized_elementwise_kernel|gemm|cuLaunchKernelEx|67|9.12|2.15|

<!-- end unknown -->

两模型中耗时最高的 copy→copy 家族包含冷 Grammar 首次入队，前述 NVTX 对齐和新版 HTTP 是对此的反证检查。其余有相当数量夹在 capture/replay 或 elementwise kernel 之间。尚无保证等价的微干预能删除这些间隔，状态保留为 Unknown。对两个新版框架，Granite 同一 B8 波次均有约三分之一的观测空窗，Llama 仅约 6%–8%；小模型工作时间更短、客户端固定开销占比更高均可解释该现象。仅凭占比无法确认 SM 空转来自服务前端或某个 MoE 专家。

## 6. Agent 级影响与已有机制

新测固定两轮代码检查工作流执行真实子进程与三个因数分解单元测试，工具结果回流第二轮。九波中位 TCT，Llama 为 289.52 ms，Granite 为 120.34 ms；两者工具分别占 53.81、52.91 ms。18/18 个工具调用通过测试。此处成功验证的是工具与反馈路径，模型输出固定预算，未以其作为开放代码题的解题成功率。仅反馈对照的生成预算不同，无法把 TCT 差值解释为工具造成的额外损失。[工作流逐波结果](tables/agent_tasks.csv)

前序真实多轮数据补充工作量覆盖。fine_formal 的 LATS 六会话中位 18 次 LLM、9 次工具、TCT 6.84 s，ReAct 两会话为 4 次、4 次、4.18 s，LLMCompiler 六会话为 2 次、4 次、3.98 s。细粒度 coding 的 12 个正式会话为 8 次、8 次、4.19 s，功能评价零成功。低成功率限制了成功任务吞吐推论；这些是同机历史观测，没有把旧 Agent 与新服务 HTTP 数据拼成一条时间线。[逐会话记录](reference/agent) · [原报告及其他有成功样本的工况](https://github.com/adamsir32/h100-agent-operator-profiling/blob/2e0a77120a3bf00c6e108370d55c2a6e7f65cfe8/reports/AGENT_COMPARISON.md)

PagedAttention 已提供物理页管理，SGLang 使用 RadixAttention 等复用前缀；本实验同输入的冷热对照支持这些机制对 TTFT 的价值。XGrammar 和 XGrammar-2 已专门处理结构化生成开销。投机验证文献已说明合格草稿可减少串行步数。本次验证的增量主要是辨别实现路径，并排除不公平基线。[PagedAttention](https://arxiv.org/abs/2309.06180) · [SGLang](https://arxiv.org/abs/2312.07104) · [XGrammar](https://arxiv.org/abs/2411.15100) · [XGrammar-2](https://arxiv.org/abs/2601.04426) · [Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html)

KV 传输与调度已有 Mooncake 等系统研究。这里保留的狭义问题是 **完成事件到合法准入的可控部分，以及它是否落在真实任务关键路径**。相对普通批边界、现有异步调度和准入策略的增量尚待证实。[Mooncake](https://arxiv.org/abs/2407.00079) · [vLLM 发布记录](https://github.com/vllm-project/vllm/releases) · [SGLang 发布记录](https://github.com/sgl-project/sglang/releases)

## 7. 正确性、局限与立项判断

所有波次保留输出数量、摘要或明确的失败记录。容量、长提示碰撞和多进程 n-gram 干预的工作量与输出相符。旧版跨模式比较中，graph 与单进程 n-gram 为 189/189 个摘要相同，eager 为 225/261，异步小样本为 37/50。新版 HTTP 工具组也有少数匹配失败。结构化目标采用不同输出语言，比较冷热同一 schema 时单独核验；24-token 截断仅支持格式前缀与计数核验。重要差异均不应推广为任务质量不变时可获得的普适收益。[跨模式核验](tables/output_comparisons.csv) · [HTTP 核验](tables/http_comparisons.csv) · [干预逐组哈希检查](tables/mechanism_hashes.csv)

Linux perf_event_paranoid=4，主机未开放全系统 perf 调度跟踪，本轮 CPU 细分采用线程 schedstat、NVTX 和 API 关联。单卡 PCIe、两款模型、确定性有限输入，以及本机四核 HTTP 服务限制外推。CUDA Graph 单 kernel 的 NCU 重放出现 LaunchFailed 和 nan，失败指标按缺失处理。NVML/SM 汇总不能代表单个请求。设备或请求的正常同步依赖与真正可删除的损失仍需要单独反事实。低频未知长尾、线上 p99、生产 Agent 的请求恢复频率与成功任务 goodput 尚未建立。

**建议继续一项低成本验证，暂停其余复杂机制投入。** 将 KV 恢复完成、合法的批边界、首次消费和完整任务 TCT 在生产服务同一时钟下配对，再与最强已有软件策略比较。若准入间隔处于其他请求有效计算之内、正常调度已能消除，或没有成功任务的可复现改善，应停止该方向。当前数据支持继续测量，尚不足以投入新 CUDA kernel 或将此认定为独立的体系结构论文贡献。
