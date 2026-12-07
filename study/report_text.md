# H100 上的 LLM 推理工作量与硬件资源普查

本实验在真实 vLLM 推理上把三个量分别记账：模型需要完成的矩阵运算，GPU 实际执行的工作，以及改变实现后整个请求真正缩短的时间。测试对象包括 Llama-3.1-8B BF16、同一权重的在线 FP8 模式和 Granite MoE 1B。另用生产级 GPU 算子复测 DeepSeek-V3.2 稀疏索引的完整单层链。本文的“加速”一律为基线耗时除以对照耗时，大于 1 表示对照更快。

[独立 HTML](index.html) · [复现说明](REPRODUCE.md) · [原始数据](raw/) · [统计表](tables/) · [源文件](serve.py) · [SHA-256 清单](SHA256SUMS)

{{status}}

## 实测摘要

{{summary}}

## 实验和分母

| 实验 | 执行方式与干预 | 固定项和时间边界 |
|---|---|---|
| 端到端基线 | 单卡 vLLM 原生异步、连续组批和 CUDA Graph；多请求独立输入、同前缀输入、两轮代码 Agent | 同一模型和形状使用同一组输入 ID、贪心、固定输出数。计时从提交请求至最后一份输出。Agent 还包含模型输出驱动的真实 Python AST 搜索及第二轮生成 |
| 算子账本 | CUPTI 追踪真实请求的所有 stream，关联 worker 调用、CUDA 提交和设备活动；独立 NCU 获取选定 QKV、专家 GEMM、Attention 和整次 forward 计数 | CUPTI、NCU 与普通计时分进程；保留活动符号、关联 ID 和时间锚。NCU 的 kernel 计数来自 eager，整次 forward 的 application-range 使用原生执行模式 |
| MoE 路由与启动网格 | 抓取真实 token 排列、专家和有效行数；改变实际发射 CTA 数，或保持 M/K 和路由、改变 N 向 tile。使用固定快照另测知道真实行数的上限 | 权重、激活、top-k、分组和累加精度固定。局部计时和真实完整波次分开，检查各请求完整输出 ID |
| KV 复用 | 先改变提前预热，再保持命中量、输入与占用计算行数相同，用不同请求的 cache salt 改变物理页别名 | 在相同的真实数据上比较 TTFT、TPOT、完整波次、实际分配页以及完整 forward 的访存。构建初始缓存的时间单独处理 |
| DSA | 每个请求 64 个独立索引头、D=128、FP8 索引页、Top-2048；评分、精确选择、地址映射、Sparse MLA | 同一批不同 Query，改变物理页别名和 Q1/Q2 组织；冷、暖和跨层干扰状态分开。输入为固定种子激活，结果截止于单层输出 |
| 强基线复核 | 重算上轮真实 SGLang/vLLM decode replay 的独占时间；复核 n-gram 投机和原生 FlashAttention split 的成对结果 | 历史与本轮测量单独标记。同机固定提交支持复查，未把跨框架耗时差归因为单一机制 |

H100 PCIe，114 SM，80 GB 级显存，350 W 上限。Ryzen 9 9950X，驱动 570.124.06。Dense/MoE 使用既有 vLLM 0.34.0 与 torch 2.14.0 环境；历史 SGLang 对照来自独立的 1.0.0 环境。DSA 使用上轮固定的 DeepGEMM、FlashMLA 和 FlashInfer 兼容环境。三批指三个操作系统进程；每进程多次 replay 只用来估计该进程中位数。表内方括号为独立进程中位数的最小、最大值。独立波次的策略对比取形状第二轮，第一轮和 JIT 告警保留。B 是提交的请求数，实际每步的 token 行数以调度器记录为准。[本机环境和源码摘要](raw/environment.json) · [Phase 2 权重与环境](../phase2/raw/environment.json) · [DSA 参考数据来源](reference/dsa/source.json)

## 1　从完整请求到单个算子

普通计时使用 48 个输出 token；Agent 使用两轮各 16 个 token，中间按模型生成的文本搜索 Python 模块 AST 的真实函数名，并把工具返回输入第二轮。工具的合法零命中同样保留。这是可复现的代码检查工作流，不衡量开放式代码任务通过率。后面的时间归因使用另开的短追踪，不能直接与普通计时相减。

{{serv}}

![按完整波次与 Agent 时间归一化的设备工作](figures/time.png)

下表是短追踪 B8/1K 的完整波次。每个设备时间点只记一次：不同家族并发时单列为 overlap；无 kernel/copy/set 记录时记为“无观测活动”。表里挑出有解释价值的家族，含 overlap、copy、memset、未分类和 host 等待的完整分区在 CSV 中。每个符号还有调用次数和原始执行时间之和；该列允许重叠，不能与独占时间相加。[全时间分区](tables/time_partitions.csv) · [逐符号清单](tables/kernel_inventory.csv.gz) · [完整 Agent 账本](tables/agent_partitions.csv)

{{ex}}

{{phase_families}}

上表按实际 worker 提交划分 Prefill、混合步骤和 Decode。百分比的分母是可归属给该阶段的独占设备时间，完整波次、CPU 返回间隔以及跨阶段重叠另有账本。包含各阶段全部家族、每批毫秒数的表可用于重新选择分母。[逐阶段算子计时](tables/phase_family_trials.csv)

### 有效 FLOPs 和逻辑访问

按当前请求已经计算的位置 c 和本次安排的 q 个位置计算 q·c + q(q+1)/2 个有效因果对。QK 和 PV 合计每对 4×查询头数×头维个 FLOPs，FMA 计 2 个 FLOPs。一个线性投影为 2MNK，门控 MLP 的三个矩阵合计为 6×有效行数×隐藏维度×中间维度；MoE 再乘每 token 的真实 top-k。LM head 只对需要 logits 的行计数。softmax、激活、归一化、采样、寻址与控制流保留算子时间，不虚构等价 FLOPs。逐请求核对调度行数加缓存命中是否等于提示长度加输出长度减 1。[逐调用账本](tables/useful_work_by_call.csv.gz) · [逐请求守恒检查](tables/token_account.csv)

{{work}}

逐请求 KV 各读一次是该请求在一次 forward 中需要访问的 K/V 数据量；可以由缓存满足，同批共享或多个 query 行也可能改变事务数。实际 L1 返回、L2 请求和 HBM 读写由独立计数器报告。模型的权重按每个执行步中不同权重块计一次；MoE 的精确活跃专家数来自路由捕获。格式转换、页表和中间张量不混入模型权重字节。[各阶段逻辑工作量](tables/operator_work.csv)

## 2　Dense 投影和 FP8 的真实设备工作量

在真正的第一层 QKV 模块前后启停 NCU。记录两侧形状、权重 dtype 和该步实际请求行数。以整个模块中全部被捕获 kernel 的事务和 tensor ops 为分子；QKV 的 N=6144、K=4096。Prefill 在本组最多同时安排 4096 行，稳态 Decode 为 8 行。LSU 读扇区、TMA 返回字节和全 L2 读扇区的观测面各不相同。

{{qkv}}

![QKV 实际数学工作和访存层级](figures/qkv.png)

下表来自生产模式完整 forward 的 NCU application-range，范围从选定 worker 发射前，到本步设备工作同步完成。这里统计模型 forward，采样、网络返回和轮间 CPU 工具另计。Tensor ops 的数值依据硬件计数，线性/Attention 的 GFLOP 依据有效输入。整步可能包含 CUDA Core 运算、融合、tile 填充及不同精度的子算子，所以两栏不能直接相减成为“冗余 FLOPs”。L1 返回表示 crossbar 向 L1TEX 的读返回，L2 读为 32 B 扇区请求。[完整 forward 各独立进程](tables/whole_forward_trials.csv) · [选定核与资源配置](tables/counter_instances.csv)

{{full}}

在相同提示和生成数下切换 FP8 与 BF16 的普通计时如下。只有生成摘要一致的组合才支持等输出加速结论，跨精度差异也不能单独归给减少权重流量。启动时的权重量化时间排除在稳态计时之外。

{{quantcompare}}

FP8 的 `triton_red_fused…amax…scaled_mm` 执行输入缩放归约，可同时融合 norm 或 SiLU；其 GPU 时间按整个融合核记入 quantize/scale。名称中的 scaled_mm 是编译器保留的关联算子名，真正进行 FP8 GEMM 的 CUTLASS 核单独计入 Dense GEMM。缺少等价拆分时，不把整段融合时间归给单独的量化运算。

## 3　MoE：区分空 CTA、行填充与必须读取的专家权重

真实 Triton 源码用 `num_tokens_post_padded` 在加载专家权重前检查空行块。空 CTA 与仍在有效专家 tile 中的填充行分别统计。在 BF16 路径中，对每个投影统计实际专家 token 数直方图、有效 expert tile、N/K 向向上取整后的 dot 工作量；只要不同专家被至少一个 token 选中，其权重就是当前步的逻辑需求。“按每个行 tile 发起”是没有跨 tile 复用时的权重请求模型，物理层次由 NCU 单独核对。每一口径都可由排序后的真实路由重算。[路由逐层记录](tables/route_work.csv.gz) · [CTA 与源实现](moe.py)

{{moe}}

在固定输入快照上比较原生网格、无需读取设备标量的合法上界，以及预先获知实际 postpad 的 oracle。合法上界用专家总数、top-k 互异及每专家最多 B 行推导；同步读回 postpad 的代价未计入 oracle。两种网格都更新参数 EM，保持分组映射完整。循环中的热态与先冲刷 L2 的隔离测量分列；后者仅用于解释机制。输出缓冲先填 NaN，要求所有逻辑输出被覆盖，并与原生逐元素相同。

{{oracle}}

将静态合法网格和两种 N 向 tile 接回原生 Graph 测完整推理。cap 只减合法网格上界。tile32/tile128 只对不超过 32×top-k 个路由项的投影改变 N 分块，保留路由、权重和原生计算框架。性能报告中保留输出分歧和减速的单元。源码依据实际 GPU 执行路径选择参数；捕获到的 Python 启动次数包括 Graph 建图，不能作为实时 decode 中 kernel 的调用频率。

{{tile}}

![活跃专家的填充工作与完整波次效应](figures/experts.png)

固定每个 B 的选择程序，用前两批的几何平均速度比在完整输出匹配的候选与原生中选一个，再在第三批核验。单独报告真实 Agent 的成对速度比；这里的输入长度、并发和工具占比与 B8 算子基准不同。

{{hold}}

{{agent_ablate}}

## 4　Attention、物理页共享和 KV 搬运

### Decode 的有效点积、实际 Tensor 运算与成熟后端对照

{{attention_test}}

FlashInfer 的 CUDA Core 对照复用了 vLLM 的自动 split 策略。vLLM 用 `-1` 表示自动选择，所装 FlashInfer 在 CUDA Core 路径只接受 `None`，随后内部将其归一成 `-1`。最初的对照在这个参数校验处失败。重试仅转换该哨兵值，保留固定 split 的其他设置和请求语义。[适配代码](attention_control.py) · [失败记录](raw/attempts.csv)

所有 Attention 后端使用同一初始输入和生成长度。若某个位置的贪心输出不同，后续 Decode 的输入 token 也随之改变，Agent 的第二轮还可能收到不同的工具反馈。完整生成相同的数量和 Agent 输入、输出、工具三项同时相同的比例见上表。首轮 CUDA Core 的自动分片参数不兼容，修复后的 CUDA Core 计时发生在另外两臂之后，三臂实际执行顺序未完全平衡。

### 共享前缀与物理页

提前预热用同一逻辑前缀，按需臂保留框架原生缓存功能。vLLM 在同一批内也会复用前缀。以 Llama B8 的 2,816-token 共享前缀为例，按需臂实际命中 19,712 个，提前预热臂命中 22,528 个，两者仅差一份前缀。表中时间缩短包含少做的 Prefill；输出摘要不一致的组合单独标记。

{{prefix}}

第二组实验在计时前为每个请求准备相同长度的前缀。共享臂使用同一命名空间，私有臂为每个请求使用独立命名空间。两个臂提交逐 ID 相同的请求，并校验命中长度，在独立进程的第五个调度步读取真实页号。报告分配页总数的去重结果。它证明物理地址关系，具体读了多少字节仍由设备计数器给出。TPOT 速度比用首 token 之后的生成分母。盐、预热及页表记录均不需要改写推理内核。[物理页明细](tables/alias_pages.csv) · [等命中配对](tables/alias_pairs.csv)

{{alias}}

KV 写入和 metadata 算子的时间见第一节及逐符号清单。上轮已经分离主机卸载、字节匹配 H2D 和准入等待：1 GiB 原生恢复后的首个 Attention 可以等待约 31 ms，成熟的同轮加载预算可将其缩至约 0.46 ms。这段收益来自准入时机，无法当成少拷贝了 1 GiB 数据的证据。[上一轮物理拷贝记录](../phase2/tables/physical_copies.csv)

## 5　稀疏 Indexer 和投机验证

DSA 对照保持每请求的独立 query/head 权重和 Top-K：A 为独立物理页，B 为同物理前缀页的原生分页 Q1，C 先整理成连续布局再联合评分，D 在共享前缀上用原生分页 Q2、私有后缀分别评分。下表固定 FlashInfer 选择/地址映射，测完整单层链，并在相邻测试间运行另一路数据以模拟层间干扰。所有冷、暖、跨层和两种选择后端的结果均保存；语义验证包括参考评分、并列候选阈值、物理地址及抽样 MLA 输出。新测量使用不同种子复查先前结果；对真实 Agent 是否经常遇到这些共享形状仍缺生产分布。[单层链全部重复](tables/dsa_pairs.csv) · [阶段时间](tables/dsa_stages.csv) · [正确性](tables/dsa_correct.csv)

{{dsa}}

下表来自同机上一轮的独立硬件计数，比较已共享物理页的 Q1 与 Q2。TMA 返回和 HBM 读取分别给出，对缓存层级的判断需和同一组的实际时延共同解释。既有 DSA oracle 假设每个新 Query 的正确前缀分数免费提供，忽略构建和存储成本，只提供单层上限。[原始计数及固定提交](reference/dsa/source.json) · [理想分数上限](reference/dsa/tables/ceiling.csv)

{{dsa_hw}}

![Dense 等命中页面与 DSA 单层的不同分母](figures/reuse.png)

投机解码复用同机多进程 n-gram 对照。每波 4 个请求，逐请求核对输出；“验证步”采用原实验的引擎步计数。被拒绝的候选已引起额外验证工作，但不能把拒绝比例直接用作可消除 GPU 时间，第一次不匹配本身还提供纠错信息。回滚专属 HBM 字节数在这些数据中未知。[原始验证输出](../results/mpverify_ngram_0/verify.json) · [三批逐波配对](tables/spec_pairs.csv)

{{spec}}

### 辅助计算的出现频率与性能暴露

{{auxiliary}}

表内每行用同次追踪的调用次数、独占时间和完整波次时间。只作敏感性分析：若把该类独占时间全部移除、其余时间固定，速度比为 1/(1−时间占比)。融合可能改变访存、并发与依赖，该值不能代表实际融合加速。它也不能与其他上限直接相加。对工具调用前后两个阶段有同样的逐家族记录。[所有进程、阶段与上限](tables/auxiliary_trials.csv)

## 6　硬件内部、强基线与可优化上限

{{sampled_math}}

本表对同次 NCU 实验的输入形状与计数配对。Granite 每 token 路由到 8 个专家，前两个真实专家 kernel 对应第一层 gate/up 与 down。Attention 的有效量包括本层全部合法 QK/PV 点积，而计数只覆盖被选中的第一个主核，归约与其他核见完整 forward。源码几何预测和硬件使用同一 FMA=2 口径；表内比值只在已说明的计算范围内解释。[逐样本形状和核名](tables/selected_math_trials.csv)

{{sampled}}

warp 长记分牌、barrier、SM 活跃度与 tensor pipe 活跃度反映不同硬件事件。warp 等待可以被其他 warp 覆盖；在本轮未记录到单 CTA 全部指令级因果依赖的位置保留 Unknown。Phase 2 已在真实专家 CTA 上记录 SM ID 和起止；固定每个 CTA 的本体时间并允许无限 SM，B8 两个投影的理想重排上限仅为 4.75 / 4.30 µs。Llama B1/16K 强制 Attention 单 split 后 TPOT 从 10.40 升至 14.34 ms。减少归约或减少 CTA 本身都不足以推出整步加速。[逐 CTA 上限](../phase2/tables/cta.csv) · [原生分片消融](../phase2/REPORT.md)

{{prior}}

这份引擎对照使用 Phase 2 的相同 B8/1K Decode，按实际 GraphLaunch 关联每次 replay 中的节点，重算独占时间；分母只含 Replay 跨度。不同框架选择不同内核和数值路径，核名匹配不到的家族留空。新工作必须在现有分组、异步、图执行、融合与前缀机制之上比较。[重新解析的逐 Replay 原始比较](tables/prior_replays.csv.gz) · [已有工作与源码比较](README_sources.md)

## 7　结论与立项判断

{{decisions}}

三批样本足以检查重复性，尚不能估计线上 p95 或 p99。固定生成长度控制工作量，跨路由、精度或分块引起的数值差异通过输出摘要公开。单张 H100、短代码检查 Agent、有限形状、离线 DSA 层和仅一种投机方法限制了外推。未观测到的缓存污染、未分离的页表写流量、大模型真实 DSA 服务中的共享分布、回滚专属访存和生产端到端收益均保持未知。

{{coverage}}
