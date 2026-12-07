# GPU 体系结构选题可行性验证

本报告区分新采集、固定提交的同机历史测量、轨迹模拟与静态上界。立项针对现有软件之后仍能独立获益的硬件机制。文中显示的 P95 是样本分位数，完整表另列中位数、四分位距和取值范围。

| 优先级 | 决策 | 立项判断 |
|---|---|---|
| D | **EXPLORE** | 瓶颈份额确实迁移。继续研究动态量化、前后级数据传递与工作集驻留如何共同约束完整推理。当前证据不足以选定 RF-Bypass，原生 FP4 仍是关键缺口。 |
| C | **PASS**（通用状态缓存硬件） | 长轨迹的重复前向代价很大，真实 vLLM 与 SGLang 已显著降低它。联合准入在受限预算下逼近 KV 可用前缀上限。保留长回退尾延迟和恢复数值一致性这两个具体问题。 |
| B | **PASS**（专用保护机制） | 块尺度与全局尺度的错误敏感度成立。等校验位预算下已存在覆盖更广的块级检错；缺少物理故障分布、代价与纠错收益来支持独立硬件立项。 |

新测设备为单张 H100 PCIe 80 GB，驱动 570.124.06。首次开跑遇到外部计算进程，半小时后复查空闲才开始。权重摘要、软件版本、每次尝试和原生分析文件摘要均在交付中。[环境](raw/environment/environment.json) · [调度审计](logs/attempts.json) · [复现命令](REPRODUCE.md)

**观测范围。** GPU 守护器记录 53 次进程尝试，47 次成功。最初两份 Nsight Systems 原生报告已生成，但工具在捕获结束时终止被测进程；用保留进程的设置重采，两次均成功。SGLang 的三个先导进程在最长输入处触发长度检查，增加上下文余量后对三个策略都从头重跑。横向统计只纳入每臂完整的 75 次观测。另一失败项是安装版不支持该模型的 ReplaySSM。B 的 1,920／7,680 次先导注入属于最终样本的嵌套子集，另存原始文件，主表只计算最终 10,752 次。完整的引擎环境分别归档。[SGLang 环境](raw/environment_sg/environment.json) · [SGLang 压缩池运行日志](logs/c_sg_retry_int8_1796655293665061017.log.gz) · [先导注入](raw/b_pilot96/faults.csv) · [扩样注入](raw/b_pilot384/faults.csv)

## D · 低精度推理的瓶颈迁移

### 同一 H100、同一 Llama-3.1-8B 的 vLLM 对照

将同一份权重从 BF16 切换为 vLLM 在线 FP8，使用相同输入 ID、调度配置和贪心生成长度。固定提交中的普通计时、设备追踪和整步 Nsight Compute 分别采集。本次从 Git 对象重读数据，保留输入文件的 SHA-256。B8、每请求 1,024 输入和 128 输出 token 时，6 个波次的端到端中位数从 1,592.66 ms 降到 1,041.46 ms，约 **1.53×**。同批请求的 TTFT 中位数从 219.07 降到 141.39 ms，TPOT 从 10.71 降到 7.02 ms。精度会改变贪心输出，固定的是模型权重来源、工作量和输入。[逐波测量](raw/d_vllm_waves.csv) · [各形状中位数、P95 和波动](tables/d_vllm.csv) · [固定来源](raw/d_parent_sources.json)

另一次短波次追踪使用 12 个输出 token，按实际调度划分纯 Prefill、混合步和纯 Decode。下表是三个独立测量进程的中位数，分母为该阶段的设备活动时间。Attention 的 Softmax 在融合内核内部。算子符号将联合执行的工作归入一个类别。[全部算子与混合步](tables/d_phase.csv)

| 设备活动占比 | BF16 Prefill | FP8 Prefill | BF16 Decode | FP8 Decode |
|---|---:|---:|---:|---:|
| Dense GEMM | 86.99% | 77.28% | 82.84% | 67.47% |
| Attention | 3.73% | 5.96% | 10.57% | 17.32% |
| 量化、缩放及其融合核 | 无单列内核 | 13.24% | 无单列内核 | 9.04% |

![同卡 vLLM 不同阶段的设备时间构成](figures/d_phase.png)

精度降低后，GEMM 仍是最大的设备时间项，量化和 Attention 获得了更大的份额。实测整步前向里，B8 Decode 的 HBM 读取从 15.05 GB 降到 8.07 GB，而 Tensor 活跃比例只有 1.75% 和 2.30%。Prefill 的对应比例为 71.95% 和 57.02%。这些是整步回放计数，同一 forward 仍可执行多种精度的指令；平均利用率不能定位单个内核的根因。[整步原始计数](raw/d_forward.csv) · [分布表](tables/d_counters.csv)

**端到端收益上界。** 对 B8／1K、12 输出的 FP8 追踪，按墙钟区间只计一次。令 f 为归类到缩放的独占份额，再把全部重叠区间也乐观地计入可移除时间，固定其他时序下的上界为 1/(1−f)。仅缩放类约 **1.127×**，再纳入激活、Norm、embedding/RoPE/index 的整个内核约 **1.15×**。其中包含融合内核内有用的计算。这个上界限定了服务波次、可移除的内核集合与调度假设，不能直接用作某种硬件设计的预测。[逐次分母、独占时间与重叠](raw/d_bounds.csv)

Hopper 支持 BF16 与 FP8 Tensor Core。本机显示适配器为 Intel UHD 750，交接账户仅提供一张 H100 PCIe。本研究没有原生 FP4 GPU 测量。Blackwell 的 NVFP4 或 MXFP4 需要相应的 block-scaled MMA；Hopper 上从 4 位权重转成 FP8／BF16 的路径属于另一种实现。[H100 规格](https://resources.nvidia.com/en-us-gpu/h100-datasheet-24306) · [CUTLASS 原生格式](https://docs.nvidia.com/cutlass/4.8.0/media/docs/cpp/blackwell_functionality.html) · [TensorBridge](https://doi.org/10.1145/3828523.3857032)

### 同卡算子链与因果检验

**新的 Qwen2.5-0.5B 对照。** 真实第 0 层权重，隐藏维度 896、中间维度 4,864，固定随机 BF16 激活。按 Decode B1／B16、单请求 Prefill 128／512 构建 RMSNorm → 门控／上投影 GEMM → SwiGLU → 下投影 GEMM。FP8 为按行 E4M3 激活与权重，输出 BF16。H100 上实发矩阵指令在 M=1 和 512 下均经 Nsight Compute 的非零动态指令数确认。BF16 分别为 `HGMMA.64x8x16.F32.BF16`、`HGMMA.64x176x16.F32.BF16`；FP8 分别为 `QGMMA.64x16x32.F32.E4M3.E4M3`、`QGMMA.64x128x32.F32.E4M3.E4M3`。Nsight Systems 独立记录内核符号。微基准每形状预热，图内顺序保持，按轮打乱候选顺序，MLP 和驻留实验各有 3 个独立进程。[SASS 及实发数](tables/sass.csv) · [原始 SASS](raw/d_ncu_fp8_512/sass.txt.gz) · [时间线符号](raw/d_nsys_fp8/symbols.csv) · [算子正确性](raw/d_chain/checks.csv)

| MLP 链时间，中位数 µs，括号内 P95 | Decode B1 | Decode B16 | Prefill 128 | Prefill 512 |
|---|---:|---:|---:|---:|
| BF16，融合 RMSNorm 与 SwiGLU 各自的点算 | 19.58 (19.93) | 20.04 (20.26) | 25.23 (25.46) | 47.42 (47.70) |
| FP8，Norm、SwiGLU 与其后的量化分开 | 23.85 (24.24) | 24.45 (24.71) | 32.56 (32.79) | 53.99 (54.24) |
| FP8，vLLM Norm+Quant 及单核 SwiGLU+Quant | 19.95 (20.18) | 20.34 (20.60) | 28.54 (28.77) | 52.65 (52.89) |
| FP8，预存以上两处融合核的真实输出 | 13.79 (13.96) | 13.53 (13.77) | 19.49 (19.76) | 33.08 (33.81) |

![四个真实模型形状的 MLP 计时](figures/d_chain.png)

这是重复使用同一层权重的工作集。双融合之后，四个形状的 FP8 链仍未快于 BF16。在 M=512 时只融合 Norm 的结果为 57.82 µs，比两处分开更慢。预存结果的对照保留两次 GEMM，且输出一致，但消除了归一化、激活和量化的整段工作，给出的是**该链理想回放的 1.59×**，不能用作整模型预测。独立 BF16 GQA 对照中，Prefill 512 的显式 QK、Softmax、PV 为 65.37 µs，Flash Attention 为 15.80 µs；同一形状的未融合 RoPE 为 32.23 µs，vLLM Rotary 路径含输入复制为 8.70 µs。融合已经消除了相当一部分原本可见的开销。[全部 MLP 结果](tables/mlp.csv) · [注意力与 RoPE](tables/attention.csv)

**两项因果检验定位了不同机制。**

1. 保持输入、权重值、计算量和内核相同，比较反复读一份权重与循环访问八份物理副本。FP8 B1 每个 GEMM 的中位数从 9.07 增至 11.43 µs，BF16 从 6.59 增至 12.34 µs。保留自然缓存状态的 NCU application replay 显示，FP8 B1 对应的 DRAM 读取从 **512 B 增至 8,733,184 B**，L2 请求字节从 11.06 增至 15.51 MB。小批量 GEMM 对权重驻留敏感。换成真实多层流水后，较小的 FP8 权重还可节省 HBM 流量。[三进程驻留实验](tables/residency_process.csv) · [同核计数](tables/ncu.csv)
2. 只把 SwiGLU 量化所需的逐行最大值换为预存真值，保留激活计算、FP8 输出与尺度写出，逐字节验证输出。M=512 时动态发现从 8.82 降至 8.31 µs，约 **1.06×**；B1 从 3.83 变为 4.03 µs。动态版本每线程 48 个寄存器，预存版本 32 个；barrier stall/issue 从 2.02 降至 0，long scoreboard/issue 仍从 3.97 变为 4.23。已知尺度路径多读一个标量，属于条件模型。归约和依赖确实存在，但消去归约的实测收益远小于跳过整段算子。M=512 的 FP8 GEMM 受共享存储和寄存器配置约束，理论各限 1 CTA/SM；实际 warp occupancy 13.47%。这些计数无法单独证明寄存器文件读写端口成为主因。[逐次对照](raw/d_reduction/reduction.csv) · [字节一致性](raw/d_reduction/checks.csv) · [资源与 stall](tables/ncu.csv)

**完整 Qwen 服务。** vLLM 0.34.0 在每臂三个独立进程、每形状各 12 轮上运行 32 个输出 token。三轮改变进程顺序。B8／1K 的完整波次中位数（P95）为 BF16 **75.66 (77.74) ms**、默认 FP8 **66.46 (67.52) ms**；FP8 强制开启 Norm／Act 两个融合 pass 为 **73.58 (75.00) ms**，显式关闭为 **63.31 (67.55) ms**。默认配置也报告两个标志关闭，显式关闭与默认的差额反映进程间波动。这里只能评价整个编译配置，不能把所有差额归功于某一个 pass 命中。值得探索的是能在真实工作集上避免重复的中间结果读写、兼顾尺度就绪时机的数据传递机制。任何方案都应先优于强融合软件，再在支持 FP4 的同机证明收益串联到端到端。[整模型数据](tables/d_engine.csv) · [独立进程](tables/d_engine_process.csv)

FlashAttention-3 已在 Hopper 上重叠矩阵乘、Softmax 和搬运。vLLM 的编译 passes 已覆盖 RMSNorm + Quant、部分 SwiGLU + Quant，以及满足模型结构要求的 QK Norm + RoPE。NVIDIA Transformer Engine 也明确分别测量含量化和预量化的 GEMM。因此，仅报告量化占比增加，或把两个现有点算子合并，不能建立新硬件机制的独立贡献。[FlashAttention-3](https://arxiv.org/abs/2407.08608) · [vLLM 融合实现](https://github.com/vllm-project/vllm/blob/main/docs/design/fusions.md) · [Transformer Engine GEMM profiling](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.19/examples/gemm_profiling/gemm_profiling.html)

## C · Gated DeltaNet 状态复用

### 混合模型状态和输出正确性

对固定版本 Qwen3.5-0.8B 的真实权重做 CPU FP32 前向，在第 29、64、95 个 token 处保存完整缓存，每个位置各接两个不同的 16-token 分支，并与从头前向逐位置对照。完整恢复后的 **96/96** 个贪心 Top-1 一致，六组 logits 相对 L2 最大为 **7.96×10⁻⁷**。在保持形状、位置和其余状态相同的情况下，单独清零卷积历史、循环矩阵、Attention KV，Top-1 一致数分别降为 **85/96、55/96、20/96**。逐层状态差异及保存字节均有记录。CPU 参考实现的状态槽包含对齐或当前 token，实际分配与轨迹模型中计费的最小历史长度有区别。[真实模型逐分支核验](raw/c_correct/hybrid.csv)

### H100 上的状态传输与真实引擎

**实际 H100 复用成本。** 以同一 Qwen3.5 状态维度调用 vLLM 自带的 FLA chunk／recurrent 算子，再实现仅在重放结束时写一次状态的对照。重建 1,024-token 序列后半段，chunk 的 85.66 µs 整段基线降至 54.53 µs；逐 token 重放加恢复需 1,225.52 µs，合并末次写回仍需 625.38 µs。重放短短 8 个 token 时，末次写回需 12.45 µs，短于同条件的 chunk 24.13 µs。切分、状态与输出都与从头的 chunk 比较，1024-token 的逐步算法最终状态相对 L2 为 0.00284。直接跳过因果卷积或注意力 KV 会破坏前述完整模型校验。[GDN 算子时间](tables/gdn.csv) · [GPU 数值核验](raw/c_device/checks.csv)

全模型最小循环／卷积快照在本卡显存内保存和恢复为 16.49／15.52 µs，页锁定主机内存 D2H／H2D 为 397.59／342.79 µs。8 份轮换的设备复制平均 24.41 µs/份，重复同一地址为 13.93 µs/份。一次独立 NCU 冷复制实际测到 HBM 读 19.54 MB、写 2.93 MB、L2 总请求 60.00 MB；写回可以超出内核计数窗口。该计数覆盖复制微基准，不能换算成整服务的 HBM 总量。[复制时间与字节](raw/c_device/copies.csv) · [硬件计数](tables/ncu.csv)

**真实模型、真实请求形状。** 取 Weka 前三个会话各前五次主请求，原样保留 15,818–97,550 的长度和 64-token 块共享关系，用确定性 token ID 代替不可见的原文。每引擎各预热三次，再重置缓存、重放五轮；每次输出一个 token。每臂有 15 个冷启动观测和 60 个后续调用观测。下表只比较后续调用。两个引擎均关闭 CUDA Graph，并各自使用同引擎无缓存作为对照；后续请求种类不同，因此汇总 P95 同时含工作负载差异。[逐请求重放](raw/c_agent_aligned/agent.csv) · [逐会话分位数](tables/agent_engine_session.csv)

| 实际引擎 | 后续调用中位 ms | P95 ms | 缓存命中 token 中位数 |
|---|---:|---:|---:|
| vLLM 从头计算 | 166.12 | 1,055.77 | 0 |
| vLLM aligned，576-token 块 | 22.25 | 296.12 | 21,888 |
| SGLang 从头计算 | 175.14 | 1,118.05 | 0 |
| SGLang Unified Radix Cache | 20.57 | 316.36 | 21,952 |
| SGLang Unified，INT8 检查点 | 20.90 | 314.37 | 21,952 |

![同模型、同输入的真实引擎后续请求延迟](figures/c_engine.png)

vLLM 与 SGLang 的正常缓存分别把后续调用的中位延迟缩短约 **7.47×、8.51×**。SGLang 日志确认实际选择含 FULL 和 MAMBA 组件的 UnifiedRadixCache。INT8 模式还另分配 2,354 个检查点槽，日志报告 12.13 GB，含量化值、尺度和卷积状态。这份空间来自静态内存比例的预留区；默认与 INT8 两臂不构成等总字节的容量对照。短请求的结果不同：在受控的 2,048-token 追加场景中，vLLM 命中 1,728 token，连续生成 8 个 token 的中位延迟却从 41.84 变为 43.19 ms。受控测试的 216 对输出摘要全部一致；长轨迹另有复现的 Top-1 差异。安装版本显式拒绝在此 Qwen 架构上启用 ReplaySSM，故公开失败记录，并用真实 SGLang 强基线及独立的输入重放算子检验假设。[短请求全结果](tables/c_engine.csv) · [长请求输出配对](tables/agent_pairs.csv) · [进程审计](logs/attempts.json)

**缓存容量与输出差异。** 在同一 SGLang Unified 实现中，将 Mamba 缓存上限设为 16／64 槽，后续请求仍命中中位 21,952 token，延迟分别为 22.56／23.32 ms，P95 为 314.71／315.52 ms。三个顺序会话不足以让大槽池表现出明显优势。与各自无缓存基线比较，vLLM aligned、SGLang Unified 均有 70/75 个首 token 一致；五次差异均为同一请求的五轮重放。SGLang INT8 检查点在这 75 次上均一致，该结果不支持将 INT8 推广为更准确。[逐请求输出与耗时](tables/agent_pairs.csv)

对该 20,617-token 请求做同一活跃 vLLM 引擎内的四轮冷／热交叉验证，热路径命中 16,128 token。Prefill chunk 4,096 时冷、热均选 token 271，前两名 logprob 差为 0.0625；chunk 2,048 时热路径前两名打平并选 token 220。原始无缓存引擎也选 220。切换执行分块足以在该边界案例改变排序，当前证据不能把差异唯一归因于状态恢复错误。这些 token 来自按轨迹结构合成的内容。[4,096 分块 logits](raw/c_num_4096/numerics.csv) · [2,048 分块 logits](raw/c_num_2048/numerics.csv)

### 真实 Agent 轨迹的缓存模拟

取 Weka 文件前 16 MiB 内所有完整会话，按文件顺序纳入 14 条会话、1,817 次主请求。子 Agent 单独嵌套的时间线未纳入。已知共享边界以原始 64-token 块 ID 和其全部祖先确定。输入长度 15,161–203,526，中位数 111,864。数据来自 Claude Code；实验将其访问序列应用到 Qwen 状态维度。另构造 16 种受控树，改变上下文 1,024／8,192、分支 2／8、在 25%／75% 处分叉、回退 64／512 token，并加入追加对话。所有请求保留在压缩 CSV 中。[数据与署名](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-042026) · [逐会话统计](tables/c_trace_sessions.csv) · [逐请求记录](raw/c_trace.csv.gz)

Qwen3.5-0.8B 包含 18 层 GDN 和 6 层完整 Attention。每层 GDN 的 FP32 循环矩阵为 16×128×128，一份全模型循环矩阵为 18 MiB。另按每层 3 个前序位置、6,144 个 BF16 值保存算因果卷积所需的历史，共 0.633 MiB；实际引擎可能为对齐分配更多槽。完整 Attention 的 BF16 KV 每 token 共 12,288 字节。模拟按此最小载荷计费。重放块保存每层的 K、V、衰减、β 及边界卷积尾部；Q 仅用于读出。模拟未扣除模型权重和运行工作区，预算只覆盖两次请求之间保留的状态。[固定模型配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json) · [策略代码](c_trace.py)

分母为历史上确实出现过的共享 token。先用历史 KV 常驻条件隔离状态策略，再把 KV 和辅助缓存共同限额。下表固定辅助缓存为 8 份完整状态的字节预算；固定间隔为 512 token。联合准入只保存下次仍有对应 KV 的位置，并释放已失效的辅助条目。每次请求都先查既有状态，随后才更新缓存。分叉预知基线单独给出，它可预见未来树，在线端点策略只能利用当前和过去的请求。[预算扫描](tables/c_budget.csv) · [原始预算扫描](raw/c_budget.csv.gz)

| 可复用 token 的实际覆盖 | 512 MiB | 2 GiB | 8 GiB |
|---|---:|---:|---:|
| KV 自身允许的最高覆盖 | 29.02% | 99.78% | 100.00% |
| 在线端点／已发现分叉，联合准入 | 28.90% | 98.70% | 98.81% |
| 固定间隔检查点，联合准入 | 28.25% | 98.86% | 98.93% |
| 检查点与投影输入重放，联合准入 | 28.43% | 99.01% | 99.08% |

![真实会话在不同总预算下能恢复的共享前缀](figures/c_budget.png)

**预算改变了问题所在。** 在 512 MiB 下，把 KV 和检查点分别做准入，固定间隔策略只覆盖 0.54%；联合准入把它提到 28.25%。在线端点策略已恢复该预算下 KV 可提供前缀的 **99.59%**，单独扩大循环状态的命中率几乎没有余量。在 8 GiB 下，在线端点、固定间隔和输入重放都超过 98.8%。在历史 KV 常驻的隔离实验中，在线端点累计写入约 36 GiB 辅助状态，固定间隔约 360 GiB，重放约 1,702 GiB。后两种方法虽然具备相近的复用率，却付出了不同的写入成本。这些都是模拟的逻辑字节，HBM 实际传输取决于 L2、写回和分配策略。[各策略与间隔的完整结果](tables/c_trace.csv)

在 2 GiB、8 份辅助状态的固定条件下，最好的联合重放策略覆盖 99.01%，同一 KV 保留策略给出的最高覆盖为 99.78%。即使把剩余的循环状态恢复完全理想化，增加的共享 token 覆盖至多 **0.77 个百分点**。这衡量可恢复的工作量，移除这部分工作的墙钟收益仍取决于请求位置和排队。深分叉、远距离回退与小预算的组合更易重算；在所测 512 MiB 配置上，限制首先来自仍驻留的 KV。该问题更适合联合管理或精度一致性研究，尚不支持通用新硬件。

**已有软件与创新空间。** Marconi 对分叉位置及算力／字节收益做选择性准入。SGLang Unified Radix Cache 已把 KV 连续前缀与 Mamba 快照放进一棵树。ReplaySSM 已实现短输入缓冲、输出计算与状态写回的分离；本文的投影输入模拟不包含其完整解码优化。HiState 和 PrefixChain 还分别研究了分层迁移与紧凑检查点。题目若只主张分叉保存或定期重放，已有直接强基线。检验新方案应关注尾部回退、真实 HBM／主机传输成本和强软件后的端到端剩余时间。[Marconi](https://proceedings.mlsys.org/paper_files/paper/2025/hash/7c180af017258d239bac6248d1eb26ac-Abstract-Conference.html) · [Unified Radix Cache](https://www.sglang.io/blog/unified-radix-cache) · [ReplaySSM](https://arxiv.org/abs/2610.13778) · [HiState](https://arxiv.org/abs/2610.41508) · [PrefixChain](https://arxiv.org/abs/2611.40264)

## B · FP4 共享 scale 的错误传播

采用 Qwen2.5-0.5B 固定权重，采集最后一层 MLP down projection 的真实输入，在 12 个 WikiText-2 测试段落各取 4 个有上下文的预测位置。对 896×4,864 权重和 48×4,864 的激活矩阵执行格式量化、反量化、FP32 GEMM，再通过原模型残差、最终 RMSNorm 和词表投影评估下一词预测。BF16 来源权重以 FP32 计算，其余层保持原模型。MXFP4 用每 32 个 E2M1 值一个 E8M0 指数；NVFP4 用每 16 值一个非负 E4M3 块尺度及每张量一个 FP32 全局尺度。实验记录舍入、饱和与保留 NaN 码。NV 块尺度的填充高位不参与抽样。[OCP MX 规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) · [NVIDIA NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) · [PTX 格式](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) · [数据集](https://huggingface.co/datasets/Salesforce/wikitext)

每个“格式 × 权重或激活 × 字段 × 1／2 个不同位”条件做 384 次，共 **10,752 次**。相同种子在各字段上配对文档、行与块；数据位在块内均匀抽样，尺度按字段抽样。激活块故障污染一个评估位置，权重故障作用于同段的四个位置。严重阈值定义为该四位置投影输出相对 L2 ≥0.1 或任一位置最终 logits 非有限。另报 KL、Top-1 变化、准确率变化、非有限数、三倍干净投影 RMS 的异常元素比例及受影响值数。直接重构故障矩阵并执行 GEMM 的交叉检查覆盖 40 个样本。48 个位置的干净下一词准确率分别为 FP32 算术 47.92%、MX 50.00%、NV 45.83%；该样本量仅适合配对敏感度比较。[基线与数值核验](raw/b_baseline.json) · [全部注入位置与输出](raw/b_faults.csv) · [分布与 Wilson 区间](tables/b_fault.csv)

| 单比特注入字段 | MX 权重严重次数 | MX 激活 | NV 权重 | NV 激活 |
|---|---:|---:|---:|---:|
| E2M1 数据位 | 0/384 | 1/384 | 0/384 | 1/384 |
| 块 scale 指数位 | 35/384 | 75/384 | 9/384 | 25/384 |
| 块 scale 尾数位 | 无此字段 | 无此字段 | 0/384 | 0/384 |
| 张量 FP32 scale 指数位 | 无此字段 | 无此字段 | 384/384 | 384/384 |
| 张量 FP32 scale 尾数位 | 无此字段 | 无此字段 | 34/384 | 38/384 |

![随机单比特试验达到严重误差阈值的比例](figures/b_fault.png)

**错误传播有明确的块相关性。** 单个权重数据位翻转改变值数的中位数为 1；MX 权重块指数翻转为 29，NV 为 15。固定块中未量化成零的值共享同一乘数，单个权重块扰动落在一个输出通道，单个激活块经 GEMM 可扩散至多个输出通道。NV 权重块指数故障的 9 次严重结果对应 36 个非有限 token，NV 权重块尾数单翻没有达到该阈值。双翻完整计数保留在表中，错误并不随位数单调增加。每个张量只有一个全局 scale，按字段等概率注入会显著放大它在全存储随机错误中的权重。

**等冗余保护。** 每块增加 1 个校验位，分别对块 scale 和全块计算奇偶校验。单比特时，两者都检出所有块 scale 错误；全块奇偶还检出所有数据位错误。同一块内两位翻转均为偶数时，两者对本文的同字段注入均漏检。每张量的全局 scale 位于块外，需要单独计入保护预算。这里测的是检错覆盖，未计校验门延迟、访存能耗与修复代价。严重度差异成立，但当前证据不足以支持比等冗余全块检错更有效的专用硬件。结论限定在抽样的模型层与数值故障模型内。真实故障率、GPU ECC 覆盖与物理码字布局均未测量。已有工作也研究了量化尺度与数据位敏感度，单纯展示尺度更敏感的创新空间有限。[分层结果](tables/b_fault.csv) · [相关量化故障研究](https://arxiv.org/abs/2611.31129)
