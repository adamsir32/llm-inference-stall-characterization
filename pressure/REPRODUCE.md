# Phase 2 复现方法

历史工作流、模型模板、Agent 环境和 CUDA 工具链沿用固定提交 `6c06d1b4c35b18f77509528a91233b362cfd02f5`。服务只绑定回环地址。各次服务独立重启，一个波次的所有客户端共享同一模型实例。运行顺序、形状、重复编号和实际参数见每次原始归档中的 `config.json` 或 `command.json`。[历史环境和输入](../lifecycle/REPRODUCE.md)

## 建立专用目录

在 H100 上新建实验目录。将本目录的 `src/` 和 `upstream/` 放入其中，保留同级历史目录和已安装的 vLLM。基准默认从同级 `inference_stalls_v1/local/vlatest` 读取模型服务环境，通过 `PHASE1` 可覆盖路径。设置 `LLAMA`、`AGENT_SOURCE`、`AGENT_PY`、`CHAT_TEMPLATE` 可指定本地权重、工作流及模板。工作流语料是有 66,573 个文档的冻结 HotpotQA SQLite 库，校验值见历史仓库。外部代码审阅 Agent 只读取装机 vLLM 的 Python 文件，运行 AST 分析和语法编译。

```bash
mkdir -p private/bin raw
export HISTORY="$(cd ../agent_kv_lifecycle_20261208 && pwd)"
nvidia-smi
python3 -m compileall -q src
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_90 src/arbitration.cu \
  -L/usr/local/cuda/lib64/stubs -lcuda -o private/bin/arb
```

实时门禁枚举 GPU 计算 PID 并验证父进程。发现其他使用者时，启动器暂停自己的 GPU 负载，每 1800 秒复查。每次尝试都创建新目录，保留失败和未完成的波次。编译、数据分析与模型执行采用不同进程。

## 装机源码及独立消融

本机服务轮子为 vLLM 0.34.0，内嵌版本记录为 `g62d4bc3c7`。核对的上游源码提交为 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。四个 PR 的当日状态、base、head 和变动文件均保存在 `upstream/pulls.json`。若在另一日复现，保留该文件的固定修订。脚本 `upstream.py` 可以重新获取当日状态，`merge_inputs.py` 按所保存的 SHA 下载三方合并输入。[固定 vLLM 源码](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)

```bash
python3 src/merge_inputs.py
python3 src/patches.py
python3 src/merge_patches.py
python3 src/ports.py
```

`private/installed-snapshot` 只收录这四个 PR 涉及的装机源码。每个 PR 有单独 Git worktree、私有导入路径和运行条件。每个 `raw/runtime-*.patch` 都相对于同一个装机快照。PR #69923 在单卡 Llama 路径启用与批元数据有关的两个文件。PR #66511 仅移植单卡、直接布局的测量与选择路径。PR #70741 有一处导入冲突，采用包含 `Callable` 与 `field` 的版本。启动失败和数值不一致仍进入失败或不匹配分母。[兼容性记录](raw/ports.json)

## 测量

```bash
python3 src/fleet.py core
python3 src/suite.py hardware
python3 src/suite.py source
python3 src/suite.py controls
python3 src/suite.py ablations
```

也可在上述实验根目录运行 `python3 src/campaign_queue.py` 顺序执行同一清单。各次程序按完成标记恢复，已有尝试和失败日志保留。重复编号相同的早期对照会被后续分组复用。执行 `python3 src/campaign_coverage.py` 可查看各波次是否取得起止计数器。

- `fleet.py core` 测量 16–128 个历史 Agent。目标上下文的参考材料来自真实文档，添加材料是人为施加的压力。每次实际请求从前次模型或工具结果出发；前缀按会话与目标长度缓存。启动波形只约束第一个请求。代理保存发送内容和输出的 SHA-256、流时间戳及 usage。无流输出的原生客户端只提供请求完成时间。
- `suite.py source` 运行源码导航 Agent。模型选择工具，读取真实模块或符号定义，并在语法检查后输出答案。这一组没有长度填充。按实际 token 分布解释负载，另保留 128 路原始历史工作流。源码任务的严格成功条件是最终回答只包含正确参数名。
- `hardware` 在独立进程中校验长短传输、CUDA Graph、按组恢复真实模型层 KV 以及受控写回。传给 CUDA 的地址与长度条目、单次 API 条目数和最大在途组数独立设置。Pareto 表以短请求实际调用时刻计时。`issuer_pairs.csv` 另从预定到达时刻计时，纳入发起前的等待。主机在记录零点 CUDA Event 前后取时间戳，完成时刻据此给出两个界限。该界限只覆盖起点对齐误差。Graph 在计时前实例化，各接口的提交计数单独记录。
- `foreground.py` 从同一 vLLM CUDA 上下文在独立流发起可控后台搬运，前台使用真实采样和 token 回传。页锁定缓冲区与模型 KV 分开分配。该对照能隔离注入方向、粒度和深度。真实 Agent 的原生 KV 写回另用连接器计数。CUPTI 单独采集；抓取初始、结束或校验所需的设备同步只归入诊断条件。命名输出张量只通过字节数一致的唯一关联计入 API 至设备分解。
- `admissions.py` 使用相同 token 序列、目标输出长度和预热顺序；恢复臂仅清 GPU 前缀。长、短恢复的延迟相位依赖当前前台请求的进度。拆批臂在恢复方已到达的时刻单列其等待。报告检查两个恢复方及全部在线请求的输出摘要。
- 操作系统、计数器与实际框架参数分别记录。工具代码统计主机搬移的有效字节；内存控制器带宽需要独立 PMU 证据。软件传输片段和硬件 DMA 描述符无法直接互换。GPU 上真实双向重叠取 CUPTI 设备区间交集。
- `profile_methods.py` 在独立观测窗口编译 `profile_arbitration.cu`，复用普通测量的同一段搬运代码。既使用系统 Nsight Systems，也使用历史目录中 CUDA 13 的 CUPTI 收集器。逐方向的原始字节数必须与试验相符，才报告搬运活动间隙。每个批量 API 可能对应一条或多条可见活动。
- 默认服务使用异步调度、前缀缓存和 CUDA Graph。配置为 4,096-token 分块预填充、128 个最大序列、16-token KV 页。48 GiB 是本研究的常规大池，24 GiB 和 12 GiB 为限容。调控实验各自指定 CPU 预算。与精确模型终止行为一起记录真实生成长度。
- 初始 `fleet.py core` 的历史 Agent 使用 aiohttp 代理的 100 连接默认值。后续历史 Agent 使用 512 连接，`relay100` 显式保留早期设置形成对照。源码导航 Agent 直接访问模型回环端口。名义并发未直接转换为引擎排队数或 GPU 请求维度。
- N 为 −1 的源码任务采用自由文本输出，N 为 −4 时工具名和最终参数名使用结构化选择，最终候选包含文件中所有形参。普通正确率、单行格式归一和仅首行正确分别报告。N 为 −2、−3 表示受控前台搬运和恢复方加入，无自然上下文长度含义。
- 使用同一 base 模型及原模板以保留历史可比性。任务答错、异常退出、取消、长上下文超时和无显著收益均保存。原始尝试保留在服务器 `raw/<条件>/<时间戳>/`。独立报告的流程结束码和任务语义成功率有各自分母。
- 自动 KV 池第三个正常进程的 64×16K 波次中，Mini-SWE 会话 18、21 收到 HTTP 500。代理记录到这两次请求在上游返回响应头前断开，等候分别为 2 ms 和 429 ms，底层断开原因未知。该进程的 32×32K 已完成。串行队列使用相同种子、模型长度和原有超时重测余下两波，启动前分别清空 GPU 与外部缓存。原失败工况保留。
- 严格软件对照在 `protocol_pairs.csv` 中逐对核验。自动 GPU 池和原生写回门槛 2 采用 `service48` 作参照，均按 32×32K、64×16K、64 路源码任务的次序运行，最大长度为 73,728。`service48repair` 匹配补测进程的两波次和 0.75 秒空闲连接复用时限。单波 64×16K 的门槛 3、门槛 2 对照 `readnative`；门槛 2 加 #70741 默认限额对照 `hot2solo`，两者均使用门槛 2。统计脚本保留指定干预外的 CLI 参数并比对摘要，检查代理和前序波次，然后匹配会话完整输入输出。每组均保留整波成功数和流量。
- `blockmajor` 通过框架原生环境变量选定 BLHNC，分别运行高并发工作流和固定前台的长短恢复。服务启动时记录真实工作器收到的每个 KV 区域的 shape、stride、元素与页字节，不写内存地址。独立 `blockverify` 诊断进程采样核对 H2D 前后内容，校验可能同步设备，计时不进入正常性能对照。`canonical` 与 `mpdirect` 共用 mp 执行器，以 CPU 页格式为变量。逐进程实际 GPU 维序与 Attention 后端直接取自原始服务启动日志。
- 早期 GPU-only 与原生 CPU Offload 的启动日志分别显示 LBNHC 和 LBHNC。`gpumatched` 关闭 CPU KV 搬运并要求实际使用 LBHNC，覆盖三波混合工况和两波结构化源码工况，在相同 GPU 容量及波序下匹配对照。GPU-only 的 CPU KV 字节由关闭连接器和对应计数共同核实；采样结果等独立 CUDA 搬运仍可能发生。
- Oracle-3 的重算校准使用同一 GPU-only 服务，先清空 GPU 前缀缓存，再用相同 token 输入请求两次，各生成一个 token。输入由待测的完整页和一个尾 token 组成。每种长度重复三次。LBHNC 校准在结构化源码服务完成两波任务并记录结束计数后执行，保存为进程目录的 `recompute.jsonl`。引擎观测进程排除在重算耗时校准之外。
- 校准的 `prefix_stats` 保存冷请求前、冷请求后、热请求后的本地 GPU 前缀计数。长度为 L 时，两次查询必须各增加 L+1 token，冷命中为 0，热命中为 L。每个用于估算的非零长度都有同布局、同输出、命中通过的三个独立种子。`calibration-source.py` 保存校准函数所在模块的实测版本，逐次记录 SHA-256。早期没有这些计数的校准保留原始计时。
- 原生 48 GiB 池的第四个引擎观测进程也在 32×32K 结束后的 64×16K 波次遇到同类断开。三次均发生于 Mini-SWE，原始尝试保留。两组补测从失败前的配置恢复最大模型长度，仅将代理到模型服务的空闲连接复用时限缩至 0.75 秒，避免长时间空闲连接进入下一波。该时限影响连接复用，补测另记来源；性能对比须考虑其影响。
- 在 12 GiB GPU / 4 GiB CPU 的原生正常测量中，第一个进程完成了 32×16K 波次，随后 64×8K 波次的 Mini-SWE 会话 2 收到 HTTP 500。代理记录上游断开，8 个请求的准入对照尚未启动。串行队列在消融组开始和结束时查找此类失败，仅对客户端记录 500 且代理记录上游断开的原始尝试补测，保留其已完成波次。补测沿用原种子、引擎参数和上述 0.75 秒代理配置，在运行配置中记录原尝试编号。缺少前序波次或代理设置不同的比较须在解释时说明。
- `readnative`、`read420` 和 `ttlhigh` 在 64×16K 历史工作流使用相同模型、服务长度、512 连接代理、冷启动状态及任务编号。第一组保留工作流原来的 HTTP 超时，第二组将模型回环 HTTP 的同步及异步读取超时统一为 420 秒。读取超时只约束一次等待数据的间隔。第三组保留原超时，在请求释放后给有效 GPU 前缀页 250 ms 的有界保留期，最多占池的八分之一，低于五分之一空闲水位时提前归还。每个种子轮换三种独立服务的启动顺序。分别核对最终用量覆盖率、任务通过、整波流量和实际保留页次数。
- 上述三组的引擎观测区分直接归还和调度步骤完成后归还。延迟路径保留原生顺序及等待条件，只在框架实际归还页面时记录引用数并按设置添加软保留。写时复制的临时引用不参与请求保留。`python pressure/src/check_deferred_returns.py` 在 CPU 上核对步骤未完成、部分步骤完成、倒序归还、写时复制和低水位回收。诊断进程将外部查询页哈希的最近一次已知淘汰时刻按 5 ms 计数，以查询、前次释放和实际搬运的 ID 关联；跨越释放时刻的时间桶单列。相同内容可有多个物理副本，哈希关联仅证明该内容被淘汰过。

## 从发布副本重建

`cascade.py` 的早期版本按淘汰方请求最近一次外部查询标记分类。后续版本在当前 `allocate_slots` 调用栈记录实际参数，仅 `delay_cache_blocks=True` 且 `num_external_computed_tokens>0` 时记录为异步恢复分配。`revisits.csv.gz` 的 `async_alloc_evictions` 在旧记录上留空。`confirmed_job` 将唯一正查询关联到同一请求的唯一实际加载，要求 16-token 页、2 MiB/页、提交与完成字节相符；只计入波次内已确认完成的作业。跨 Agent 计数要求分配方和后续读取方都能归入本波次的具体会话。

上游连接中断的部分闭环波次缺少结束计数。`relay_failures.py` 检查代理的 `ServerDisconnectedError` 异常行和客户端结果中的 HTTP 500，保留触发补测的原始文件 SHA-256。`suite.py` 对符合这两个条件的未完成波次使用原种子和启动长度补测，代理空闲连接复用时限改为 0.75 秒。第 3 种子 48/24 GiB 的 TTL 观测补测另配 `readnativerepair`，在相同代理配置下运行原生对照。三个常规种子的 TTL 结果继续使用各自的 `readnative` 对照。

第 0 种子的 `service48` 在 32×32K 完成后，于 64×16K 发生同类中断。补跑余下两波可补充流量和工作负载数据。与写回门槛、自动池和同布局 GPU-only 配对时，还需匹配同一进程的前序波次及代理配置。`reference_history_replays` 对缺失的此类对照另外重放原始三波顺序和连接设置。重复完成的相同设置按进程完成状态、尝试开始时间选择，选择过程不读取性能。

`arb.csv.gz` 的长、短搬运放大倍数各自使用同一进程、同一方向和提交线程方式的单边搬运基线。长搬运另要求相同 API、条目大小、批量和在途深度。单边基线仍记录另一条流的计时事件。匹配基线缺失时该侧放大倍数留空，归一化 Jain 指数要求两侧均有匹配基线。

`counterfact` 的 `original` 进程按随机顺序直接开始受控实验。如某一侧的连接器加载计数在结束采样时尚未出现，字节验收标为缺测。后续 `primed` 进程先在测量区间外写回并恢复独立的 128 个可复用 token，核对 16 MiB 字节增量与两次实际输出，随后清空 GPU 及外部缓存，再执行原有的随机配对。`counter-prime.json` 记录原始计数和 token。若校准未通过，单列为 `prime_unverified`。正常测量预留种子 1、2、4，重型观测使用种子 3。未预热的种子 0 单列保留。

Python 依赖为 NumPy、pandas、Matplotlib 和 Mistune。`rebuild.py` 会校验归档与每个公开文件的 SHA-256，再从解包目录生成报告。原始运行日志保存在服务器。`manifest.json` 每行依次为相对路径、原始长度、原始 SHA-256、公开长度和公开 SHA-256。独立进程均值的双侧 95% 区间使用 Student t 分布，重复不足两次的区间留空。

`build.json` 的 `source_id` 对应本次尝试启动时磁盘上的 Python 和 CUDA 源码。`raw/sources/` 保存按摘要命名的源码包，`validate.py` 校验包内各文件及其与运行记录的对应关系。早期七次归档缺少这份清单，只能结合启动参数、框架版本和历史源码复核。后续新增的 `controller_source_id` 单独记录串行控制进程进入分组时的磁盘源码快照。对于采集该字段前已经启动的控制进程，后续服务的 `source_id` 无法追溯控制进程先前导入模块的内容。各类清单的实际覆盖数见[校验结果](tables/audit.json)。

```bash
python src/rebuild.py
```

运行 `python3 src/check_notification.py` 可在 Linux CPU 上验证成功、失败、取消、原生通知先到和分开回执等路径。单卡 `early` 对照只转发 worker 已从原生完成接口取得成功的加载。调度器在正常一轮开始时读取实验私有 Unix 数据报，对仍处于等待状态且只有一个待确认 worker 的任务，通过原生完成入口处理；原生返回的统计保留，两类重复回执分别去重。只有探测线程的工况单独标记。原生路径先到的次数、实际提前采用的次数和前台性能均以运行数据为准。

客户端串行对照 `split` 与引擎对照 `splitready` 使用相同提示和输出长度。前者等待前台请求全部结束，再发出恢复请求。后者在原生成功回执到达后使用一个调度步只处理已就绪的恢复请求。普通 waiting 请求走原生跳过路径，运行中请求沿用下次解码步门限，其 KV 保持原有所有权。本次尝试结束就恢复原门限，相邻调度步禁止再次独占；失败、取消和未确认恢复走原生路径。`split-ready.jsonl` 保存候选和实际调度成员，观测进程用 model runner 首次出现的请求身份核验。CPU 合约测试命令为 `PYTHONPATH=../agent_kv_lifecycle_20261208/src python3 src/check_split_ready.py`。`src/rebuild.py` 从每一对请求重建工具返回至首 token 的耗时，对四名恢复方的混合批分别纳入全部长、短请求。

每次补丁运行可在启动后记录所加载的模块 SHA-256 和 H2D handler 的实际阈值。调试运行的提交片段直接读取挂起作业编号、起始位置和软件条目数。最早一批正常运行只有冻结源码、启动参数、输出及原生计数，可在 PR #66511 的启动日志额外核对校准决策。

真实负载的 `burstprofile` 另起 64×16K 进程。连接器收到至少 512 个目标页的加载请求时，最多开启六个约 750 ms 的 CUPTI 窗口。开始时直接启用采集，结束时记录截止时刻后再同步和刷新。逐作业匹配要求提交范围、唯一 correlation ID、H2D 方向和总字节一致。把短请求的真实到达和提交时刻放回另一长请求各段 GPU 拷贝活动中，按时钟锚点误差缩小边界。捕获机会受触发条件、工作流分支和分析阈值影响，常规频率来自独立波次。

`burst_analysis.py` 用窗口内最窄的时钟采样括号估计偏移，并用所有括号端点相对该偏移的最大偏差做敏感性检查。对每个相关 CUDA API，把两个端点一起平移，检查误差范围内是否还有其他已记录的 H2D 提交能容纳该调用。只有通过此检查的长作业才用于判定短请求与长拷贝的重叠。首笔 H2D 前的设备活动覆盖取 kernel、拷贝和 memset 区间的并集，和 API 本身的区间相交。API 与设备活动都使用 CUPTI 时钟，时钟间偏移影响它们与主机作业的匹配。

`backend_dependency.py` 复用装机 `vllm._custom_ops.swap_blocks_batch`。每个进程按固定映射把 971 个页锁定主存页搬到 GPU，保持每个页的目标地址一致。随机化 64 KiB / 2 MiB 条目、ANY / STREAM 源访问顺序和三种流依赖条件。目标流依赖辅助 kernel 时，等待由 CUDA event 建立。独立流条件保留同一辅助 kernel。用 CUDA event 记录实际延时，`time.thread_time_ns()` 和 `time.monotonic_ns()` 分别计量算子调用的 CPU 与墙钟。计时结束后逐字节核对整块输出。通过串行队列的 `backend-r0` 至 `backend-r2` 运行，独立脚本参数为重复编号和输出 JSONL 路径。

在 64×16K 中观察到恢复分配淘汰其他会话的页后，追加 `cascade` 组。GPU/CPU 池固定为 48/24 GiB，GPU 布局 LBHNC、BLHNC 各测原生分配和 2 GiB 等待恢复新增页预算。预算允许单个超大请求在没有其他等待恢复时前进。每种条件运行三个独立进程种子，正常测量与页身份跟踪分开，组内顺序按种子随机化。所有服务各跑一个波次，代理空闲复用时限均为 0.75 秒。核对服务实际选择的布局、预算配置、输入输出和成功率后再比较。使用原串行队列锁衔接，`python3 src/campaign_queue.py --wait-for-queue` 会等前一队列退出，再跳过已有完成标记的组。

同一串行队列中另有六个 `fixedbatch` 服务进程，使用 24/12 GiB 池与原生异步调度、CUDA Graph。每个正常或观测进程分别执行 12 对驻留与恢复试验，每对运行前都重置两端缓存、预热恢复方，并在计时前预热前台请求。恢复条件多一次仅清空 GPU 缓存的操作。计时请求通过线程屏障同时发出，一个请求拥有 1,024 或 8,192 个完整前缀 token，其余请求各有 256 个，全部生成八个 token。保存各输入摘要、输出 token、加载计数与时间戳。在观测进程中进一步核对 GPU 命中、H2D 归属与完成字节，逐批比较实际槽位顺序、填充形状、Graph 模式、每槽 token 数和已计算前缀长度。正常计时及未通过匹配的观测单列。`python src/check_fixed_controls.py` 用临时 CPU 样例核对顺序不一致、驻留证据缺失以及关闭观测时的判定。

写回诊断使用 `foreground.py` 产生 8 路闭环 Decode，并由 `iohooks.py` 记录 sampled-token-ID 回传。在打开 CUPTI 的工况中，第 20 步完成后台提交后同步并关闭采样窗。按方向、大小及 stream 汇总大块 D2H 活动，并核对这 20 步提交的写回总字节。分析表 `critical_output.csv.gz` 给出每笔小消息的 correlation ID、API 返回与设备开始时间、两者之间与后台写回及 kernel 的交集。运行 `python src/check_output_ready.py` 可在 CPU 上检查就绪探针对位置参数、关键字参数和张量身份的绑定。额外的 `readynative`、`readypriority` 进程启用三个 CUDA Event，仅用于观测。它们分别记录在 AsyncOutput 入口的主流、原生 wait_stream 后的输出流 token 拷贝前后，从原生 get_output 完成处回读。

Oracle-3 的前缀回放由 `oracle_cache.py` 调用 `cache_prefix.py`。每个波次从空缓存开始，使用调度器观测的完整提示页哈希编号及到达时间。仅对返回最终用量的请求发布页，每次发布按提示顺序更新 GPU 及 GPU 加 CPU 的 LRU 列表；查询不刷新。分别统计无限容量及有限容量的连续前缀长度、缺页后的离散命中、可用前缀中仅在 CPU 的页数。同一响应结束发布序列分别在引擎到达、首个 GPU 查询结束时读取。缺少 GPU 查询时钟的请求只参与其余回放。逐请求表保留发布时间的依据，其中无首 token 时间戳的记录分别用到达和结束作为敏感性对照。

末页重算消融 `taillocal` 与 `cascadebase` 在同一队列中使用相同的 64×16K 闭环任务。仅对装机单组、每页和每块均为 16 token、提示完全对齐且 GPU 本地命中止于 N−16、模型仍需末 token logits 的首次提示路径，将原生连接器 `_lookup` 的 `max_num_new_tokens` 限为零。就绪判定、延期、状态更新和页面分配继续由原生连接器处理。其他消融也安装相同条件探针并保留原预算。三个种子分别运行正常与观测进程。在观测数据中将探针与同一请求的首次完整查询及 worker 搬运字节关联。运行 `python src/check_tail_page.py` 检查预算传递及边界条件，运行 `python src/tail_analysis.py` 重建逐请求表。与 Phase 1 的整服务 GPU-only 对照分开解读。

四组 DMA 交互对照在同一独立服务里随机运行。固定前台请求，分别改变是否加入预热请求及是否注入等量 H2D。种子 1、2、4 为已完成计数器预热的先导组。观察这三次的进程间差异后，固定追加种子 5–11，各自重新启动服务，保留所有结果并单列补充组。观测进程在首个有计时的前台或加入请求进入 worker 后启动 CUPTI，于这些请求全部结束后在注入流复制独立的 3,217 B 标记并关闭采集。分析要求标记关联到唯一流、每笔搬运 API 与设备活动关联、该流总 H2D 与标记加两笔注入之和一致。运行 `python src/check_counterfact_trace.py` 检查同流、异流、字节不符与时钟边界；`counterfact_trace.py` 从原始采样重建设备重叠表。

同一补丁的限额对照由 `python src/preset_pairs.py` 从逐次恢复记录重建。只在相同种子与负载下配对，检查启动参数、输入生成器、此前已执行的工况序列、worker 模块 SHA 及实例上读出的 H2D handler 限额，同时对齐实际恢复和写回字节。每个恢复请求生成 12 token，每个前台请求生成 48 token。逐请求从原始 token ID 重算摘要，分别列出固定长度全体和输出完全相同的子集。表中保留未能配对的限制设置以及缺失证据，不据此估算单项限额贡献。

运行 `python src/protocol_pairs.py` 重建结构化源码任务的 SLO 对照。同一进程种子内对齐会话名、先前波次、模型参数、GPU 布局及客户端、源码任务和评分脚本的摘要。逐会话表保留两组的绝对 TCT 和语义得分。只在两组全程输入输出一致且均答对的子集中计算配对的 60 秒和 180 秒达标变化。整波 goodput 仍使用所有任务。

反事实观测还可仅用 CUPTI 时钟复核。私有流按顺序出现与长、短注入等大的 H2D 活动，最后一笔为 3,217 B 标记。每笔均须关联唯一预期 API，三个 API 调用来自同一线程。整条流的活动数、方向、字节数和数据依赖顺序都须吻合。`counterfactual_device_windows.csv` 同时列出该核验与基于主机时钟包络的严格提交关联。只有后者通过时才给出与前台请求存活区间的交集。

`python src/stage_analysis.py` 也会生成 `tables/software_pending_waits.csv`。该表使用 #65519 和 #70741 各设置的独立观测进程，只比较一长一短两个恢复作业。每个作业都要核对请求身份、异步路径、成功回执、片段偏移、后端条目及实测加载字节。短作业成功返回 worker 搬运入口至其第一次进入后端之间的正间隔，是可从主机时钟确认的提交前等待下界。记录其中完整发生的长作业提交、软件队列中其他待办个数及后端调用的时间并集。还可按 `run` 和 `job` 回查引擎 JSONL 的原始时间戳。

复核 #70741 提交前等待时，先运行 `stage_analysis.py`，再运行 `preset_pairs.py`。按进程和试验标签将时钟链与对应配置、长短恢复字节及完整输出配对。种子 3 为首次观测，种子 0、1 为预定复核。分母依次要求等长且 H2D 相同、另要求 D2H 相同、另要求全部输出相同。每个进程对只贡献一个差值，至少三个配对才计算描述性的 95% t 区间。`figures.py` 使用 `software_slices.csv.gz` 的实际时刻绘制全部十二条等待时间线。

`python src/reservation_interaction.py` 使用 `protocol_pairs.csv` 中三条通过核对的配置对照，组成相同种子的四组 64×16K 波次。逐项核对客户端、代理、服务启动、分配器和干预脚本的摘要。对全波计数以“按块布局的限额效应减按层布局的限额效应”计算交互项，缺失计数保留空值。对会话时延先在四组之间匹配所有完整输入输出，再逐会话计算差分，之后汇总。单个种子中多个会话共享模型服务。

使用同一脚本可以重建各布局和限额下的跨会话淘汰后再加载量。输入为 `revisits.csv.gz` 中唯一匹配实际 H2D 作业、分配调用有记录且能识别读取会话的行。逐进程汇总经确认的作业字节，按 2 MiB 页大小换算异步分配淘汰和跨会话淘汰的加载量。各策略同时给出整波 H2D，缺少观测的正常进程留空。

各补丁的独立实验分支在 `pressure/ABLATION.json` 中记录上游提交、装机提交、冻结的数据版本及运行补丁的 SHA-256。四条分支均保留独立历史，运行时只加载所选补丁。[每步提交上限 #65519](https://github.com/adamsir32/llm-inference-stall-characterization/tree/experiment/h100-agent-kv-pressure-pr65519/pressure) · [启动时校准 #66511](https://github.com/adamsir32/llm-inference-stall-characterization/tree/experiment/h100-agent-kv-pressure-pr66511/pressure) · [关键元数据 #69923](https://github.com/adamsir32/llm-inference-stall-characterization/tree/experiment/h100-agent-kv-pressure-pr69923/pressure) · [在途上限 #70741](https://github.com/adamsir32/llm-inference-stall-characterization/tree/experiment/h100-agent-kv-pressure-pr70741/pressure)

冻结时将六个队列组的计划键、已验收数及剩余数保存在 `raw/campaign-status.json`。`src/validate.py` 从实际归档重新查找每个服务波次的前后快照，以及独立程序的完成记录，再与计划逐项核对。相同配置跨组复用时只计一个独立键，正常性能进程与诊断进程分别计数。

`python src/output_interaction.py` 比较 8 路 Decode 产生的 64 B sampled-token 消息。默认及高优先级输出流各有无写回和仅 D2H 两个窗口。逐槽核对四组输出 token 和摘要，并检查前 20 个调度步注入的 D2H 字节、CUPTI 片段字节和写回内容抽查。对每窗先算 p95，再计算进程内写回差值和同种子两种流优先级之间的差分。文件保存缺少严格匹配的种子和对应标记。

报告中的百分比以请求、会话或物理批次为分母，图表逐项标注。置信区间以服务进程为独立单位。累计搬运字节表示整个波次的流量，可以多次超过缓存容量。背景搬运和前台执行时间重叠，阶段时长只能按对应关键路径取并集。
