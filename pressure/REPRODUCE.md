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
- `hardware` 在独立进程中校验长短传输、CUDA Graph、按组恢复真实模型层 KV 以及受控写回。批量 CUDA 的物理地址列表、单次 API 条目数和最大在途组数独立设置。短请求到达以主机实际调用时刻为准。Graph 在计时前实例化，Graph、普通 DMA 和批量 API 的提交计数按各自接口记录。
- `foreground.py` 从同一 vLLM CUDA 上下文在独立流发起可控后台搬运，前台使用真实采样和 token 回传。页锁定缓冲区与模型 KV 分开分配。该对照能隔离注入方向、粒度和深度。真实 Agent 的原生 KV 写回另用连接器计数。CUPTI 单独采集；抓取初始、结束或校验所需的设备同步只归入诊断条件。命名输出张量只通过字节数一致的唯一关联计入 API 至设备分解。
- `admissions.py` 使用相同 token 序列、目标输出长度和预热顺序；恢复臂仅清 GPU 前缀。长、短恢复的延迟相位依赖当前前台请求的进度。拆批臂在恢复方已到达的时刻单列其等待。报告检查两个恢复方及全部在线请求的输出摘要。
- 操作系统、计数器与实际框架参数分别记录。工具代码统计主机搬移的有效字节；内存控制器带宽需要独立 PMU 证据。软件传输片段和硬件 DMA 描述符无法直接互换。GPU 上真实双向重叠取 CUPTI 设备区间交集。
- `profile_methods.py` 在独立观测窗口编译 `profile_arbitration.cu`，复用普通测量的同一段搬运代码。既使用系统 Nsight Systems，也使用历史目录中 CUDA 13 的 CUPTI 收集器。逐方向的原始字节数必须与试验相符，才报告搬运活动间隙。每个批量 API 可能对应一条或多条可见活动。
- 默认服务使用异步调度、前缀缓存和 CUDA Graph。配置为 4,096-token 分块预填充、128 个最大序列、16-token KV 页。48 GiB 是本研究的常规大池，24 GiB 和 12 GiB 为限容。调控实验各自指定 CPU 预算。与精确模型终止行为一起记录真实生成长度。
- 初始 `fleet.py core` 的历史 Agent 使用 aiohttp 代理的 100 连接默认值。后续历史 Agent 使用 512 连接，`relay100` 显式保留早期设置形成对照。源码导航 Agent 直接访问模型回环端口。名义并发未直接转换为引擎排队数或 GPU 请求维度。
- N 为 −1 的源码任务采用自由文本输出，N 为 −4 时工具名和最终参数名使用结构化选择，最终候选包含文件中所有形参。普通正确率、单行格式归一和仅首行正确分别报告。N 为 −2、−3 表示受控前台搬运和恢复方加入，无自然上下文长度含义。
- 使用同一 base 模型及原模板以保留历史可比性。任务答错、异常退出、取消、长上下文超时和无显著收益均保存。原始尝试保留在服务器 `raw/<条件>/<时间戳>/`。独立报告的流程结束码和任务语义成功率有各自分母。

## 从发布副本重建

Python 依赖为 NumPy、pandas、Matplotlib 和 Mistune。`rebuild.py` 会校验归档与每个公开文件的 SHA-256，再从解包目录生成报告。原始运行日志保存在服务器。`manifest.json` 每行依次为相对路径、原始长度、原始 SHA-256、公开长度和公开 SHA-256。独立进程均值的双侧 95% 区间使用 Student t 分布，重复不足两次的区间留空。

```bash
python src/rebuild.py
```

运行 `python3 src/check_notification.py` 可在 Linux CPU 上验证成功、失败、取消、原生通知先到和分开回执等路径。单卡 `early` 对照只转发 worker 已从原生完成接口取得成功的加载。调度器在正常一轮开始时读取实验私有 Unix 数据报，对仍处于等待状态且只有一个待确认 worker 的任务，通过原生完成入口处理；原生返回的统计保留，两类重复回执分别去重。只有探测线程的工况单独标记。原生路径先到的次数、实际提前采用的次数和前台性能均以运行数据为准。

每次补丁运行可在启动后记录所加载的模块 SHA-256 和 H2D handler 的实际阈值。调试运行的提交片段直接读取挂起作业编号、起始位置和软件条目数。最早一批正常运行只有冻结源码、启动参数、输出及原生计数，可在 PR #66511 的启动日志额外核对校准决策。

真实负载的 `burstprofile` 另起 64×16K 进程。连接器收到至少 512 个目标页的加载请求时，最多开启六个约 750 ms 的 CUPTI 窗口。开始时直接启用采集，结束时记录截止时刻后再同步和刷新。逐作业匹配要求提交范围、唯一 correlation ID、H2D 方向和总字节一致。把短请求的真实到达和提交时刻放回另一长请求各段 GPU 拷贝活动中，按时钟锚点误差缩小边界。捕获机会受触发条件、工作流分支和分析阈值影响，常规频率来自独立波次。

报告中的百分比以请求、会话或物理批次为分母，图表逐项标注。置信区间以服务进程为独立单位。累计搬运字节表示整个波次的流量，可以多次超过缓存容量。背景搬运和前台执行时间重叠，阶段时长只能按对应关键路径取并集。
