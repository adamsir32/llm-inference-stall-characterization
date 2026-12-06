# 复现与数据字典

## 用已发布的观测复算

在仓库根目录执行。只复算不需要 GPU。Python 3.11+；发布时绘图使用 matplotlib 3.10.7、numpy 2.3.3、mistune 3.1.4。

```bash
python -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install matplotlib==3.10.7 numpy==2.3.3 mistune==3.1.4
python verify.py --raw
python ledger.py
python summarize.py
python detailed.py
python account.py
python serving_ledger.py
python native_summary.py
python policy_summary.py
python figures.py
python report_tables.py
python build_html.py
python verify.py
```

原始事件与导入的对照有 SHA-256 清单。派生 gzip 包可能因重新生成的 gzip 容器时间戳而不同，校验比较解压后的数值与区间守恒。嵌入报告的数值表自动重建。正文解释针对本次发布的数据，复测后须重新判断。

## 重跑 H100 实验

Linux、单张可用的 Hopper H100、可访问的本地模型目录、Nsight Systems / Compute 及 Python 3.12。模型版本以配置和 BF16 权重哈希识别。[模型与原生引擎版本](results/environment.json) · [权重校验与 Python 包列表](results/software)

用 Git 提取实验代码到 zzy 内一个空的新目录。下列路径是示例，命令用当前用户权限执行。已装相应版本者可以将自己的隔离环境链接到 local/vlatest、local/sglatest。原始数据继续留在原 clone。

```bash
repo=$(git rev-parse --show-toplevel)
run=$(mktemp -d ~/zzy/stalls-rerun-XXXXXXXX)
git -C "$repo" archive HEAD -- '*.py' '*.sh' '*.md' reference results/software | tar -x -C "$run"
cd "$run"
mkdir -p local results
export LLAMA=/models/Llama-3.1-8B
export GRANITE=/models/granite-moe-1b
(cd "$LLAMA" && sha256sum -c "$run/results/software/llama_weights.sha256")
(cd "$GRANITE" && sha256sum -c "$run/results/software/granite_weights.sha256")
uv venv --python 3.12 local/legacy
uv venv --python 3.12 local/vlatest
uv venv --python 3.12 local/sglatest
uv pip install --python local/legacy/bin/python -r results/software/legacy.txt
uv pip install --python local/vlatest/bin/python -r results/software/vllm.txt
uv pip install --python local/sglatest/bin/python -r results/software/sglang.txt
export PY="$PWD/local/legacy/bin/python"
```

新版两个服务使用 CUDA 13.0 用户态依赖。实测的旧宿主驱动使用官方 Hopper forward-compatible 驱动库和本地 toolkit，均解压在项目内。若机器已经有兼容工具链，用 CUDA_HOME 指向它。在与本文相同的 Ubuntu x86_64 环境，以下命令重建本地文件。需提供 CUDA 12 对应的 Nsight 命令路径 /usr/local/cuda/bin/nsys、ncu。SGLang 成功组合使用对应环境内的 ninja。

```bash
base=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
curl -fL "$base/cuda-compat-13-0_580.196.11-1ubuntu1_amd64.deb" -o local/compat.deb
echo 'c0b46764a398c80fee02b6d7befec4f943e76b8b94f58cdac7b02bf4709efab7  local/compat.deb' | sha256sum -c -
dpkg-deb -x local/compat.deb local/compat
"$PY" toolkit.py
bash reproduce.sh
```

每个 GPU 任务开始前检查占用。如有已有计算进程，guard.py 每 30 分钟再检查。运行中遇到其他计算进程，停止自己的试验并保留状态。所有时间与案例顺序写在新目录。初次编译、下载和缓存占用随本地软件栈变化。如果复跑中断，可在另一空目录按 reproduce.sh 中的独立命令只运行所需条件。GPU 允许采集的计数器和 Linux perf 权限由实际平台决定。可在另一个终端执行 `"$PY" nvml_watch.py local/stop-nvml`，该进程创建新的 results/nvml.csv，以 100 ms 为周期采样；`touch local/stop-nvml` 结束采样。此次发布的 NVML 只覆盖部分试验。

## 测量与字段

|数据或脚本|粒度、单位和用途|
|---|---|
|engine.py、results/*/waves.json|按波记录 prompt/生成配置、开始提交、step 起止、首次和后续发布、输出摘要。perf_counter_ns。结果以建模释放时间和逐请求到达两个起点分析。|
|http_suite.py、results/*/http.json|真实 OpenAI-compatible streaming 与 24-token usage；分别记录客户端 arrival、首非空分片、每次 pub、最后文本/响应和工具 join。HTTP 客户端会有调度、编码和传输开销。|
|ledger.py、results/*_trace/activity.sqlite.gz|原 Nsight SQLite 的必要 NVTX、CUPTI、GPU_METRICS 和已引用 StringIds；保留原时间与 correlation，不包含机器环境字符串。原 SQLite 哈希见 results/nsys_manifest.txt。|
|tables/intervals.csv.gz、serving_intervals.csv.gz|一个具名窗口内互斥的纳秒区间。嵌套窗口禁止跨行直接累加。serving 使用 anchors.json 的 wall/mono 换算和 Kineto 的 baseTimeNanoseconds。|
|tables/host_steps.csv.gz、exclusive_host.csv.gz|每个提交线程 step 的运行、排队和其余墙钟；嵌套函数归给最内层调用。与 GPU 活动可重叠。|
|tables/schedule.csv.gz、graph_dispatch.csv|真实调度成员、调度 token、草稿计数与 FULL/NONE 的图分发实例。|
|results/dma4_profile_0、tables/dma*.csv|大搬运与模型 kernel 交集按区间并集求值；关键小传输计时单列。DMA 顺序推断限于该流配置与设备。|
|restore.py、native_restore.py、http_restore.py|CPU KV 的尚驻留/真实恢复，分别记录原生 worker、scheduler 或 HTTP 客户端及公开的传输字节计数。旧版对照使用 D2H 生产者流 fence；在新版的多段分配中，如解释器缺 memfd_create 包装，调用相同的 libc 接口，仅限初始化。HTTP 服务绑定本机，外部缓存保留，只重置测试服务的 GPU 前缀。|
|collision.py、kv_pressure.py、spec_probe.py|固定条件干预长 prefill 准入、GPU KV 物理预算、投机草稿验证。三者均记录输出摘要。|
|tables/warp.csv、cta_ledger.csv|NCU 原生单 kernel 计数及历史探针数据分别汇总。NCU 中 nan 及失败行保留。CTA 的 store 仅为被测探针区间终点。|
|results/attempts.csv、software、reference/manifest.csv|各成功/失败尝试 UTC 起止和退出状态，精确软件和权重版本，历史数据出处。|

## 阅读原始事件

```bash
gzip -dc results/llama_graph_0_trace/activity.sqlite.gz > local/llama.sqlite
sqlite3 local/llama.sqlite "select count(*) from CUPTI_ACTIVITY_KIND_KERNEL"
gzip -dc tables/gaps_over20us.csv.gz | head -4
python -c "import json; w=json.load(open('results/native_ready_0/native.json'))[0]; print(w['L'],w['loads'],w['notices'],w['admissions'][:1])"
```

所有调度事件仅作用于本次独立服务和模型进程。仓库公布原始性能事件、匿名摘要与必要的关联字段；机器路径、认证信息、权重本体、宿主完整进程环境和带凭据的服务启动日志未列入发布内容。
