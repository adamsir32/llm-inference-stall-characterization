# 复现

## 离线重建

在仓库根目录运行。Python 3.11+、NumPy 和 Matplotlib 可完成离线分析；不需要 GPU 或模型权重。统计表采用 NumPy 的线性分位数。硬件微基准的每条观测是多次 graph replay 的平均，P95 是该平均值在不同轮次中的 P95。

```bash
git clone --branch experiment/gpu-motivation-20261207 https://github.com/adamsir32/llm-inference-stall-characterization.git
cd llm-inference-stall-characterization
sha256sum -c motivation/SHA256SUMS
python -m venv .analysis
source .analysis/bin/activate
python -m pip install numpy matplotlib
python motivation/d_prior.py
python motivation/c_trace.py
python motivation/analyze.py
python motivation/profiles.py
python motivation/verify.py
```

`motivation/raw/d_parent_sources.json` 记录历史输入的固定提交与摘要。`d_prior.py` 直接读取 Git 对象，因此浅克隆需要先取得父提交。`c_trace.py` 使用随附匿名块序列，可以重建所有真实／受控请求的数据。`raw/b_faults.csv` 中的 trial、字段与位下标确定一次注入。每轮的重复单位、融合边界及案例限制见报告。

## 数据输入

B 的 12 段文字取自 Salesforce WikiText-2 raw 的 test split，顺序取前 100 行中最先满足至少 400 字符的 12 行。原文来自 Wikipedia，遵循数据卡中的 CC BY-SA 许可。记录保留数据集行号。C 的匿名数据由 Callan Fox / SemiAnalysis 发布，Apache 2.0。转换保留完整父路径，排除嵌套子 Agent，仅发布块编号及长度。[WikiText 数据卡](https://huggingface.co/datasets/Salesforce/wikitext) · [Weka 数据与许可](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-042026)

```bash
curl -fL 'https://datasets-server.huggingface.co/first-rows?dataset=Salesforce%2Fwikitext&config=wikitext-2-raw-v1&split=test' -o /tmp/wiki.json
curl -fL --range 0-16777215 'https://huggingface.co/datasets/semianalysisai/cc-traces-weka-042026/resolve/main/traces.jsonl' -o /tmp/weka.jsonl
python motivation/prepare_inputs.py /tmp/wiki.json /tmp/weka.jsonl
```

数据服务可能更新。对照 `raw/input_manifest.json` 中的原始响应摘要；发布包内的固定输入可以直接用于重跑。

## 构造新服务器实验目录

在一张空闲 H100 上运行。原机为共享服务器，GPU 入口使用本仓库已有的 `phase2/guarded.py` 和 `guard.py`，初始发现其他计算进程时每 1,800 秒复查，运行中发现外部作业时终止本次测量并保留中断记录。各项 GPU 任务串行。以下用全新目录隔离原始文件。

```bash
repo=$(git rev-parse --show-toplevel)
run="$HOME/zzy/experiments/gpu_motivation_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run/phase2/raw" "$run/local" "$run/motivation/logs"
cd "$run"
git -C "$repo" archive HEAD guard.py phase2/guarded.py motivation | tar -x
export BASE="$HOME/zzy/experiments/inference_stalls_v1"
export VP="$BASE/local/vlatest/bin/python"
export MODEL=/path/to/Qwen2.5-0.5B
export GDN_MODEL="$run/local/gdn"
python3 motivation/fetch_gdn.py "$GDN_MODEL"
touch "$GDN_MODEL/verified"
```

Qwen2.5-0.5B 使用提交 `060db6499f32faf8b98477b0a26969ef7d8b9987`。Qwen3.5-0.8B 使用 `2fc06364715b967f1860aea9cf38778875588b17`。下载器验证 GDN 权重 SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`。两份模型均未随分支分发。CUDA 13 用户态兼容库、vLLM、Torch、Nsight 以及设备环境按 `raw/environment/environment.json` 与 `runtime.sh` 重建。其他路径可显式设置 `VP`、`CUDA_HOME`、`NCU`、`NSYS`、`GUARD`，兼容驱动目录需按本机布局调整。[Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) · [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)

## GPU、CPU 和导出命令

```bash
bash motivation/campaign.sh
bash motivation/extended.sh
mkdir -p phase2/raw/b_final phase2/raw/c_correct phase2/raw/environment
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OUT="$PWD/phase2/raw/b_final" "$VP" motivation/b_fault.py
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OUT="$PWD/phase2/raw/c_correct" "$VP" motivation/c_correct.py
export NCU="$HOME/zzy/experiments/work_accounting_20261207/local/ncu13-tool/installed/opt/nvidia/nsight-compute/2025.3.1/ncu"
export NSYS=/usr/local/cuda-12.8/bin/nsys
OUT="$PWD/phase2/raw/environment" "$VP" motivation/environment.py
mkdir -p phase2/raw/environment_sg
OUT="$PWD/phase2/raw/environment_sg" "$BASE/local/sglatest/bin/python" motivation/environment.py
python3 motivation/export.py local/measurements.tar.gz --staging local/public-new
cp phase2/raw/b_final/faults.csv motivation/raw/b_faults.csv
cp phase2/raw/b_final/baseline.json motivation/raw/b_baseline.json
tar -xzf local/measurements.tar.gz -C motivation
python motivation/analyze.py
python motivation/profiles.py
```

`campaign.sh` 按案例写记录，失败时继续独立用例，成功后留下完成标志。重跑某个硬件案例可在新运行目录执行 `bash motivation/runtime.sh <新标签> "$VP" motivation/d_chain.py` 等对应入口。逐次尝试在 `local/attempts/`，Nsight 原生二进制在 `phase2/raw/<标签>/`。发布版包含脱敏文本导出、SASS、计数器、日志和原生报告摘要，审计时可在服务器原目录对照。
