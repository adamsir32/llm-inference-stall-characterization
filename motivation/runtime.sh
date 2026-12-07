#!/usr/bin/env bash
# Run from the experiment root, or from the repository root for a new measurement.
set -euo pipefail
BASE=${BASE:-$HOME/zzy/experiments/inference_stalls_v1}
export VP=${VP:-$BASE/local/vlatest/bin/python}
export MODEL=${MODEL:-$HOME/zzy/experiments/stall_phase2_20261207/local/models/Qwen2.5-0.5B}
export CUDA_HOME=${CUDA_HOME:-$BASE/local/toolkit/usr/local/cuda-13.0}
export LD_LIBRARY_PATH="$BASE/local/compat/usr/local/cuda-13.0/compat:$CUDA_HOME/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export PATH="$CUDA_HOME/bin:$(dirname "$VP"):$PATH" OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 TOKENIZERS_PARALLELISM=false
export NCU=${NCU:-$HOME/zzy/experiments/work_accounting_20261207/local/ncu13-tool/installed/opt/nvidia/nsight-compute/2025.3.1/ncu}
export NSYS=${NSYS:-/usr/local/cuda-12.8/bin/nsys}
mkdir -p phase2/raw local/attempts motivation/raw motivation/logs
label=$1
shift
export OUT="$PWD/phase2/raw/$label"
guard=${GUARD:-$HOME/zzy/experiments/work_accounting_20261207/phase2/guarded.py}
if [ -f phase2/guarded.py ]; then guard=phase2/guarded.py; fi
python3 "$guard" "$label" "$@"
