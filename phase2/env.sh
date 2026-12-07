# Source in a new directory below zzy.
: "${BASE:?path to the Phase 1 H100 experiment}"
: "${GRANITE:?Granite MoE 1B model path}" "${LLAMA:?Llama-3.1-8B path}"
export VP="$BASE/local/vlatest/bin/python" SP="$BASE/local/sglatest/bin/python"
export CUDA_HOME="$BASE/local/toolkit/usr/local/cuda-13.0" CUDA_PATH="$BASE/local/toolkit/usr/local/cuda-13.0"
export LD_LIBRARY_PATH="$BASE/local/compat/usr/local/cuda-13.0/compat:$CUDA_HOME/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export PATH="$CUDA_HOME/bin:$BASE/local/vlatest/bin:$PATH" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export SGLANG_ENABLE_JIT_DEEPGEMM=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
export NSYS=${NSYS:-/usr/local/cuda/bin/nsys}
mkdir -p phase2/raw local/attempts local/nsys
