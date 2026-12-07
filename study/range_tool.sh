# Select the isolated, CUDA-13-compatible Nsight Compute when available.
tool_dir="$PWD/local/ncu13-tool/installed/opt/nvidia/nsight-compute/2025.3.1"
NCU_RANGE="${WORK_NCU_RANGE:-$tool_dir/ncu}"
[[ -x "$NCU_RANGE" ]] || NCU_RANGE=/usr/local/cuda/bin/ncu
reserve_range() {
    local dest=$1
    if [[ -d "$dest" && ! -f "$dest/done.json" ]];then
        mv "$dest" "${dest}_partial_$(date +%s%N)"
    fi
}
