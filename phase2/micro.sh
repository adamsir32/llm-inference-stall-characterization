#!/usr/bin/env bash
set -euo pipefail
cu=${CUDA12:-/usr/local/cuda}
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_90 -I"$cu/extras/CUPTI/include" -L"$cu/extras/CUPTI/lib64" -Xlinker -rpath -Xlinker "$cu/extras/CUPTI/lib64" phase2/graph.cu -o local/graph -lcupti -ldl
for b in 0 1 2;do
 for spec in normal:0 normal:1 graph:0 node:0;do
  mode=${spec%:*};mark=${spec#*:};name=micro_${mode}_${mark}_$b;dir=phase2/raw/$name
  [[ ! -f $dir/done.json ]] || continue
  mkdir -p "$dir";cmd=(local/graph "$dir" "$mode" "$b" "$mark")
  if [[ $mode != normal ]];then cmd=("$NSYS" profile -f true -t cuda,nvtx -s none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace="$mode" -o "local/nsys/$name" "${cmd[@]}");fi
  OUT="$dir" python3 guard.py "$name" "${cmd[@]}"
  if [[ $mode != normal ]];then "$NSYS" export -f true -t sqlite -o "local/nsys/$name.sqlite" "local/nsys/$name.nsys-rep";fi
 done
done
