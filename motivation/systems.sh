#!/usr/bin/env bash
set -eu
"$NSYS" profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --kill=none --output="$OUT/kernels" "$VP" motivation/d_chain.py --profile "$1" --tokens "$2"
"$NSYS" stats --report cuda_gpu_kern_sum --format csv "$OUT/kernels.nsys-rep" > "$OUT/symbols.csv"
