#!/usr/bin/env bash
set -eu
mkdir -p private/bin
/usr/local/cuda/bin/nvcc -O3 -arch=sm_90 src/dma.cu -L/usr/local/cuda/lib64/stubs -lcuda -o private/bin/dma
/usr/local/cuda/bin/nvcc -O3 -arch=sm_90 -shared -Xcompiler=-fPIC src/copystream.cu -o private/bin/copystream.so
/usr/local/cuda/bin/nvcc -O3 -arch=sm_90 src/prequeue.cu -o private/bin/prequeue
/usr/local/cuda/bin/nvcc -O3 -arch=sm_90 src/layout.cu -L/usr/local/cuda/lib64/stubs -lcuda -o private/bin/layout
