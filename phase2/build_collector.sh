#!/usr/bin/env bash
set -euo pipefail
inc=$("$VP" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"]+"/nvidia/cu13")')
g++ -std=c++17 -shared -fPIC -O2 -I"$inc/include" -I"$CUDA_HOME/targets/x86_64-linux/include" phase2/collector.cc "$inc/lib/libcupti.so.13" -Wl,-rpath,"$inc/lib" -o local/collector13.so
cu=${CUDA12:-/usr/local/cuda}
g++ -std=c++17 -shared -fPIC -O2 -DLEGACY_CUPTI -I"$cu/include" -I"$cu/extras/CUPTI/include" phase2/collector.cc "$cu/extras/CUPTI/lib64/libcupti.so.12" -Wl,-rpath,"$cu/extras/CUPTI/lib64" -o local/collector.so
